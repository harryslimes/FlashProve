# llama32: a port of FlashProve to Llama 3.2 3B (Instruct)

Work in progress on branch `llama32-3b`. Llama 3.2 is under the Llama 3.2 Community License
(Meta); the weights used here came from the ungated mirror `unsloth/Llama-3.2-3B-Instruct`.

## How a dense Llama is represented

FlashProve's verifier gives `YES` only to a model with routed experts (standard parameter form,
condition `routed-experts`), so the dense model is packed, without changing its function, into the
mixture-of-experts layout (`hf_to_gguf.py`):

- even layers: dense, f = 8192;
- odd layers: hidden units 0..4095 are the shared expert, units 4096..8191 are routed expert 0
  with gate and up multiplied by 2; experts 1..31 are copies of expert 0; the router is zero but
  for one entry of 2^-18. With a router shift kr >= 24 (`set_kr.py`) the integer router logits are
  exactly 0, the sigmoid table gives Sig[0] = 32768 (one half: xr = rq(m/2)), the doubled gate/up
  undo the half, and the lowest-index tie rule picks expert 0. Llama 4's float model (scales/) gets
  sigmoid(~0) = 1/2 likewise.
- NE = 32 because cp_commit/cp_prove require log2 fe + log2 NE >= lkW (prover-only-lkW), and the
  verifier requires lkW >= 17 for V = 128,256 (hid-vocab-cols); fe = 4096 forces NE >= 32.
- Rotary encoding is plain rope at theta 500,000 on every layer (rp = 1); the checkpoint's
  `llama3` rope scaling is not represented (see `measure_rope.py`).
- Tied embeddings: `output.weight` is a copy of the embedding.

## Pipeline (files under a work directory W, mode 700)

    python3 llama32/hf_to_gguf.py HF_DIR W/gguf/model.gguf [--layers N]
    bin/weight_sums --eres 13 --out W/gguf/wsums.txt W/gguf/model.gguf
    printf 'eres 13\nqkrows asis\n' > W/gguf/fold.txt
    python3 llama32/make_calib.py tokenizer.json 64 256 W/fit64.npy TEXT...
    python3 scales/calibrate.py --gguf W/gguf --wsums W/gguf/wsums.txt --tokens W/fit64.npy --out W/fit --eres 13
    python3 llama32/set_kr.py W/fit/words.json W/fit/words_kr24.json 24
    python3 llama32/make_kit.py llama32/spec_real_L28.json W/base        # frame lines + shape (base policy)
    llama32/words_to_kit.sh W/base/policy.txt W/fit/words_kr24.json W/gguf/wsums.txt W/kit
    llama32/run_kit.sh W/kit W/run W/gguf [-gpu-memory 24]       # commit, prove, verify

`autofit.py` and `table_search.py` settle the derived lines (iota_*, iotaH_*, the line `table`) by
asking `cp_verify -plan accounting`; `refit.py` refits from a maxima.json. `agreement.py` compares
the integer model (integrations/vllm/integer_model) with the float model (`float_ref.py`).

On the GB10 the page cache counts as GPU memory in use; `evict.py` drops this work's files from it
before cp_commit / cp_prove (their start-up test, GPU_IN_USE_MIB).

## Results on the GB10 (results/)

| stage | kit | commit | prove | verify | proof | cp_verify |
|---|---|---|---|---|---|---|
| synthetic weights, 3B shape, L=4, T=64 | kits/syn_L4 | 292 s, 5.7 GB RSS | 16.8 s | 0.7 s | 3.51 MB | YES |
| real weights, first 4 layers, T=64 | kits/r4c | 324 s, 13.6 GB RSS | 21.6 s | 0.7 s | 3.52 MB | YES |
| real weights, all 28 layers, T=64 | kits/r28b | 1771 s, 45.8 GB RSS | 111.8 s, 41.3 GB RSS | 2.8 s | 12.08 MB | YES, y = 60704 "Paris" |

Rope (float32, teacher-forced, plain theta 500,000 vs llama3 scaling): T=64, 32 windows: top-1
agreement 98.97%, last position 32/32, mean KL 2.3e-4; T=1024, 8 windows: 93.80%, last 8/8, KL
0.0128 (agreement falls from 97.8% in the first quarter of the window to 90.5% in the last).
Integer model vs float (all 28 layers, T=64, 32 held-out windows): 95.75% of positions agree with
float plain rope (last position 32/32), 95.12% with float llama3 rope (last 31/32).
