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

## T = 128 (kits/r28_T128, spec_real_L28_T128.json)

Same weights, packing, scales (KL.bin byte-identical to kits/r28b; the worst-case check, which is
prompt- and window-independent, passed again), default commit mode, exact match. Window lines: lt 7,
la 14, every matrix line one larger, iotaH_* re-derived. One frame line differs from the T=64 kit:
`group link 1 19 18 17 13` (message 2^18) with `stages link 4 3 18 17 3 3 16 16 3 3 15 15 0 0 15 15`.
With the T=64 link group (2^17) cp_prove ended `p258 end 1 guard` at T=128, on the real model
(results/s4a_*) and on synthetic weights (results/s5u17_*); synthetic weights with the 2^18 link
group gave YES (results/s5u18_*). The guard's own line is hidden by the serving build; not diagnosed
further.

| | T=64 (s3b) | T=128 (s4b) |
|---|---|---|
| commit (of it: phase check = worst-case check + sums) | 1771 s (1098 s) | 1808 s (1097 s) |
| commit peak RSS | 45.8 GB | 45.8 GB |
| prove, next token (wall; from -out creation to proof) | 112 s (86 s) | 153 s (84 s; ~40 s of the wall time before cp_prove's start-up, probably the GPU lock) |
| prove, own reply tokens 64..127 + y | — | 97 s (85 s) |
| prove peak RSS | 41.3 GB | 41.3 GB |
| verify | 2.8 s, 0.5 GB | 3.6 s, 0.8 GB |
| proof | 12,083,964 B | 12,030,700 B (own-reply proof 12,018,812 B) |
| key / leaf | 2,602,984 / 1,279,752 B | 2,601,608 / 1,280,424 B |

Planning-call proof sizes for untested kits (same scales): T=256 (link 2^19) 12.27 MB average,
T=1024 (link 2^22) 11.11 MB average.

## T = 512 (kits/r28_T512, spec_real_L28_T512.json)

Same scales again (KL.bin byte-identical; worst-case check passed). Window lines lt 9, la 16, matrix
lines three larger than at T=64, iotaA_0 55, iotaH_* re-derived; link group `1 21 20 17 13` with
stages `4 3 20 17 3 3 17 16 3 3 15 15 0 0 15 15`. First commit, first prove: no guard.

| | T=64 | T=128 | T=512 |
|---|---|---|---|
| commit (phase check) | 1771 s (1098 s) | 1808 s (1097 s) | 1910 s (1097 s; anchor-table 398 s vs ~250 s, a float-model run shared the CPU then) |
| prove next token: wall (start-up to proof) | 112 s (86 s) | 153 s (84 s) | 81 s (70 s) |
| prove own reply: wall (start-up to proof) | — | 97 s (85 s), 64 tokens | 83 s (71 s), 128 tokens (384..511) |
| peak RSS commit / prove | 45.8 / 41.3 GB | 45.8 / 41.3 GB | 45.8 / 41.3 GB |
| verify | 2.8 s, 0.5 GB | 3.6 s, 0.8 GB | 8.5 s, 2.4 GB |
| proof (own-reply proof) | 12,083,964 B | 12,030,700 B (12,018,812) | 12,698,444 B (12,692,980) |
| key / leaf | 2,602,984 / 1,279,752 | 2,601,608 / 1,280,424 | 2,604,104 / 1,279,920 |

Rope at T=512 (float32, 8 windows): plain vs llama3 top-1 agreement 96.83%, last 8/8, KL 0.0047.
Integer vs float at T=512 (6 held-out windows): 96.65% with plain rope, 94.63% with llama3 rope,
last position 6/6 both.

## Own-reply windows from the integer model on the GPU (int_greedy.py)

`own_window.py` now uses `int_greedy.py` by default: the Python integer reference itself on CUDA
(torch 2.9.1+cu130 in a separate venv; its sm_120 code runs on the GB10), with its key/value cache.
Checks before use: full-window logits (512 x 128,256 int64) on CUDA equal those on the CPU for 3
windows; incremental extend() equals the full pass at every position on one window. Run under the
GPU lock. The float generator stays available (`--float HF_DIR`).

64-token prompt + 448 reply tokens at T=512: load 36 s, generation 197.9 s (0.438 s per token), full
check 0 disagreements. cp_prove (on the s6a commitment) accepted it on the first try: 82.8 s wall
(70 s from start-up to proof), proof 12,698,356 B; the upstream cp_verify said YES (tokens=64..511),
8.7 s; one changed reply token: NO: proof-refused.

## Exact int8 decoder (int8_decode.py), now the default generator

Weights as two balanced int8 limbs resident on the GPU (6.4 GB; with the decoded embedding 8.0 GB),
one torch._int_mm per product (int32 accumulation, recombined in int64), everything else the
reference's exact 64-bit arithmetic, routing fixed to expert 0 (asserted with --debug), no host sync
per step, one CUDA graph per decode step. Checks (check_int8.py, results/int8_decode/): logits equal
to the reference at every position of 3 held-out 512-token windows, full pass and token by token;
the s7a window regenerated identically (448 tokens, y 627); a fresh 64+448 window (s8a) proved on
the first try and accepted by the upstream cp_verify; a changed token: NO: proof-refused.
Per token: reference 0.438 s, with the routed-expert cache 0.326 s, int8 without graph 0.101 s,
int8 with graph 0.068 s (448 tokens in 30.4 s).
