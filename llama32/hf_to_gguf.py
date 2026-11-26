#!/usr/bin/env python3
"""Packs a dense Llama 3.x checkpoint (Hugging Face safetensors) into the GGUF layout that FlashProve's
integer model reads (docs/model.md, section 11), without changing the function it computes.

usage: hf_to_gguf.py HF_DIR OUT.gguf [--layers N] [--experts NE]

FlashProve's model has a mixture-of-experts layer at every odd layer, and its verifier gives YES only
to such a model (standard parameter form, condition routed-experts). A dense Llama layer is written
as such a layer, exactly:
  even layer l: ffn_gate/ffn_up/ffn_down = the layer's MLP (f = intermediate_size).
  odd layer l:  hidden units 0 .. fe-1 (fe = f/2) are the shared expert (ffn_*_shexp);
                hidden units fe .. f-1 are routed expert 0, with gate and up multiplied by 2 (exact in
                any binary format); experts 1 .. NE-1 are copies of expert 0.
                The router (ffn_gate_inp) is zero except one entry of 2^-18, so its logits are
                ~0: Llama 4's float model then gives the routed expert sigmoid(~0) = 1/2 of its input,
                which the doubled gate/up undo, and the integer model, with a router shift kr >= 24,
                gets router logits of exactly 0, the sigmoid table's Sig[0] = 32768 (one half), and
                expert 0 by its lowest-index tie rule.
Queries and keys are permuted to neighbouring rotary pairs (llama.cpp's permutation for LLAMA), the
output matrix is a copy of the embedding (tie_word_embeddings), norms are F32, matrices BF16 (the
checkpoint's own values, unrounded). Metadata: general.architecture "llama" with embedding_length,
block_count, attention.key_length, attention.layer_norm_rms_epsilon, rope.freq_base.
The rope scaling of the checkpoint (rope_scaling llama3) is NOT represented: FlashProve's rotary
table is plain rope at rope.freq_base.
"""
import argparse
import json
import os

import numpy as np
import torch
from safetensors import safe_open

import gguf

ROUTER_ENTRY = 2.0 ** -18


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--experts", type=int, default=32)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.hf, "config.json")))
    d, H, G = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    dh = cfg.get("head_dim") or d // H
    f = cfg["intermediate_size"]
    fe = f // 2
    L = a.layers or cfg["num_hidden_layers"]
    NE = a.experts
    assert L % 2 == 0 and f % 2 == 0
    files = {}
    for fn in sorted(os.listdir(a.hf)):
        if fn.endswith(".safetensors"):
            h = safe_open(os.path.join(a.hf, fn), "pt")
            for k in h.keys():
                files[k] = h

    def get(name):
        return files[name].get_tensor(name)

    def bf16(t):  # torch tensor (any float) -> numpy uint16 of its bfloat16 bits; must be exact
        b = t.to(torch.bfloat16)
        assert torch.equal(b.to(torch.float32), t.to(torch.float32)), "a value is not a bfloat16 number"
        return b.view(torch.int16).numpy().view(np.uint16)

    def permute(w, heads):  # HF rotate_half order -> neighbouring pairs (llama.cpp convert_hf_to_gguf)
        return w.reshape(heads, 2, dh // 2, w.shape[1]).swapaxes(1, 2).reshape(w.shape)

    plan = []  # (name, producer, kind)  kind: "bf16" or "f32"
    plan.append(("token_embd.weight", lambda: get("model.embed_tokens.weight"), "bf16"))
    plan.append(("output_norm.weight", lambda: get("model.norm.weight"), "f32"))
    head = "lm_head.weight" if "lm_head.weight" in files else "model.embed_tokens.weight"
    plan.append(("output.weight", lambda: get(head), "bf16"))
    for l in range(L):
        p, b = "model.layers.%d." % l, "blk.%d." % l
        plan.append((b + "attn_norm.weight", lambda p=p: get(p + "input_layernorm.weight"), "f32"))
        plan.append((b + "attn_q.weight", lambda p=p: permute(get(p + "self_attn.q_proj.weight"), H), "bf16"))
        plan.append((b + "attn_k.weight", lambda p=p: permute(get(p + "self_attn.k_proj.weight"), G), "bf16"))
        plan.append((b + "attn_v.weight", lambda p=p: get(p + "self_attn.v_proj.weight"), "bf16"))
        plan.append((b + "attn_output.weight", lambda p=p: get(p + "self_attn.o_proj.weight"), "bf16"))
        plan.append((b + "ffn_norm.weight", lambda p=p: get(p + "post_attention_layernorm.weight"), "f32"))
        gate, up, down = p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight"
        if l % 2 == 0:
            plan.append((b + "ffn_gate.weight", lambda n=gate: get(n), "bf16"))
            plan.append((b + "ffn_up.weight", lambda n=up: get(n), "bf16"))
            plan.append((b + "ffn_down.weight", lambda n=down: get(n), "bf16"))
        else:
            plan.append((b + "ffn_gate_shexp.weight", lambda n=gate: get(n)[:fe], "bf16"))
            plan.append((b + "ffn_up_shexp.weight", lambda n=up: get(n)[:fe], "bf16"))
            plan.append((b + "ffn_down_shexp.weight", lambda n=down: get(n)[:, :fe], "bf16"))
            plan.append((b + "ffn_gate_exps.weight", lambda n=gate: (2 * get(n)[fe:]).unsqueeze(0).expand(NE, -1, -1), "bf16"))
            plan.append((b + "ffn_up_exps.weight", lambda n=up: (2 * get(n)[fe:]).unsqueeze(0).expand(NE, -1, -1), "bf16"))
            plan.append((b + "ffn_down_exps.weight", lambda n=down: get(n)[:, fe:].unsqueeze(0).expand(NE, -1, -1), "bf16"))

            def router():
                r = torch.zeros(NE, d, dtype=torch.float32)
                r[0, 0] = ROUTER_ENTRY
                return r
            plan.append((b + "ffn_gate_inp.weight", router, "f32"))

    w = gguf.GGUFWriter(a.out, "llama")
    w.add_uint32("llama.embedding_length", d)
    w.add_uint32("llama.block_count", L)
    w.add_uint32("llama.attention.key_length", dh)
    w.add_uint32("llama.attention.head_count", H)
    w.add_uint32("llama.attention.head_count_kv", G)
    w.add_uint32("llama.feed_forward_length", f)
    w.add_uint32("llama.expert_count", NE)
    w.add_uint32("llama.expert_used_count", 1)
    w.add_float32("llama.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
    w.add_float32("llama.rope.freq_base", cfg["rope_theta"])
    w.add_string("general.name", "Llama-3.2 packed into FlashProve's MoE layout (port)")
    shapes = {}
    for name, prod, kind in plan:
        t = prod()
        shape = tuple(t.shape)
        shapes[name] = shape
        if kind == "f32":
            w.add_tensor_info(name, shape, np.dtype(np.float32), int(np.prod(shape)) * 4)
        else:
            w.add_tensor_info(name, shape, np.dtype(np.uint16), int(np.prod(shape)) * 2, raw_dtype=gguf.GGMLQuantizationType.BF16)
        del t
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for name, prod, kind in plan:
        t = prod()
        arr = t.to(torch.float32).contiguous().numpy() if kind == "f32" else bf16(t.contiguous())
        assert tuple(arr.shape) == shapes[name]
        w.write_tensor_data(np.ascontiguousarray(arr))
        print(name, arr.shape, arr.dtype, flush=True)
    w.close()


if __name__ == "__main__":
    main()
