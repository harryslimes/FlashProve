#!/usr/bin/env python3
"""A float32 reference forward pass of Llama 3.2 (HF safetensors), written out by hand with torch,
with a choice of rotary table: the model's own `llama3` scaled rope, or plain rope at the base theta.

As a module: Model(dir).logits(tokens, rope="llama3"|"plain", layers=None) -> [T, V] float32.
As a program: python3 float_ref.py MODEL_DIR  -- prints a smoke test (greedy continuation).
"""
import json
import math
import os
import sys

import torch
from safetensors import safe_open


def rope_freqs(cfg, kind):
    dh = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    theta = cfg["rope_theta"]
    inv = 1.0 / (theta ** (torch.arange(0, dh, 2, dtype=torch.float64) / dh))
    if kind == "plain":
        return inv
    rs = cfg["rope_scaling"]
    assert rs["rope_type"] == "llama3"
    factor, lo, hi, omax = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"], rs["original_max_position_embeddings"]
    lo_wl, hi_wl = omax / lo, omax / hi
    wl = 2 * math.pi / inv
    out = torch.where(wl > lo_wl, inv / factor, inv)
    smooth = (omax / wl - lo) / (hi - lo)
    smoothed = (1 - smooth) * out / factor + smooth * out
    mid = (wl >= hi_wl) & (wl <= lo_wl)
    return torch.where(mid, smoothed, out)


class Model:
    def __init__(self, d):
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        self.w = {}
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".safetensors"):
                with safe_open(os.path.join(d, fn), "pt") as f:
                    for k in f.keys():
                        self.w[k] = f.get_tensor(k).to(torch.float32)
        if "lm_head.weight" not in self.w:
            self.w["lm_head.weight"] = self.w["model.embed_tokens.weight"]

    def logits(self, tokens, rope="llama3", layers=None, record=None):
        c, w = self.cfg, self.w
        d, H, G = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
        dh = c.get("head_dim") or d // H
        eps = c["rms_norm_eps"]
        L = c["num_hidden_layers"] if layers is None else layers
        T = len(tokens)
        inv = rope_freqs(c, rope)
        ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
        cos = torch.cat([ang.cos(), ang.cos()], -1).to(torch.float32)
        sin = torch.cat([ang.sin(), ang.sin()], -1).to(torch.float32)

        def rot(x):  # x [h, T, dh], HF's rotate_half convention
            x1, x2 = x[..., : dh // 2], x[..., dh // 2:]
            return x * cos + torch.cat([-x2, x1], -1) * sin

        def norm(x, g):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g

        x = w["model.embed_tokens.weight"][torch.tensor(tokens)]
        mask = torch.full((T, T), float("-inf")).triu(1)
        for l in range(L):
            p = "model.layers.%d." % l
            a = norm(x, w[p + "input_layernorm.weight"])
            q = (a @ w[p + "self_attn.q_proj.weight"].T).view(T, H, dh).transpose(0, 1)
            k = (a @ w[p + "self_attn.k_proj.weight"].T).view(T, G, dh).transpose(0, 1)
            v = (a @ w[p + "self_attn.v_proj.weight"].T).view(T, G, dh).transpose(0, 1)
            q, k = rot(q), rot(k)
            k = k.repeat_interleave(H // G, 0)
            v = v.repeat_interleave(H // G, 0)
            s = q @ k.transpose(1, 2) / math.sqrt(dh) + mask
            o = (s.softmax(-1) @ v).transpose(0, 1).reshape(T, H * dh)
            x = x + o @ w[p + "self_attn.o_proj.weight"].T
            m = norm(x, w[p + "post_attention_layernorm.weight"])
            g = m @ w[p + "mlp.gate_proj.weight"].T
            u = m @ w[p + "mlp.up_proj.weight"].T
            x = x + (torch.nn.functional.silu(g) * u) @ w[p + "mlp.down_proj.weight"].T
            if record is not None:
                record.append(x.clone())
        x = norm(x, w["model.norm.weight"])
        return x @ w["lm_head.weight"].T

    @torch.no_grad()
    def greedy(self, tokens, n, rope="plain"):
        """Appends n greedy tokens to `tokens` with a key/value cache (same arithmetic as logits(),
        one position at a time after the prefix). Returns the new list."""
        c, w = self.cfg, self.w
        d, H, G = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
        dh = c.get("head_dim") or d // H
        eps, L = c["rms_norm_eps"], c["num_hidden_layers"]
        out = list(tokens)
        Tmax = len(tokens) + n
        inv = rope_freqs(c, rope)
        ang = torch.arange(Tmax, dtype=torch.float64)[:, None] * inv[None, :]
        COS = torch.cat([ang.cos(), ang.cos()], -1).to(torch.float32)
        SIN = torch.cat([ang.sin(), ang.sin()], -1).to(torch.float32)

        def norm(x, g):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g

        cache = [None] * L
        pos, new = 0, list(tokens)
        while True:
            T = len(new)
            cos, sin = COS[pos:pos + T], SIN[pos:pos + T]

            def rot(x):
                x1, x2 = x[..., : dh // 2], x[..., dh // 2:]
                return x * cos + torch.cat([-x2, x1], -1) * sin
            x = w["model.embed_tokens.weight"][torch.tensor(new)]
            for l in range(L):
                p = "model.layers.%d." % l
                a = norm(x, w[p + "input_layernorm.weight"])
                q = (a @ w[p + "self_attn.q_proj.weight"].T).view(T, H, dh).transpose(0, 1)
                k = (a @ w[p + "self_attn.k_proj.weight"].T).view(T, G, dh).transpose(0, 1)
                v = (a @ w[p + "self_attn.v_proj.weight"].T).view(T, G, dh).transpose(0, 1)
                q, k = rot(q), rot(k)
                if cache[l] is not None:
                    k = torch.cat([cache[l][0], k], 1)
                    v = torch.cat([cache[l][1], v], 1)
                cache[l] = (k, v)
                kk, vv = k.repeat_interleave(H // G, 0), v.repeat_interleave(H // G, 0)
                S = kk.shape[1]
                mask = torch.full((T, S), float("-inf")).triu(S - T + 1)
                s_ = q @ kk.transpose(1, 2) / math.sqrt(dh) + mask
                o = (s_.softmax(-1) @ vv).transpose(0, 1).reshape(T, H * dh)
                x = x + o @ w[p + "self_attn.o_proj.weight"].T
                m = norm(x, w[p + "post_attention_layernorm.weight"])
                x = x + (torch.nn.functional.silu(m @ w[p + "mlp.gate_proj.weight"].T) * (m @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
            lg = norm(x[-1:], w["model.norm.weight"]) @ w["lm_head.weight"].T
            pos += T
            if len(out) >= Tmax:
                return out
            t = int(lg[-1].argmax())
            out.append(t)
            new = [t]


def main():
    from tokenizers import Tokenizer
    d = sys.argv[1]
    tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    m = Model(d)
    ids = tok.encode("<|begin_of_text|>The capital of France is", add_special_tokens=False).ids
    torch.set_num_threads(16)
    with torch.no_grad():
        for _ in range(8):
            lg = m.logits(ids)
            ids.append(int(lg[-1].argmax()))
    print(tok.decode(ids))


if __name__ == "__main__":
    main()
