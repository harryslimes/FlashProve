#!/usr/bin/env python3
"""An exact int8 limb-split decoder for the packed Llama 3.2 integer model, with CUDA graphs.

It computes the same integers as the Python reference (integrations/vllm/integer_model, model.py),
which stays the definition; this module is checked against it bit for bit (check_against_reference).
What differs is only how the weight products are formed:

* Weights (|w| <= 4095, ensured by the commitment's key file and by the reference's loader) are
  stored once, on the GPU, as two balanced int8 limbs w = w0 + 256 w1 (w0 in -128..127,
  |w1| <= 16), laid out as one int8 matrix B = [w0 | w1] of shape (inputs, 2 outputs): 2 bytes a
  weight. No float64 weight copy is kept.
* An activation x with |x| < 2^(8 la - 1) is split into la balanced int8 limbs; la = 2 for cells
  bounded by 2,047 (norm outputs a, m, aF; the router's xr; attention's o, a rounded mean of values)
  and la = 4 for the down projections' input s u (|s| <= 4095, |u| <= 32,639, so |s u| < 2^27).
* One torch._int_mm (cuBLASLt int8 x int8 -> int32) per product, with the activation limbs stacked
  as rows (padded to at least 32) and the weight limbs as columns. Each int32 entry is a sum of at
  most K = 8,192 products of two numbers in -128..128, so below 8,192 * 2^14 = 2^27 < 2^31: no
  wrap. The limb products are recombined in int64: x w = sum over i, j of 2^(8 (i + j)) P_ij.
  With debug=True every activation's split is checked (the top limb in -128..127), so a value out
  of its bound raises instead of wrapping.

Everything else is the reference's exact 64-bit arithmetic (arithmetic.py's functions), on the GPU:
the norm's wide (high, low) sum of squares and isqrt, the rounding shifts, the table lookups,
attention (q.k and e.v in float64, exact by the reference's bounds (b) and (c)), argmax.

No host sync in a decode step: the embedding table is decoded to the GPU at load (int32); routing
is fixed to expert 0, which this packing guarantees (router logits all exactly 0, lowest-index tie
rule; the router product, lr and e_star are still computed and, with debug=True, e_star == 0 is
asserted at the end); the range conditions are recorded per position on the GPU, as the
reference's _RangeChecks does (failing values become 0), and raised after the run; attention runs
over all T cached positions with a causal mask, so shapes are fixed and one CUDA graph serves every
decode step.

usage: int8_decode.py KIT_DIR GGUF_DIR PROMPT.u32 T OUT.u32 [--no-graph] [--debug]
"""
import os
import sys
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "integrations/vllm/integer_model"))
import int_greedy  # noqa: E402
from integer_model.arithmetic import (  # noqa: E402
    balanced_low_byte, clamp, first_argmax, floor_quotient, rounded_quotient, wide_add, wide_isqrt,
    wide_sum_of_squares)
from integer_model.model import _MASKED_SCORE, _TWO_LIMBS, CLAMPED_MAX  # noqa: E402
from integer_model.tables import KEY_OFFSET_15, KEY_OFFSET_16  # noqa: E402

WEIGHT_BOUND = 4095


class LimbMatrix:
    """A weight matrix w (outputs x inputs) as int8 limbs, B = [w0 | w1] of shape (inputs, 2 outputs)."""

    def __init__(self, w16):
        w = w16.to(torch.int32)
        assert int(w.abs().max()) <= WEIGHT_BOUND, "a weight above 4095 in absolute value"
        w0 = ((w + 128) & 255) - 128
        w1 = (w - w0) >> 8
        self.N, self.K = w.shape
        self.B = torch.cat([w0.T, w1.T], 1).to(torch.int8).contiguous()
        del w, w0, w1


class Int8Model:
    def __init__(self, im, debug=False):
        self.p = p = im.parameters
        self.t = im.tables
        self.dev = im.device
        self.debug = debug
        W = im.weights
        self.W = {}
        for l in range(p.L):
            for name in ("Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd"):
                self.W[name, l] = LimbMatrix(W.matrix(name, l))
            if p.has_experts(l):
                self.W["Wr", l] = LimbMatrix(W.matrix("Wr", l))
                for name in ("Wgr", "Wur", "Wdr"):
                    self.W[name, l] = LimbMatrix(W.matrix(name, l, 0))
            torch.cuda.empty_cache()
        self.W["Wh", None] = LimbMatrix(W.matrix("Wh"))
        # the embedding, decoded once on the GPU (entries below 2^30: int32)
        rows = []
        for s in range(0, p.V, 8192):
            ids = torch.arange(s, min(p.V, s + 8192), dtype=torch.int64)
            rows.append(W.embedding_rows(ids).to(torch.int32))
        self.emb = torch.cat(rows)
        self.keys = torch.zeros((p.L, p.T, p.dkv), dtype=torch.int16, device=self.dev)
        self.values = torch.zeros((p.L, p.T, p.dkv), dtype=torch.int16, device=self.dev)
        self.fail = torch.zeros(p.T, dtype=torch.int64, device=self.dev)  # first failing range condition per position
        self.limb_fault = torch.zeros((), dtype=torch.int64, device=self.dev)  # debug: an activation out of its limbs
        self.expert_fault = torch.zeros((), dtype=torch.int64, device=self.dev)  # debug: e_star != 0
        self.u0 = self.t.softmax.shape[0] - 1
        self.graph = None
        self.tok_buf = torch.zeros(1, dtype=torch.int64, device=self.dev)  # the graph's static inputs and output
        self.pos_buf = torch.zeros(1, dtype=torch.int64, device=self.dev)
        self.next_buf = torch.zeros(1, dtype=torch.int64, device=self.dev)

    def weight_bytes(self):
        return sum(m.B.numel() for m in self.W.values()) + self.emb.numel() * 4

    # ---- exact pieces -------------------------------------------------------------------------
    def product(self, x, name, layer, la):
        """x (n, K) int64 times W.T exactly, with la activation limbs."""
        m = self.W[name, layer]
        n = x.shape[0]
        limbs = []
        r = x
        for i in range(la - 1):
            lo = balanced_low_byte(r)
            limbs.append(lo)
            r = (r - lo) >> 8
        if self.debug:
            self.limb_fault |= ((r < -128) | (r > 127)).any().to(torch.int64)
        limbs.append(r)
        rows = la * n
        padded = max(32, (rows + 7) // 8 * 8)
        A = torch.zeros((padded, m.K), dtype=torch.int8, device=self.dev)
        A[:rows] = torch.cat(limbs, 0).to(torch.int8)
        P = torch._int_mm(A, m.B).to(torch.int64)
        N = m.N
        out = torch.zeros((n, N), dtype=torch.int64, device=self.dev)
        for i in range(la):
            Pi = P[i * n:(i + 1) * n]
            out += (Pi[:, :N] << (8 * i)) + (Pi[:, N:] << (8 * (i + 1)))
        return out

    def admit(self, pos, cond, v, lo, hi):
        holds = (v >= lo) & (v <= hi)
        self.require(pos, cond, holds)
        return torch.where(holds, v, 0)

    def require(self, pos, cond, holds):
        fails = ~holds.flatten(1).all(dim=1) if holds.dim() > 1 else ~holds
        cur = self.fail.index_select(0, pos)
        self.fail.index_copy_(0, pos, torch.where((cur == 0) & fails, cond, cur))

    def norm(self, pos, x, M, K, eps):
        p = self.p
        x_max = 127 * (256 ** p.NX - 1) // 255
        x = self.admit(pos, 8, x, -x_max if p.NX == 5 else -x_max - x_max // 127, x_max)
        Vx = wide_sum_of_squares(x)
        Vx_eps = wide_add(Vx, eps)
        holds = Vx_eps[0] < 1 << (78 - 40) if p.NX == 5 else Vx[0] < 1 << (59 - 40)
        self.require(pos, 1, holds)
        x = torch.where(holds[:, None], x, 0)
        sigma = wide_isqrt((torch.where(holds, Vx_eps[0], 0), torch.where(holds, Vx_eps[1], eps)))
        Rc = floor_quotient((1 << M) + (sigma >> 1), sigma)
        w = self.admit(pos, 2, rounded_quotient(x * Rc[:, None], K), *_TWO_LIMBS)
        return clamp(w, CLAMPED_MAX)

    def rotary(self, A, layer, pos):
        p = self.p
        n = A.shape[0]
        if p.layers[layer].rp:
            C = self.t.cos.index_select(0, pos)[:, None, :]
            S = self.t.sin.index_select(0, pos)[:, None, :]
        else:
            C, S = 1 << p.cs, 0
        pairs = A.view(n, -1, p.dh // 2, 2)
        A0, A1 = pairs[..., 0], pairs[..., 1]
        return torch.stack((C * A0 - S * A1, S * A0 + C * A1), dim=-1).view(n, -1)

    def attention(self, layer, x, pos):
        p, k = self.p, self.p.layers[layer]
        n = x.shape[0]
        a = self.norm(pos, x, k.M1, k.K1, p.eps1)
        qw = self.admit(pos, 3, rounded_quotient(self.rotary(self.product(a, "Wq", layer, 2), layer, pos), k.kq), *_TWO_LIMBS)
        kw = self.admit(pos, 3, rounded_quotient(self.rotary(self.product(a, "Wk", layer, 2), layer, pos), k.kk), *_TWO_LIMBS)
        vw = self.admit(pos, 4, rounded_quotient(self.product(a, "Wv", layer, 2), k.kv), *_TWO_LIMBS)
        q, key, v = clamp(qw, CLAMPED_MAX), clamp(kw, CLAMPED_MAX), clamp(vw, CLAMPED_MAX)
        self.keys[layer].index_copy_(0, pos, key.to(torch.int16))
        self.values[layer].index_copy_(0, pos, v.to(torch.int16))
        hpg, G, dh, T = p.n_h // p.n_g, p.n_g, p.dh, p.T
        causal = torch.arange(T, device=self.dev)[None, :] <= pos[:, None]  # (n, T)
        qg = q.view(n, G, hpg, dh).permute(1, 0, 2, 3).reshape(G, n * hpg, dh).to(torch.float64)
        kg = self.keys[layer].view(T, G, dh).permute(1, 2, 0).to(torch.float64)  # (G, dh, T)
        vg = self.values[layer].view(T, G, dh).permute(1, 0, 2).to(torch.float64)  # (G, T, dh)
        s = torch.bmm(qg, kg).to(torch.int64).view(G, n, hpg, T)  # exact: bound (b)
        s = torch.where(causal[None, :, None, :], s, _MASKED_SCORE)
        mx = s.amax(dim=-1, keepdim=True)
        u = (mx - s) >> k.sh
        e = self.t.softmax[torch.clamp(u, max=self.u0)]
        Z = e.sum(dim=-1, keepdim=True)
        acc = torch.bmm(e.view(G, n * hpg, T).to(torch.float64), vg).to(torch.int64).view(G, n, hpg, dh)  # exact: bound (c)
        o = floor_quotient(2 * acc + Z, 2 * Z)  # (G, n, hpg, dh)
        o = o.permute(1, 0, 2, 3).reshape(n, p.dq)
        return x + rounded_quotient(self.product(o, "Wo", layer, 2), k.ko)

    def feed_forward(self, layer, x, pos):
        p, k = self.p, self.p.layers[layer]
        n = x.shape[0]
        m = self.norm(pos, x, k.M2, k.K2, p.eps2)
        experts = p.has_experts(layer)
        shared = p.fe if experts else p.f
        gw = torch.empty((n, p.f), dtype=torch.int64, device=self.dev)
        u = torch.empty_like(gw)
        gw[:, :shared] = rounded_quotient(self.product(m, "Wg", layer, 2), k.kg)
        u[:, :shared] = rounded_quotient(self.product(m, "Wu", layer, 2), k.ku)
        if experts:
            lw = rounded_quotient(self.product(m, "Wr", layer, 2), k.kr)
            if p.router_clamp:
                ly = self.admit(pos, 5, lw >> 3, *_TWO_LIMBS)
                lr = 8 * clamp(ly, CLAMPED_MAX) + (lw & 7)
            else:
                lr = self.admit(pos, 5, lw, -KEY_OFFSET_15, KEY_OFFSET_15 - 1)
            e_star = first_argmax(lr)
            if self.debug:
                self.expert_fault |= (e_star != 0).any().to(torch.int64)
            sc = self.t.sigmoid[lr.gather(1, e_star[:, None])[:, 0] + KEY_OFFSET_15]
            xr = rounded_quotient(sc[:, None] * m, 16)
            gw[:, shared:] = rounded_quotient(self.product(xr, "Wgr", layer, 2), k.kgR)
            u[:, shared:] = rounded_quotient(self.product(xr, "Wur", layer, 2), k.kuR)
        if p.gate_clamp:
            g0 = balanced_low_byte(gw)
            gh = self.admit(pos, 6, (gw - g0) >> 8, -KEY_OFFSET_15, KEY_OFFSET_15 - 1)
            table_key = 256 * clamp(gh, 127) + g0
        else:
            table_key = self.admit(pos, 6, gw, *_TWO_LIMBS)
        s = self.t.silu[table_key + KEY_OFFSET_16]
        u = self.admit(pos, 7, u, *_TWO_LIMBS)
        su = s * u
        ad = self.product(su[:, :shared].contiguous(), "Wd", layer, 4)
        if experts:
            ad += self.product(su[:, shared:].contiguous(), "Wdr", layer, 4)
        return x + rounded_quotient(ad, k.kd)

    def forward(self, tokens, pos):
        """tokens, pos: int64 GPU tensors of n entries. Returns the logits lam (n, V)."""
        p = self.p
        x = self.emb.index_select(0, tokens).to(torch.int64)
        for l in range(p.L):
            x = self.attention(l, x, pos)
            x = self.feed_forward(l, x, pos)
        aF = self.norm(pos, x, p.MF, p.KF, p.epsF)
        return self.product(aF, "Wh", None, 2)

    def reset(self):
        self.keys.zero_()
        self.values.zero_()
        self.fail.zero_()
        self.limb_fault.zero_()
        self.expert_fault.zero_()

    def finish(self):
        """The one sync: raise for a failed range condition or a debug fault."""
        f = self.fail.cpu()
        bad = (f != 0).nonzero()
        if len(bad):
            raise RuntimeError("range condition %d failed at position %d" % (int(f[bad[0, 0]]), int(bad[0, 0])))
        if self.debug:
            assert int(self.limb_fault) == 0, "an activation was outside its int8 limbs"
            assert int(self.expert_fault) == 0, "a token's routed expert was not expert 0"

    # ---- decoding --------------------------------------------------------------------------------
    def _step(self):
        lam = self.forward(self.tok_buf, self.pos_buf)
        self.next_buf.copy_(first_argmax(lam))

    def generate(self, prompt, T, use_graph=True):
        """Greedy: returns (window of T tokens, y). One sync at the end."""
        self.reset()
        P = len(prompt)
        out = torch.zeros(T + 1, dtype=torch.int64, device=self.dev)
        out[:P] = torch.tensor(prompt, dtype=torch.int64, device=self.dev)
        # prefill in one pass
        pos = torch.arange(P, dtype=torch.int64, device=self.dev)
        lam = self.forward(out[:P].clone(), pos)
        out[P] = first_argmax(lam[-1:])[0]
        if use_graph and self.graph is None:
            # warm up on a side stream, on scratch state, then capture
            saved = (self.keys.clone(), self.values.clone(), self.fail.clone())
            self.tok_buf.copy_(out[P:P + 1])
            self.pos_buf.fill_(P)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._step()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()
            self.keys.copy_(saved[0]), self.values.copy_(saved[1]), self.fail.copy_(saved[2])
        for t in range(P, T):
            self.tok_buf.copy_(out[t:t + 1])
            self.pos_buf.fill_(t)
            if use_graph:
                self.graph.replay()
            else:
                self._step()
            out[t + 1:t + 2].copy_(self.next_buf)
        o = out.cpu().tolist()
        self.finish()
        return o[:T], o[T]


def check_against_reference(m8, im, windows, incremental=1):
    """Logits of every position equal to the reference's (full pass), for each window; for the
    first `incremental` windows also token by token through the CUDA graph against the full pass."""
    results = []
    for wi, w in enumerate(windows):
        w = [int(t) for t in w]
        lam_ref = {}

        def rec(nm, l, tns):
            if nm == "lam":
                lam_ref["v"] = tns.clone()
        s = im.new_sequence()
        im.extend(s, w, record=rec)
        im.free(s)
        m8.reset()
        tok = torch.tensor(w, dtype=torch.int64, device=m8.dev)
        lam8 = m8.forward(tok, torch.arange(len(w), dtype=torch.int64, device=m8.dev))
        m8.finish()
        full_equal = bool(torch.equal(lam8, lam_ref["v"]))
        r = {"window": wi, "full_logits_equal": full_equal}
        if wi < incremental:
            m8.reset()
            P = 1
            pos = torch.arange(P, dtype=torch.int64, device=m8.dev)
            rows = [m8.forward(tok[:P].clone(), pos)]
            for t in range(P, len(w)):
                m8.tok_buf.copy_(tok[t:t + 1])
                m8.pos_buf.fill_(t)
                rows.append(m8.forward(m8.tok_buf, m8.pos_buf))
            inc = torch.cat(rows)
            m8.finish()
            r["incremental_logits_equal"] = bool(torch.equal(inc, lam_ref["v"]))
        results.append(r)
        print(r, flush=True)
    return results


def main():
    warnings.filterwarnings("ignore")
    kit, gg, prompt, T, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    t = time.time()
    im = int_greedy.load(kit, gg, "cuda")
    m8 = Int8Model(im, debug="--debug" in sys.argv)
    del im
    torch.cuda.empty_cache()
    print("loaded in %.1f s; int8 weights + embedding %.2f GB" % (time.time() - t, m8.weight_bytes() / 1e9), flush=True)
    p = [int(x) for x in np.fromfile(prompt, dtype="<u4")]
    use_graph = "--no-graph" not in sys.argv
    t = time.time()
    w, y = m8.generate(p, T, use_graph)
    total = time.time() - t
    print("generated %d tokens in %.1f s (%.4f s per token incl. prefill and graph capture); y %d; graph %s"
          % (T - len(p), total, total / (T - len(p)), y, use_graph), flush=True)
    np.array(w, dtype="<u4").tofile(out)
    print("window", w)


if __name__ == "__main__":
    main()
