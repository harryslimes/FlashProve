#!/usr/bin/env python3
"""Microbenchmark of the decode GEMM shapes of the packed Llama 3.2 3B (one token: M = 1, or M
padded for int8), on the GPU. Run under the GPU lock with the CUDA venv.

For each shape (outputs x inputs) and the number of times a token uses it:
  ref    what integer_model's exact_product does: int16 weights -> float64 (per call), x64 @ w64.T
  f64    float64 GEMV with the weights already in float64
  f32    float32 GEMV (not exact; speed reference)
  i8     torch._int_mm int8 x int8 -> int32 with M padded to 32 (cuBLASLt), one pass
Prints ms per call and the per-token total with the limb passes an exact int8 version needs.
usage: bench_decode_gemm.py OUT.json
"""
import json
import sys
import time
import warnings

import torch

warnings.filterwarnings("ignore")
dev = "cuda"
d, dq, dkv, f, fe, V, L = 3072, 3072, 1024, 8192, 4096, 128256, 28
# (name, outputs, inputs, uses per token, activation limbs) -- activation limbs of int8 (balanced
# base-256 digits): cells of 12 bits need 2; the down projections' input s*u (|s| <= 4095,
# |u| < 2^15, so < 2^27) needs 4; weights (|w| <= 4095) need 2 limbs.
SHAPES = [
    ("Wq", dq, d, L, 2), ("Wk", dkv, d, L, 2), ("Wv", dkv, d, L, 2), ("Wo", d, dq, L, 2),
    ("Wg/Wu dense", f, d, 2 * L // 2, 2), ("Wd dense", d, f, L // 2, 4),
    ("Wg/Wu shared+routed", fe, d, 4 * L // 2, 2), ("Wd shared+routed", d, fe, 2 * L // 2, 4),
    ("Wr", 32, d, L // 2, 2), ("Wh head", V, d, 1, 2),
]
W_LIMBS = 2


def timeit(fn, reps=20):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def main():
    res = []
    tot = {"ref": 0, "f64": 0, "f32": 0, "i8_exact": 0, "i8_one_pass": 0}
    for name, n, k, uses, alimbs in SHAPES:
        w16 = torch.randint(-4095, 4096, (n, k), dtype=torch.int16, device=dev)
        x = torch.randint(-2047, 2048, (1, k), dtype=torch.int64, device=dev)
        w64 = w16.to(torch.float64)
        w32 = w16.to(torch.float32)
        x64, x32 = x.to(torch.float64), x.to(torch.float32)
        rows = max(1, (1 << 25) // k)

        def ref():
            out = torch.empty((1, n), dtype=torch.int64, device=dev)
            for s in range(0, n, rows):
                out[:, s:s + rows] = (x64 @ w16[s:s + rows].to(torch.float64).T).to(torch.int64)
        r = {"name": name, "out": n, "in": k, "uses": uses,
             "ref_ms": timeit(ref), "f64_ms": timeit(lambda: x64 @ w64.T), "f32_ms": timeit(lambda: x32 @ w32.T)}
        # int8: the weights as (2 limbs * n) x k stacked, activations M=32 padded, all activation limbs in M
        wl = torch.randint(-128, 128, (k, W_LIMBS * n), dtype=torch.int8, device=dev)
        xl = torch.randint(-128, 128, (32, k), dtype=torch.int8, device=dev)  # 32 rows hold all activation limbs
        r["i8_ms"] = timeit(lambda: torch._int_mm(xl, wl))
        # check exactness of int8 path on small values once
        r["gflops_f64"] = 2 * n * k / (r["f64_ms"] / 1000) / 1e9
        r["gflops_ref"] = 2 * n * k / (r["ref_ms"] / 1000) / 1e9
        r["gflops_f32"] = 2 * n * k / (r["f32_ms"] / 1000) / 1e9
        r["GB_s_f64_weights"] = n * k * 8 / (r["f64_ms"] / 1000) / 1e9
        r["GB_s_i8_weights"] = W_LIMBS * n * k / (r["i8_ms"] / 1000) / 1e9
        tot["ref"] += uses * r["ref_ms"]
        tot["f64"] += uses * r["f64_ms"]
        tot["f32"] += uses * r["f32_ms"]
        tot["i8_exact"] += uses * r["i8_ms"]  # one call covers all limb combinations (limbs stacked in M and N)
        res.append(r)
        print("%-22s %6dx%-5d x%-3d ref %7.3f f64 %7.3f f32 %6.3f i8 %6.3f ms" % (name, n, k, uses, r["ref_ms"], r["f64_ms"], r["f32_ms"], r["i8_ms"]), flush=True)
        del w16, w64, w32, wl
        torch.cuda.empty_cache()
    print("per token totals (ms):", {k: round(v, 1) for k, v in tot.items()})
    # exactness spot check of the limb method on one shape
    n, k = 1024, 8192
    w = torch.randint(-4095, 4096, (n, k), dtype=torch.int64, device=dev)
    x = torch.randint(-(1 << 27) + 1, 1 << 27, (1, k), dtype=torch.int64, device=dev)

    def limbs(t, m):
        out = []
        for _ in range(m):
            lo = ((t + 128) % 256) - 128
            out.append(lo)
            t = (t - lo) // 256
        assert int(t.abs().max()) == 0
        return out
    xs, ws = limbs(x, 4), limbs(w, 2)
    acc = torch.zeros((1, n), dtype=torch.int64, device=dev)
    xm = torch.zeros((32, k), dtype=torch.int8, device=dev)
    for i, xi in enumerate(xs):
        xm[i] = xi[0].to(torch.int8)
    wm = torch.cat([wi.T.to(torch.int8) for wi in ws], 1).contiguous()  # k x 2n
    p = torch._int_mm(xm, wm).to(torch.int64)  # 32 x 2n, int32 sums |.| <= 8192*128*128 < 2^31
    for i in range(4):
        for j in range(2):
            acc += p[i:i + 1, j * n:(j + 1) * n] << (8 * (i + j))
    exact = (x.double() @ w.double().T)  # may round for 2^27 inputs; compare in int64 via CPU
    ref = (x.cpu() @ w.cpu().T)
    ok = bool(torch.equal(acc.cpu(), ref))
    print("int8 limb split exact on a 1024x8192 down-projection-like product with 28-bit inputs:", ok)
    json.dump({"shapes": res, "per_token_ms": tot, "int8_limb_exact_check": ok}, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
