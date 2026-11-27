#!/usr/bin/env python3
"""Profiles int_greedy.py's decoding (the Python integer reference on CUDA): a 64-token prompt, 4
warm-up tokens, then N profiled tokens under torch.profiler. Writes a JSON summary and the
profiler's tables. Run under the GPU lock with the CUDA venv.

usage: profile_int_greedy.py KIT_DIR GGUF_DIR PROMPT.u32 OUT_DIR [N]
"""
import json
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import int_greedy  # noqa: E402
from integer_model import model as M  # noqa: E402
from integer_model import arithmetic as A  # noqa: E402


LABELS = ("token", "W.matrix", "emb", "exact_product", "attn[", "ffn[", "decode-loop")


def wrap(obj, name, label):
    f = getattr(obj, name)

    def g(*a, **k):
        layer = a[0] if a and isinstance(a[0], int) else k.get("layer")
        with record_function("%s%s" % (label, "" if layer is None else "[%d]" % layer)):
            return f(*a, **k)
    setattr(obj, name, g)


def main():
    kit, gg, prompt, out = sys.argv[1:5]
    N = int(sys.argv[5]) if len(sys.argv) > 5 else 32
    os.makedirs(out, exist_ok=True)
    im = int_greedy.load(kit, gg, "cuda")
    # labels: per layer attention / feed-forward; matrix fetch; products; head
    wrap(im, "_attention", "attn")
    wrap(im, "_feed_forward", "ffn")
    wrap(im.weights, "matrix", "W.matrix")
    wrap(im.weights, "embedding_rows", "emb")
    orig_product = M.exact_product

    def product(x, w):
        with record_function("exact_product %dx%d" % tuple(w.shape)):
            return orig_product(x, w)
    M.exact_product = product
    ids = [int(x) for x in np.fromfile(prompt, dtype="<u4")]
    seq = im.new_sequence()
    nxt = int(im.extend(seq, ids)[-1])
    for _ in range(4):
        nxt = int(im.extend(seq, [nxt])[-1])
    torch.cuda.synchronize()
    t0 = time.time()
    cpu0 = time.process_time()
    # unprofiled CPU time per token
    c0, t00 = time.process_time(), time.time()
    for _ in range(N):
        nxt = int(im.extend(seq, [nxt])[-1])
    torch.cuda.synchronize()
    cpu_plain, wall_plain0 = (time.process_time() - c0) / N, (time.time() - t00) / N
    t0 = time.time()
    cpu0 = time.process_time()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(N):
            with record_function("token"):
                nxt = int(im.extend(seq, [nxt])[-1])
        torch.cuda.synchronize()
    wall = (time.time() - t0) / N
    cpu = (time.process_time() - cpu0) / N
    # unprofiled timing for comparison
    t1 = time.time()
    for _ in range(N):
        nxt = int(im.extend(seq, [nxt])[-1])
    torch.cuda.synchronize()
    plain = (time.time() - t1) / N
    ev = prof.events()
    kern = defaultdict(lambda: [0.0, 0])
    gpu_total = 0.0
    nk = 0
    for e in ev:
        if e.device_type == torch.autograd.DeviceType.CUDA and not e.name.startswith(LABELS):
            kern[e.name][0] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
            kern[e.name][1] += 1
    for v in kern.values():
        gpu_total += v[0]
        nk += v[1]

    def cat(n):
        s = n.lower()
        if "memcpy" in s or "memset" in s:
            return "copy H2D/D2H/D2D (memcpy)"
        if "gemm" in s or "gemv" in s or "cutlass" in s or "sm80_xmma" in s or "dot_kernel" in s:
            return "float64 GEMM/GEMV"
        if "copy" in s or "cast" in s or "direct_copy" in s:
            return "dtype conversion / copy kernels"
        return "other kernels (decode, int64 elementwise, shifts, lookups, attention, argmax)"
    cats = defaultdict(float)
    for n, (t, c) in kern.items():
        cats[cat(n)] += t
    # by labelled region (CPU-side spans include waits): self CUDA per region from key_averages
    ka = prof.key_averages()
    regions = {}
    for k in ka:
        if k.key.startswith(("attn[", "ffn[", "W.matrix", "emb", "exact_product", "token")):
            regions[k.key] = {"count": k.count, "cpu_total_ms": k.cpu_time_total / 1000,
                              "cuda_total_ms": getattr(k, "device_time_total", getattr(k, "cuda_time_total", 0)) / 1000}
    syncs = sum(k.count for k in ka if k.key in ("aten::item", "aten::_local_scalar_dense", "cudaStreamSynchronize", "cudaDeviceSynchronize"))
    memcpys = {k.key: k.count for k in ka if "Memcpy" in k.key or k.key in ("aten::copy_", "aten::to", "aten::_to_copy")}
    summary = {
        "tokens": N, "wall_s_per_token_profiled": wall, "wall_s_per_token_unprofiled": plain, "cpu_s_per_token": cpu, "cpu_s_per_token_unprofiled": cpu_plain, "wall_s_per_token_unprofiled_first": wall_plain0,
        "gpu_busy_s_per_token": gpu_total / 1e6 / N, "kernels_per_token": nk / N,
        "gpu_time_by_category_s_per_token": {k: v / 1e6 / N for k, v in sorted(cats.items(), key=lambda x: -x[1])},
        "top_kernels": sorted(((n, t / 1e6 / N, c / N) for n, (t, c) in kern.items()), key=lambda x: -x[1])[:25],
        "syncs_per_token": syncs / N, "copy_ops_per_token": {k: v / N for k, v in memcpys.items()},
        "regions": regions,
    }
    json.dump(summary, open(os.path.join(out, "profile_summary.json"), "w"), indent=1)
    open(os.path.join(out, "profile_table.txt"), "w").write(
        prof.key_averages().table(sort_by="cuda_time_total" if not hasattr(ka[0], "device_time_total") else "device_time_total", row_limit=60))
    print(json.dumps({k: summary[k] for k in ("wall_s_per_token_profiled", "wall_s_per_token_unprofiled", "cpu_s_per_token", "cpu_s_per_token_unprofiled",
                                               "gpu_busy_s_per_token", "kernels_per_token", "gpu_time_by_category_s_per_token",
                                               "syncs_per_token")}, indent=1))


if __name__ == "__main__":
    main()
