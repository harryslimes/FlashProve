#!/usr/bin/env python3
"""GPU time breakdown of one int8_decode.py decode step (no graph, 16 steps profiled).
usage: profile_int8.py KIT GGUF PROMPT.u32 OUT.json"""
import json, os, sys, warnings
from collections import defaultdict
import numpy as np, torch
from torch.profiler import ProfilerActivity, profile
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import int_greedy, int8_decode
im = int_greedy.load(sys.argv[1], sys.argv[2], "cuda"); m8 = int8_decode.Int8Model(im); del im; torch.cuda.empty_cache()
p = [int(x) for x in np.fromfile(sys.argv[3], dtype="<u4")]
m8.reset(); P = len(p)
m8.forward(torch.tensor(p, device="cuda"), torch.arange(P, device="cuda"))
N = 16
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for t in range(P, P + N):
        m8.tok_buf.fill_(p[-1]); m8.pos_buf.fill_(t); m8._step()
    torch.cuda.synchronize()
cats, count = defaultdict(float), 0
for e in prof.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        n = e.name.lower(); t = getattr(e, "device_time_total", 0) / 1e6 / N; count += 1
        if "imma" in n or "int8" in n or "s8" in n or ("gemm" in n and "dgemm" not in n and "double" not in n):
            c = "int8 GEMM (_int_mm)"
        elif "gemm" in n or "gemv" in n or "double" in n:
            c = "float64 GEMM (attention q.k, e.v)"
        elif "memcpy" in n or "memset" in n:
            c = "memcpy/memset"
        elif "copy" in n or "cat" in n:
            c = "copies/casts/limb stacking"
        else:
            c = "other int64 elementwise, reductions, lookups"
        cats[c] += t
res = {"gpu_s_per_step": sum(cats.values()), "by_category": dict(sorted(cats.items(), key=lambda x: -x[1])), "kernels_per_step": count / N}
print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[4], "w"), indent=1)
open(sys.argv[4] + ".table.txt", "w").write(prof.key_averages().table(sort_by="device_time_total", row_limit=40))
