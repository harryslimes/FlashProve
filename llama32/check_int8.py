#!/usr/bin/env python3
"""Bit-for-bit checks of int8_decode.py against the reference (run under the GPU lock):
(1) logits of every position on held-out windows: full pass, and token by token (first window);
(2) regenerate a recorded own-reply window (prompt = its first P tokens) and compare tokens and y;
then times generation with and without the CUDA graph.
usage: check_int8.py KIT GGUF WINDOWS.npy N_WINDOWS RECORDED.u32 P Y OUT.json"""
import json, os, sys, time, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import int_greedy, int8_decode
kit, gg, wins, nw, rec, P, Y, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
t = time.time(); im = int_greedy.load(kit, gg, "cuda"); m8 = int8_decode.Int8Model(im, debug=True)
res = {"load_s": time.time() - t, "int8_weight_and_embedding_bytes": m8.weight_bytes()}
res["logits"] = int8_decode.check_against_reference(m8, im, np.load(wins)[:nw], incremental=nw)
del im; torch.cuda.empty_cache()
w = [int(x) for x in np.fromfile(rec, dtype="<u4")]
T = len(w)
for graph in (False, True):
    torch.cuda.synchronize(); t = time.time()
    g, y = m8.generate(w[:P], T, use_graph=graph)
    dt = time.time() - t
    k = "graph" if graph else "no_graph"
    res[k] = {"seconds": dt, "s_per_token": dt / (T - P), "tokens_equal": g == w, "y": y, "y_equal": y == Y}
    print(k, res[k], flush=True)
# steady-state per-token time with the graph already captured
torch.cuda.synchronize(); t = time.time(); g, y = m8.generate(w[:P], T, use_graph=True)
res["graph_warm"] = {"seconds": time.time() - t, "s_per_token": (time.time() - t) / (T - P), "tokens_equal": g == w, "y": y}
print("graph_warm", res["graph_warm"])
res["max_memory_allocated_GB"] = torch.cuda.max_memory_allocated() / 1e9
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "logits"}))
