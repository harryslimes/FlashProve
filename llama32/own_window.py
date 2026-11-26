#!/usr/bin/env python3
"""Builds a window of T tokens: a prompt, then the integer model's own greedy choices. The float model
(plain rope, fast) proposes the continuation; one integer pass over the whole window
(integrations/vllm/integer_model) checks it; at the first position where the integer model's choice
differs, that choice is put in and the float model continues from there. Repeats until every
position from the prompt's last on agrees. Writes little-endian uint32.
usage: own_window.py KIT_DIR GGUF_DIR HF_DIR PROMPT.u32 T OUT.u32"""
import json, os, shutil, sys, tempfile
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "integrations/vllm/integer_model"))
from float_ref import Model  # noqa: E402
from integer_model.model import load_from_folder  # noqa: E402
kit, gg, hf, prompt, T, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
folder = tempfile.mkdtemp(prefix="im")
for f in ("policy.txt", "KL.bin"):
    shutil.copy(os.path.join(kit, f), folder)
json.dump({"weights": "blocks", "weight_settings": {"blocks": "gguf", "setup_folder": gg, "shards": [os.path.join(gg, "model.gguf")]}},
          open(os.path.join(folder, "integer_model.json"), "w"))
torch.set_num_threads(18)
im = load_from_folder(folder, "cpu")
fm = Model(hf)
ids = [int(x) for x in np.fromfile(prompt, dtype="<u4")]
P = len(ids)
fixed = list(ids)
for it in range(40):
    import time
    t0 = time.time()
    w = fm.greedy(fixed, T - len(fixed), rope="plain") if len(fixed) < T else list(fixed)
    t1 = time.time()
    seq = im.new_sequence()
    ch = im.extend(seq, w)
    im.free(seq)
    bad = [p for p in range(P - 1, T - 1) if int(ch[p]) != w[p + 1]]
    print("iteration", it, "float tokens", T - len(fixed), "in %.1f s" % (t1 - t0), "integer pass %.1f s" % (time.time() - t1), "disagreements", len(bad), "first", bad[:1], flush=True)
    if not bad:
        np.array(w, dtype="<u4").tofile(out)
        print("window", w)
        print("integer y", int(ch[-1]))
        break
    p = bad[0]
    fixed = w[: p + 1] + [int(ch[p])]
shutil.rmtree(folder)
