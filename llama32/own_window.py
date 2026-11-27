#!/usr/bin/env python3
"""Builds a window of T tokens: a prompt, then the integer model's own greedy choices. Writes
little-endian uint32 (for prover/tools/make_request.py with r = len(prompt) - 1, e = T).

usage: own_window.py KIT_DIR GGUF_DIR PROMPT.u32 T OUT.u32              (default: int8_decode.py)
       own_window.py KIT_DIR GGUF_DIR PROMPT.u32 T OUT.u32 --reference    (int_greedy.py)
       own_window.py KIT_DIR GGUF_DIR PROMPT.u32 T OUT.u32 --float HF_DIR

Default: int8_decode.py, the exact int8 limb-split decoder with a CUDA graph per step (checked bit
for bit against the reference; add --no-graph to run without the graph).
--reference: int_greedy.py, the integer reference itself on CUDA with its key/value cache; every token
is the integer model's choice by construction, re-checked by one full-window pass. Run under the GPU
lock, with a CUDA torch.

--float HF_DIR: the older path, on the CPU. The float model (plain rope) proposes the continuation;
one integer pass over the window checks it; at the first disagreement the integer choice is put in
and the float model continues from there, until every position from the prompt's last on agrees.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def by_float(kit, gg, hf, prompt, T, out):
    import torch
    import int_greedy
    from float_ref import Model
    torch.set_num_threads(18)
    im = int_greedy.load(kit, gg, "cpu")
    fm = Model(hf)
    ids = [int(x) for x in np.fromfile(prompt, dtype="<u4")]
    P, fixed = len(ids), list(ids)
    for it in range(40):
        t0 = time.time()
        w = fm.greedy(fixed, T - len(fixed), rope="plain") if len(fixed) < T else list(fixed)
        t1 = time.time()
        bad, y = int_greedy.check(im, w, P)
        print("iteration", it, "float tokens", T - len(fixed), "in %.1f s" % (t1 - t0), "integer pass %.1f s" % (time.time() - t1),
              "disagreements", len(bad), "first", bad[:1], flush=True)
        if not bad:
            np.array(w, dtype="<u4").tofile(out)
            print("window", w)
            print("integer y", y)
            return
        seq = im.new_sequence()
        ch = im.extend(seq, w)
        im.free(seq)
        p = bad[0]
        fixed = w[: p + 1] + [int(ch[p])]
    sys.exit("no agreement after 40 iterations")


def main():
    kit, gg, prompt, T, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    if "--float" in sys.argv:
        return by_float(kit, gg, sys.argv[sys.argv.index("--float") + 1], prompt, T, out)
    if "--reference" in sys.argv:
        import int_greedy
        sys.argv = [sys.argv[0], kit, gg, prompt, str(T), out]
        return int_greedy.main()
    import int8_decode
    extra = [a for a in ("--no-graph", "--debug") if a in sys.argv]
    sys.argv = [sys.argv[0], kit, gg, prompt, str(T), out] + extra
    int8_decode.main()


if __name__ == "__main__":
    main()
