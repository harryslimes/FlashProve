#!/usr/bin/env python3
"""Greedy generation with the committed integer model itself (the Python reference of docs/model.md,
integrations/vllm/integer_model) on the GPU, with its key/value cache: one prefill of the prompt,
then one extend() per token. The arithmetic is the reference's own (exact float64 products, int64
elsewhere), so every token is the integer model's first choice by construction; a final full-window
pass re-checks every covered position.

usage: int_greedy.py KIT_DIR GGUF_DIR PROMPT.u32 T OUT.u32 [--device cuda]
Run it under the GPU lock. Needs a torch with CUDA (on the GB10: torch 2.9.1+cu130, whose sm_120
code runs on sm_121).
"""
import json
import os
import shutil
import sys
import tempfile
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "integrations/vllm/integer_model"))
from integer_model.model import load_from_folder  # noqa: E402


def load(kit, gg, device):
    folder = tempfile.mkdtemp(prefix="im")
    for f in ("policy.txt", "KL.bin"):
        shutil.copy(os.path.join(kit, f), folder)
    shards = sorted(os.path.join(gg, f) for f in os.listdir(gg) if f.endswith(".gguf"))
    json.dump({"weights": "blocks", "weight_settings": {"blocks": "gguf", "setup_folder": gg, "shards": shards}},
              open(os.path.join(folder, "integer_model.json"), "w"))
    try:
        im = load_from_folder(folder, device)
    finally:
        shutil.rmtree(folder)
    cache_routed_experts(im)
    return im


def cache_routed_experts(im):
    """Keeps each routed expert's decoded matrix on the device after its first use, keyed on
    (name, layer, expert). BlockWeights.matrix() otherwise copies the expert's blocks from host
    memory and decodes them on every call; the decode is the reference's own and deterministic, so
    the cached tensor is the same integers."""
    from integer_model import block_weights
    w = im.weights
    if not isinstance(w, block_weights.BlockWeights):
        return
    plain = w.matrix
    kept = {}

    def matrix(name, layer=None, expert=None):
        if name not in block_weights._ROUTED:
            return plain(name, layer, expert)
        key = (name, layer, expert)
        if key not in kept:
            kept[key] = plain(name, layer, expert)
        return kept[key]
    w.matrix = matrix


def generate(im, prompt, T):
    """Returns (window of T tokens, y = the integer model's choice after it, seconds per reply token)."""
    ids = list(prompt)
    seq = im.new_sequence()
    nxt = int(im.extend(seq, ids)[-1])
    t0 = time.time()
    n = 0
    while len(ids) < T:
        ids.append(nxt)
        nxt = int(im.extend(seq, [nxt])[-1])
        n += 1
    im.free(seq)
    return ids, nxt, (time.time() - t0) / max(1, n)


def check(im, window, first):
    """One full-window pass: the positions first-1 .. T-2 whose next token differs from the choice."""
    seq = im.new_sequence()
    ch = im.extend(seq, window)
    im.free(seq)
    return [p for p in range(first - 1, len(window) - 1) if int(ch[p]) != window[p + 1]], int(ch[-1])


def main():
    warnings.filterwarnings("ignore", message=".*cuda capability.*")
    kit, gg, prompt, T, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cuda"
    t = time.time()
    im = load(kit, gg, device)
    print("loaded in %.1f s" % (time.time() - t), flush=True)
    p = [int(x) for x in np.fromfile(prompt, dtype="<u4")]
    t = time.time()
    w, y, per = generate(im, p, T)
    total = time.time() - t
    bad, y2 = check(im, w, len(p))
    print("generated %d tokens in %.1f s (%.3f s per reply token); full-window check: %d disagreements; y %d (check %d)"
          % (T - len(p), total, per, len(bad), y, y2), flush=True)
    if bad:
        sys.exit("disagreements at %s" % bad[:10])
    np.array(w, dtype="<u4").tofile(out)
    print("window", w)


if __name__ == "__main__":
    main()
