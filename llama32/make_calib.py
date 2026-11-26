#!/usr/bin/env python3
"""Cuts text files into windows of T tokens (BOS first) with the Llama 3.2 tokenizer.
usage: make_calib.py TOKENIZER.json T N OUT.npy FILE...   (windows are spread evenly over the text)"""
import sys
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1]); T, N, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ids = []
for fn in sys.argv[5:]:
    ids += tok.encode(open(fn, encoding="utf-8", errors="replace").read(), add_special_tokens=False).ids
step = (len(ids) - T) // N
w = np.array([[128000] + ids[i * step: i * step + T - 1] for i in range(N)], dtype=np.int32)
np.save(out, w)
print(out, w.shape, len(ids))
