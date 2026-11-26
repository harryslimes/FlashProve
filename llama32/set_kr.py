#!/usr/bin/env python3
"""Sets the router shift kr of every mixture-of-experts layer in a words.json (usage: set_kr.py IN OUT KR).
The packed Llama router (llama32/hf_to_gguf.py) has one nonzero integer entry of at most 4095, so
|m . w| <= 2047 * 4095 < 2^23 and any kr >= 24 gives router logits of exactly 0."""
import json, sys
w = json.load(open(sys.argv[1]))
for layer in w["KL"]:
    if "kr" in layer:
        layer["kr"] = int(sys.argv[3])
fd = __import__("os").open(sys.argv[2], 0o1 | 0o100 | 0o200, 0o600)
__import__("os").write(fd, json.dumps(w, indent=1).encode())
