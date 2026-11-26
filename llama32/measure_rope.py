#!/usr/bin/env python3
"""Measures how much plain rope (theta 500000, no llama3 scaling) changes Llama 3.2's greedy choices
against the model's own llama3-scaled rope, in float32, teacher-forced on windows of text.

usage: measure_rope.py MODEL_DIR OUT.json T N TEXT_FILE...
Windows: N windows of T tokens, cut from the concatenated text files (each starting with BOS).
Prints, per window, the share of positions whose argmax agrees and whether the last agrees, and the
mean KL(llama3 || plain) of the next-token distributions.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from float_ref import Model  # noqa: E402


def main():
    from tokenizers import Tokenizer
    d, out, T, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    ids = []
    for fn in sys.argv[5:]:
        ids += tok.encode(open(fn, encoding="utf-8", errors="replace").read(), add_special_tokens=False).ids
    step = max(T - 1, (len(ids) - (T - 1)) // N)
    windows = [[128000] + ids[i * step: i * step + T - 1] for i in range(N)]
    windows = [w for w in windows if len(w) == T]
    torch.set_num_threads(18)
    m = Model(d)
    res = []
    with torch.no_grad():
        for w in windows:
            a = m.logits(w, rope="llama3")
            b = m.logits(w, rope="plain")
            agree = (a.argmax(-1) == b.argmax(-1)).float()
            la, lb = a.log_softmax(-1), b.log_softmax(-1)
            kl = (la.exp() * (la - lb)).sum(-1)
            # how often each variant's argmax is the actual next token in the text
            nxt = torch.tensor(w[1:])
            r = {"agree_all": float(agree.mean()), "agree_last": bool(agree[-1]), "kl_mean": float(kl.mean()),
                 "acc_llama3": float((a[:-1].argmax(-1) == nxt).float().mean()), "acc_plain": float((b[:-1].argmax(-1) == nxt).float().mean()),
                 "agree_by_quarter": [float(x.mean()) for x in agree.chunk(4)]}
            res.append(r)
            print(json.dumps(r), flush=True)
    s = {k: sum(r[k] for r in res) / len(res) for k in ("agree_all", "agree_last", "kl_mean", "acc_llama3", "acc_plain")}
    s["T"], s["windows"] = T, len(res)
    print("SUMMARY", json.dumps(s))
    json.dump({"summary": s, "windows": res}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
