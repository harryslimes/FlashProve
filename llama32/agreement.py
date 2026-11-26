#!/usr/bin/env python3
"""Integer model (integrations/vllm/integer_model, the Python reference of docs/model.md) against the
float32 Hugging Face model, teacher-forced on windows of tokens.

usage: agreement.py KIT_DIR GGUF_DIR HF_DIR TOKENS.npy N_WINDOWS OUT.json [--layers L]

KIT_DIR holds policy.txt and KL.bin. The float model runs with plain rope (as the integer model
does) and with the checkpoint's llama3 rope. Reports top-1 agreement over all positions and at the
last position, per window. With --layers L both models stop after L layers (the float model then
applies the final norm and head to layer L's stream, as the truncated integer model does).
Also writes the integer model's greedy next token for each window (for building requests).
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "integrations/vllm/integer_model"))
from float_ref import Model  # noqa: E402
from integer_model.model import load_from_folder  # noqa: E402


def main():
    kit, gg, hf, toks, n, out = sys.argv[1:7]
    layers = int(sys.argv[sys.argv.index("--layers") + 1]) if "--layers" in sys.argv else None
    n = int(n)
    folder = tempfile.mkdtemp(prefix="im")
    for f in ("policy.txt", "KL.bin"):
        shutil.copy(os.path.join(kit, f), folder)
    shards = sorted(os.path.join(gg, f) for f in os.listdir(gg) if f.endswith(".gguf"))
    json.dump({"weights": "blocks", "weight_settings": {"blocks": "gguf", "setup_folder": gg, "shards": shards}},
              open(os.path.join(folder, "integer_model.json"), "w"))
    torch.set_num_threads(16)
    im = load_from_folder(folder, "cpu")
    fm = Model(hf)
    windows = np.load(toks)[:n]
    res = []
    for w in windows:
        w = [int(x) for x in w]
        seq = im.new_sequence()
        try:
            ich = im.extend(seq, w)
        except Exception as e:  # RangeConditionFailed etc.
            res.append({"error": repr(e)})
            print(res[-1], flush=True)
            continue
        finally:
            im.free(seq)
        with torch.no_grad():
            fp = fm.logits(w, rope="plain", layers=layers).argmax(-1)
            fl = fm.logits(w, rope="llama3", layers=layers).argmax(-1)
        r = {"int_vs_plain_all": float((ich == fp).float().mean()), "int_vs_plain_last": bool(ich[-1] == fp[-1]),
             "int_vs_llama3_all": float((ich == fl).float().mean()), "int_vs_llama3_last": bool(ich[-1] == fl[-1]),
             "int_next": int(ich[-1]), "plain_next": int(fp[-1]), "llama3_next": int(fl[-1])}
        res.append(r)
        print(json.dumps(r), flush=True)
    ok = [r for r in res if "error" not in r]
    s = {k: sum(r[k] for r in ok) / max(1, len(ok)) for k in ("int_vs_plain_all", "int_vs_plain_last", "int_vs_llama3_all", "int_vs_llama3_last")}
    s["windows"], s["failed"], s["layers"] = len(ok), len(res) - len(ok), layers
    print("SUMMARY", json.dumps(s))
    json.dump({"summary": s, "windows": res}, open(out, "w"), indent=1)
    shutil.rmtree(folder)


if __name__ == "__main__":
    main()
