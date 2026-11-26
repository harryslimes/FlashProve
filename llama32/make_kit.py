#!/usr/bin/env python3
"""Writes a configuration directory (policy.txt, KL.bin) for the Llama 3.2 port, from a base
parameter file and overrides, then (optionally) layout.txt with cp_verify -plan arrays and
prover/tools/pack_layout.py.

usage: make_kit.py SPEC.json OUT_DIR [--layout]

SPEC.json:
  "base":   path of a parameter file (relative to the repository's top) whose lines are copied
  "set":    {"<line name>": "<values>"}: replaces the values of the line with that name (the name is
            the line's first word, or first two words for `group x`, `stages x`, `work x`)
  "replace_lines": [[old line, new line], ...]: whole lines replaced first (call lines)
  "kl":     {"layers": [[kq,kk,kv,ko,kg,ku,kd,M1,K1,M2,K2,sh,rp], ...], "moe": [[kr,kgR,kuR], ...]}
            or {"layer": [...13...], "moe": [...3...]} to repeat one row for all L layers.
The digests' 32 lines are recomputed with scales/policy_tables.py. No file is overwritten.
"""
import json
import os
import struct
import subprocess
import sys

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def key_of(line):
    w = line.split(" ")
    if w[0] in ("group", "stages", "work") and len(w) > 1:
        return w[0] + " " + w[1]
    return w[0]


def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, mode=0o700, exist_ok=False)
    base = open(os.path.join(TOP, spec["base"])).read().splitlines()
    sets = dict(spec.get("set", {}))
    for old, new in spec.get("replace_lines", []):
        assert old in base, "replace_lines: no line %r" % old
        base[base.index(old)] = new
    lines = []
    for line in base:
        k = key_of(line)
        if k in sets:
            v = sets.pop(k)
            if v is None:
                continue
            lines.append(k + " " + str(v))
        else:
            lines.append(line)
    if sets:
        sys.exit("make_kit: lines not in the base file: %s" % sorted(sets))
    text = "\n".join(lines) + "\n"
    tmp = os.path.join(out, "policy.nodigest")
    open(tmp, "w").write(text)
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(TOP, "scales/policy_tables.py"), tmp], capture_output=True, text=True)
    if r.returncode:
        sys.exit("policy_tables: " + r.stderr)
    os.remove(tmp)
    open(os.path.join(out, "policy.txt"), "w").write(r.stdout)
    vals = {key_of(l): l.split(" ", 1)[1] for l in r.stdout.splitlines() if " " in l}
    L, NE = int(vals["L"]), int(vals["NE"])
    kl = spec["kl"]
    layers = kl.get("layers") or [kl["layer"]] * L
    nmoe = L // 2 if NE else 0
    moe = kl.get("moes") or [kl["moe"]] * nmoe
    assert len(layers) == L and all(len(x) == 13 for x in layers), "KL layers"
    assert len(moe) == nmoe and all(len(x) == 3 for x in moe), "KL moe"
    words = [w for x in layers for w in x] + [w for x in moe for w in x]
    open(os.path.join(out, "KL.bin"), "wb").write(struct.pack("<%dI" % len(words), *words))
    if "--layout" in sys.argv:
        cpv = os.path.join(TOP, "bin/cp_verify")
        arrays = subprocess.run([cpv, "-plan", "arrays", out, "128"], capture_output=True, text=True)
        open(os.path.join(out, "arrays.txt"), "w").write(arrays.stdout)
        if arrays.returncode != 4:
            sys.exit("cp_verify -plan arrays: status %d: %s" % (arrays.returncode, arrays.stdout.strip().splitlines()[-1:]))
        lg = vals["group link"].split()[3]
        lay = subprocess.run([sys.executable, "-B", os.path.join(TOP, "prover/tools/pack_layout.py"), "--arrays", os.path.join(out, "arrays.txt"), lg, "4"], capture_output=True, text=True)
        if lay.returncode:
            sys.exit("pack_layout: " + lay.stderr)
        sys.stderr.write(lay.stderr)
        open(os.path.join(out, "layout.txt"), "w").write(lay.stdout)
        os.remove(os.path.join(out, "arrays.txt"))


if __name__ == "__main__":
    main()
