#!/usr/bin/env python3
"""Searches values of derived lines of a parameter file until `cp_verify -plan accounting` stops
refusing for them. Every value it settles is one the verifier itself demands (iota lines, matrix
sizes); nothing here changes what the verifier checks.

usage: autofit.py SPEC.json OUT_SPEC.json
Reads the spec of make_kit.py, and writes it back with the settled lines in "set".
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPV = os.path.join(TOP, "bin/cp_verify")

# refusal name (prefix) -> the lines to search, with candidate values
CALL_NAMES = []


def run(spec, layout=True):
    d = tempfile.mkdtemp(prefix="kit")
    shutil.rmtree(d)
    sp = d + ".json"
    json.dump(spec, open(sp, "w"))
    r = subprocess.run([sys.executable, os.path.join(TOP, "llama32/make_kit.py"), sp, d] + (["--layout"] if layout else []), capture_output=True, text=True)
    if r.returncode:
        out = r.stderr.strip()
        shutil.rmtree(d, ignore_errors=True)
        return "MAKE: " + out
    p = subprocess.run([CPV, "-plan", "accounting", d, "128"], capture_output=True, text=True)
    ls = p.stdout.strip().splitlines()
    last = (ls[-1] + (" | " + ls[-2] if len(ls) > 1 and ls[-1] == "NO: parameters-not-admitted" else "")) if ls else p.stderr.strip()
    shutil.rmtree(d, ignore_errors=True)
    os.remove(sp)
    return last


def policy_calls(spec):
    base = open(os.path.join(TOP, spec["base"])).read().splitlines()
    calls = [l.split()[1] for l in base if l.startswith("call ")]
    callsH = [l.split()[1] for l in base if l.startswith("callH ")]
    return calls, callsH


def main():
    spec = json.load(open(sys.argv[1]))
    calls, callsH = policy_calls(spec)
    cand = {}
    for i, c in enumerate(calls):
        cand["shape-call-" + c] = ["iota_%d" % i]
    for i, c in enumerate(callsH):
        cand["shape-call-H-" + c] = ["iotaH_%d" % i]
    seen = 0
    while seen < 200:
        seen += 1
        last = run(spec)
        print(last, flush=True)
        import re
        mm = re.search(r"NO: ([A-Za-z0-9_-]+)", last)
        if not mm or "PLAN ONLY" in last:
            break
        name = mm.group(1)
        lines = cand.get(name)
        if name in ("policy-iotaA",):
            lines = ["iotaA_0"]
            rng = range(40, 64)
        else:
            rng = range(0, 12)
        if not lines:
            break
        ok = False
        for ln in lines:
            for v in rng:
                spec["set"][ln] = v
                l2 = run(spec)
                if not re.search(r"NO: " + re.escape(name) + r"\b", l2):
                    print("  %s %d -> %s" % (ln, v, l2), flush=True)
                    ok = True
                    break
            if ok:
                break
        if not ok:
            print("could not settle", name)
            break
    json.dump(spec, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
