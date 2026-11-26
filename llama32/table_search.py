import json, sys, subprocess, os, math
sys.path.insert(0, os.path.dirname(__file__))
import autofit
spec = json.load(open(sys.argv[1])); b = int(sys.argv[3]); w = int(sys.argv[4]); extra = int(sys.argv[5]) if len(sys.argv) > 5 else 3
rnd = 65535
def line(data):
    n = math.ceil(math.log2(data + rnd)) + extra
    return "%d %d %d %d 0 %d" % (b, n, data, rnd, w)
def ok(data):
    spec["set"]["table"] = line(data)
    r = autofit.run(spec)
    return r, "does not fit" not in r and "parameters-not-admitted" not in r or ("padding" in r)
lo, hi = 1 << 16, 1 << 16
while True:
    r, g = ok(hi); print(hi, r, flush=True)
    if "does not fit" not in r: break
    lo, hi = hi, hi * 2
step = 65536
while hi - lo > step:
    mid = (lo + hi) // 2 // step * step
    r, g = ok(mid); print(mid, r, flush=True)
    if "does not fit" in r: lo = mid
    else: hi = mid
spec["set"]["table"] = line(hi); print("table", line(hi), autofit.run(spec))
json.dump(spec, open(sys.argv[2], "w"), indent=1)
