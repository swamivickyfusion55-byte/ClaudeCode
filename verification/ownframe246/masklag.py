"""masklag.py WORKDIR_NOW WORKDIR_SLOW LABEL: how many frames later does a steadier mask react?

A slower mask is only worth having if it does not arrive late when an object appears.  This takes
the share of the crop the mask keeps, frame by frame, from both runs, and finds the shift that best
lines the slower one up with the one in use: that shift is the delay it costs."""
import sys, os, json, numpy as np
def series(d):
    recs = json.load(open(os.path.join(d, "trace.json")))["paint"]
    out = []
    for r in recs:
        v = (r.get("st") or {}).get("mask") or (r.get("st") or {}).get("smooth_mask")
        if isinstance(v, list) and v: out.append(float(v[0]))
        elif isinstance(r.get("mask"), (int, float)): out.append(float(r["mask"]))
    return np.array(out)
a, b = series(sys.argv[1]), series(sys.argv[2])
n = min(len(a), len(b)); a, b = a[:n], b[:n]
if n < 8:
    print(sys.argv[3], "| too few frames"); sys.exit(0)
a0, b0 = a - a.mean(), b - b.mean()
best = None
for lag in range(0, 7):                       # how far the slower one must be pulled FORWARD
    x, y = a0[lag:], b0[:n - lag] if lag else b0
    m = min(len(x), len(y))
    d = float(np.mean((x[:m] - y[:m]) ** 2))
    if best is None or d < best[1]: best = (lag, d)
print("%-26s | the steadier mask arrives %d frame(s) later | it moves %.4f a frame against %.4f"
      % (sys.argv[3], best[0], float(np.mean(np.abs(np.diff(b)))), float(np.mean(np.abs(np.diff(a))))))
