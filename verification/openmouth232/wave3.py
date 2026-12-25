"""wave3.py WORKDIR GT LABEL: how much the painted area itself changes from one frame to the next, on covered and on clear frames."""
import sys, json, numpy as np
D, G, L = sys.argv[1:4]; g = np.load(G); a, o = g["a"][:, 0], g["o"]
t = {p["g"]: p for p in json.load(open(D + "/trace.json"))["paint"]}; z = np.load(D + "/trace.npz")
m = {k: z["%d_%d" % (k, t[k]["slot"])].astype(np.float32) / 255 for k in t}
cov = set(i for i in range(len(a)) if (o[i] > 127)[a[0] > 127].sum() > 60)
C, F = [], []
ks = sorted(m)
for p, q in zip(ks, ks[1:]):
    if q != p + 1: continue
    ar = max(200.0, float((a[q] > 127).sum()))
    v = float(np.abs(m[q] - m[p]).sum()) / ar
    (C if q in cov else F).append(v)
print("%-10s %-4s | paint changes per frame: covered %.4f (%d frames) | clear %.4f (%d)"
      % (L, sys.argv[4] if len(sys.argv) > 4 else "", np.mean(C), len(C), np.mean(F), len(F)))
