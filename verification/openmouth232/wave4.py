"""wave4.py WORKDIR LABEL TAG: how much the painted area changes from one frame to the next, as a share of its own area.

Needs no ground truth, so it runs on any clip. Lower is steadier paint. Genuine head motion is in it too, so only compare
runs of the SAME clip against each other."""
import sys, json, numpy as np
D, L, T = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "")
t = {p["g"]: p for p in json.load(open(D + "/trace.json"))["paint"]}
z = np.load(D + "/trace.npz")
m = {k: z["%d_%d" % (k, t[k]["slot"])].astype(np.float32) / 255 for k in t}
ks = sorted(m); V = []
for p, q in zip(ks, ks[1:]):
    if q != p + 1:
        continue
    ar = max(50.0, float(m[q].sum()))
    V.append(float(np.abs(m[q] - m[p]).sum()) / ar)
print("%-10s %-10s | paint changes per frame %.4f over %d frames" % (L, T, float(np.mean(V)), len(V)))
