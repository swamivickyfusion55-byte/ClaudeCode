"""wave.py WORKDIR_covered WORKDIR_free CLIP_gt.npz LABEL [list]: what moves by itself in the paint while something covers the face. The same head job without the cover gives the paint it
should have: ideal = free paint x (1 - cover). SLIDE: how the face's place (its 5 points against the true ones, in % of the eye-mouth distance) shifts from frame to frame.
EDGE: the paint's error (paint - ideal), and how much that error changes from one frame to the next (the wave), as a share of the visible face's area."""
import sys, json, numpy as np, cv2
A, B, G, L = sys.argv[1:5]; g = np.load(G); K, a, o = g["kps"][:, 0], g["a"][:, 0], g["o"]
def rd(d): t = {p["g"]: p for p in json.load(open(d + "/trace.json"))["paint"]}; m = np.load(d + "/trace.npz"); return t, {k: m["%d_%d" % (k, t[k]["slot"])].astype(np.float32) / 255 for k in t}
ta, ma = rd(A); tb, mb = rd(B); n = len(K); cov = [i for i in range(n) if (o[i] > 127)[a[0] > 127].sum() > 60]; R = []; prev = None; I = []
for i in range(n):
    if i not in mb: continue
    c = o[i].astype(np.float32) / 255; ideal = mb[i] * (1 - c); m = ma.get(i, ideal * 0); ar = max(200.0, float((a[i] > 127).sum())); e = (m - ideal) * ((a[i] > 127) | (c > .05)); v = np.linalg.norm(K[i][:2].mean(0) - K[i][3:].mean(0))
    dk = (np.array(ta[i]["kps"]) - K[i]).mean(0) / v * 100 if i in ta else np.array([np.nan] * 2); sz = np.linalg.norm(np.subtract(*[np.array(ta[i]["kps"])[q].mean(0) for q in (slice(0, 2), slice(3, 5))])) / v if i in ta else np.nan
    if prev is not None: w = np.abs(e - prev[0]); R.append((i, float(np.clip(e, 0, 1)[c > .5].sum()) / ar, float(np.clip(-e, 0, 1)[c < .05].sum()) / ar, float(w.sum()) / ar, float(np.linalg.norm(dk - prev[1])), sz, i in ta)); 
    prev = (e, dk)
R = np.array(R); C = R[np.isin(R[:, 0], cov)]; F = R[~np.isin(R[:, 0], cov)]
q = lambda x, k: (np.nanmean(x[:, k]), np.nanmax(x[:, k]) if len(x) else 0)
print("%-10s covered %2d frames (painted %3.0f%%) | paint on the cover %.3f (worst %.2f) | face left unpainted %.3f (worst %.2f) | WAVE %.3f (worst %.2f), uncovered %.3f | SLIDE per frame %.2f%% (worst %.1f), uncovered %.2f%% | size %.2f-%.2f" % (L, len(C), 100 * C[:, 6].mean(), *q(C, 1), *q(C, 2), *q(C, 3), np.nanmean(F[:, 3]), *q(C, 4), np.nanmean(F[:, 4]), np.nanmin(C[:, 5]), np.nanmax(C[:, 5])))
if "list" in sys.argv: print("\n".join("%3d on cover %.2f unpainted %.2f wave %.2f slide %.1f size %.2f" % tuple(r[:6]) for r in C))
