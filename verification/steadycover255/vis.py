"""vis.py WD GT LABEL [list]: the original face showing. Per frame: the share of the truly VISIBLE face (edge of 4 px left out) painted under half strength; how
many frames over 10 % / 25 %; how often it comes and goes (up-crossings of 15 %); the share of the OBJECT in front that is painted over; and the share of the
original left in a 12-px ring beside the object (the trail a late cut leaves)."""
import sys, json, numpy as np, cv2
WD, GT, LAB = sys.argv[1:4]; z = np.load(GT); A = z["a"]; O = z["o"] if "o" in z.files else None; m = np.load(WD + "/trace.npz"); n, H = A.shape[:2]; P = {}
for k in m.files:
    g, s = map(int, k.split("_"))
    if g < n: P.setdefault(g, {})[s] = m[k].astype(np.float32) / 255
for h in range(H):
    bare, over, ring = np.zeros(n), np.zeros(n), np.full(n, np.nan)
    for g in range(n):
        v = cv2.erode((A[g][h] > 200).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=4) > 0
        p = np.zeros(v.shape, np.float32)
        for q in P.get(g, {}).values():
            p = np.maximum(p, q if q.shape == v.shape else cv2.resize(q, v.shape[::-1], interpolation=cv2.INTER_LINEAR))
        if v.sum() < 60: continue
        bare[g] = (p[v] < 0.5).mean()
        if O is not None and (O[g] > 128).any():
            o = O[g] > 128; near = cv2.dilate(A[g][h], np.ones((25, 25), np.uint8)) > 128; oo = cv2.erode(o.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            fx = oo & (cv2.morphologyEx((A[g][h] > 128).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8)) > 0)
            over[g] = (p[fx] > 0.5).mean() if fx.sum() > 40 else 0.0
            r = (cv2.dilate(o.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & v
            if r.sum() > 40: ring[g] = (p[r] < 0.5).mean()
    up = int(((bare[1:] >= 0.15) & (bare[:-1] < 0.15)).sum())
    print("%-14s %sbare mean %.3f worst %.2f (frame %d) | frames over 10%%: %2d, over 25%%: %2d of %d | comes and goes %d | largest one-frame jump %.2f | object painted over mean %.3f worst %.2f | beside the object %s"
          % (LAB, "head %s: " % "AB"[h] if H > 1 else "", bare.mean(), bare.max(), bare.argmax(), (bare > .10).sum(), (bare > .25).sum(), n, up, np.abs(np.diff(bare)).max(), over.mean(), over.max(), "-" if np.isnan(ring).all() else "%.3f" % np.nanmean(ring)))
    if len(sys.argv) > 4: print("   ", " ".join("%d" % round(100 * b) for b in bare))
