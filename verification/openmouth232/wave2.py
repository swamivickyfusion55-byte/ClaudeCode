"""wave2.py A B GT LABEL: where the frame-to-frame change of the paint error sits - at the edge of what covers the face, or over the rest of it."""
import sys, json, numpy as np, cv2
A, B, G, L = sys.argv[1:5]; g = np.load(G); K, a, o = g["kps"][:, 0], g["a"][:, 0], g["o"]
def rd(d):
    t = {p["g"]: p for p in json.load(open(d + "/trace.json"))["paint"]}; m = np.load(d + "/trace.npz")
    return t, {k: m["%d_%d" % (k, t[k]["slot"])].astype(np.float32) / 255 for k in t}
ta, ma = rd(A); tb, mb = rd(B); n = len(K)
cov = [i for i in range(n) if (o[i] > 127)[a[0] > 127].sum() > 60]
prev = None; R = []
for i in range(n):
    if i not in mb: continue
    c = o[i].astype(np.float32) / 255
    ideal = mb[i] * (1 - c); m = ma.get(i, ideal * 0)
    ar = max(200.0, float((a[i] > 127).sum()))
    e = (m - ideal) * ((a[i] > 127) | (c > .05))
    band = cv2.dilate((c > .5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0   # the cover and a ring round it
    if prev is not None and i in cov:
        w = np.abs(e - prev)
        R.append((float(w[band].sum()) / ar, float(w[~band].sum()) / ar, float(w.sum()) / ar))
    prev = e
R = np.array(R)
print("%-10s covered %d frames | wave AT THE COVER'S EDGE %.4f | wave OVER THE REST OF THE FACE %.4f | total %.4f"
      % (L, len(R), R[:, 0].mean(), R[:, 1].mean(), R[:, 2].mean()))
