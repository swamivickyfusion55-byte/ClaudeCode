"""pixel_probe.py CLIP.mp4 OUT.mp4 LABEL: the pasted eye and lips against the head's own, in pixels. On a make_turn.py clip (its _gt.npz holds the true 5 points) a window is put
round the visible eye and round the mouth. In the input frame (the head's own eye and lips: right place, right foreshortening) and in the output frame the eye's dark
region (below the window's mean) and the lips' red region (R - G > 35) are found: their centroid and width. Per band of the head's true turn: how far the painted eye /
lips centroid is from the head's own (px, signed + toward the direction the face is turned), and how much wider / narrower the painted ones are (ratio output / input)."""
import sys, numpy as np, cv2
CLIP, OUT, LABEL = sys.argv[1:4]
g = np.load(CLIP[:-4] + "_gt.npz"); TY = np.asarray(g["yaw"], float); GK = np.asarray(g["kps"], float)
def blob(win, kind):
    b = win[:, :, 0].astype(float); gch = win[:, :, 1].astype(float); r = win[:, :, 2].astype(float)
    if kind == "lips": m = (r - gch) > 35
    else:
        lum = 0.114 * b + 0.587 * gch + 0.299 * r; m = lum < (lum.mean() - 0.6 * lum.std())
    ys, xs = np.nonzero(m)
    if len(xs) < 12: return None
    return float(xs.mean()), float(np.percentile(xs, 95) - np.percentile(xs, 5))
def windows(gk, sign, hh):
    ey = gk[0:2]; vis = ey[np.argmin(ey[:, 0] * sign)]                    # the eye farther from the nose side = the visible one
    mc = gk[3:5].mean(0); nose = gk[2]
    e = (int(vis[0] - 0.10 * hh), int(vis[1] - 0.06 * hh), int(vis[0] + 0.10 * hh), int(vis[1] + 0.06 * hh))
    m = (int(mc[0] - 0.12 * hh), int(mc[1] - 0.06 * hh), int(mc[0] + 0.12 * hh), int(mc[1] + 0.06 * hh))
    return e, m
ci, co = cv2.VideoCapture(CLIP), cv2.VideoCapture(OUT); rows = []; i = 0
while True:
    a, fi = ci.read(); b, fo = co.read()
    if not (a and b): break
    t = TY[i]; sign = 1.0 if t >= 0 else -1.0; gk = GK[i]; hh = 2.6 * np.linalg.norm(gk[0] - gk[1]) + 1.0
    hh = max(hh, 0.9 * np.linalg.norm(gk[2] - gk[3:5].mean(0)) * 3.0)
    e, m = windows(gk, sign, hh); res = {}
    for nm, w, kind in (("eye", e, "eye"), ("lips", m, "lips")):
        x0, y0, x1, y1 = w
        if x0 < 0 or y0 < 0 or x1 >= fi.shape[1] or y1 >= fi.shape[0]: res[nm] = None; continue
        bi, bo = blob(fi[y0:y1, x0:x1], kind), blob(fo[y0:y1, x0:x1], kind)
        res[nm] = None if (bi is None or bo is None) else ((bo[0] - bi[0]) * sign, bo[1] / max(bi[1], 1.0))
    rows.append((abs(t), res)); i += 1
def jit(k, lo, hi):
    d = []
    for a, b in zip(rows[:-1], rows[1:]):
        if lo <= a[0] < hi and lo <= b[0] < hi and a[1].get(k) and b[1].get(k): d.append(abs(b[1][k][0] - a[1][k][0]))
    return (float(np.mean(d)), float(np.max(d))) if d else (float("nan"), float("nan"))
print("%s: the painted eye and lips against the head's own (px, + = toward the way the face is turned; width = output / input)" % LABEL)
print("true turn   | eye: frames, shift px, width | lips: frames, shift px, width | frame-to-frame change of (painted - head own) position")
for lo, hi in [(0, 30), (30, 45), (45, 60), (60, 70), (70, 76), (76, 80), (80, 86)]:
    s = [r[1] for r in rows if lo <= r[0] < hi]
    def agg(k):
        v = [x[k] for x in s if x.get(k)]
        return (len(v), np.mean([a for a, _ in v]), np.mean([b for _, b in v])) if v else (0, float("nan"), float("nan"))
    ee, ll = agg("eye"), agg("lips")
    je, jl = jit("eye", lo, hi), jit("lips", lo, hi)
    print("%3d-%3d deg | %2d  %+5.1f  %.2f | %2d  %+5.1f  %.2f | jitter px/frame (mean, max): eye %.1f, %.1f  lips %.1f, %.1f" % (lo, hi, *ee, *ll, *je, *jl))
