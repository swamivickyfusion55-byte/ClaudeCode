"""sheet.py OUT.jpg GT frames WD1 [WD2 ...]: rows = frames; columns = source, then per run: the result with the paint's edge (green) and the truly visible face
left unpainted (red). Visible face per truth."""
import sys, glob, json, cv2, numpy as np
out, GT, fr = sys.argv[1:4]; W = sys.argv[4:]; fr = [int(v) for v in fr.split(",")]; z = np.load(GT); A = z["a"]; HH, WW = A.shape[2:]
def grab(p):
    c = cv2.VideoCapture(p); d = {}; i = 0
    while True:
        ok, f = c.read()
        if not ok: break
        if i in fr: d[i] = cv2.resize(f, (WW, HH), interpolation=cv2.INTER_AREA)
        i += 1
    return d
import os; src = grab(os.environ.get("CLIP") or W[0] + "/clip.mp4"); rows = []
vids = [grab(sorted(glob.glob(w + "/out/**/*.mp4", recursive=True))[0]) for w in W]; mk = [np.load(w + "/trace.npz") for w in W]
for k in fr:
    v = (A[k] > 128).any(0); ys, xs = np.nonzero(v); y0, y1 = max(0, ys.min() - 50), min(HH, ys.max() + 25); x0, x1 = max(0, xs.min() - 40), min(WW, xs.max() + 40)
    cells = [src[k].copy()]
    for d, m in zip(vids, mk):
        f = d[k].copy(); p = np.zeros((HH, WW), np.float32)
        for s in range(4):
            if "%d_%d" % (k, s) in m.files: p = np.maximum(p, cv2.resize(m["%d_%d" % (k, s)], (WW, HH)).astype(np.float32) / 255)
        cells.append(f.copy()); bare = v & (p < 0.5); f[bare] = (0.5 * f[bare] + np.array([0, 0, 127])).astype(np.uint8)
        c, _ = cv2.findContours((p > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(f, c, -1, (0, 255, 0), 1); cells.append(f)
    r = np.hstack([cv2.resize(c[y0:y1, x0:x1], (int((x1 - x0) * 260 / (y1 - y0)), 260)) for c in cells]); cv2.putText(r, str(k), (5, 20), 0, 0.6, (0, 255, 255), 2); rows.append(r)
w = max(r.shape[1] for r in rows); cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(r, 0, 2, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]), [1, 88])
