"""hidden_read.py STEPS.pkl CLIP.mp4: which model, shown what, places a face that is partly behind another best? The covered head (A) against its true 5 points, in face heights."""
import sys, pickle, numpy as np, cv2, logging; logging.disable(50)
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_2d_106", "landmark_3d_68"], providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.2)
L3 = fa.models["landmark_3d_68"]; L2 = fa.models["landmark_2d_106"]; DET = fa.det_model
from insightface.app.common import Face
S = {g: r for g, r, _ in pickle.load(open(sys.argv[1], "rb"))}; K = np.load(sys.argv[2][:-4] + "_gt.npz")["kps"]; cap = cv2.VideoCapture(sys.argv[2])
def five3(p): p = p[:, :2]; return np.stack([p[36:42].mean(0), p[42:48].mean(0), p[30], p[48], p[54]])
def head(l):
    t = l[:, 1].min(); h = np.ptp(l[:, 1]); f = l[l[:, 1] < t + .35 * h].copy(); f[:, 1] -= .35 * h; return np.vstack([l, f])
R = {}
def add(n, p, k, h): R.setdefault(n, []).append([*((p - k).mean(0) / h), np.linalg.norm(p - k, axis=1).mean() / h] if p is not None else [np.nan] * 3)
i = -1
while True:
    ok, f = cap.read(); i += 1
    if not ok: break
    if i not in S or not (50 <= i <= 124) or i % 3 or 1 not in S[i] or 0 not in S[i]: continue
    k = K[i][0]; h = 1.9 * np.linalg.norm(k[:2].mean(0) - k[3:].mean(0)); A, B = S[i][0], S[i][1]; add("detector as used", A["kps"], k, h)
    lb = head(np.asarray(B["lmk"], float)); n = np.sign(lb[:, 0].mean() - k[:, 0].mean()); w = np.ptp(lb[:, 0]); ext = lb[:, :].copy(); ext[:, 0] += n * .9 * w; nose = lb.copy(); nose[:, 0] -= n * .06 * w
    m = np.zeros(f.shape[:2], np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(np.vstack([lb, ext, nose]).astype(np.int32)), 255)
    fills = {"as it is": f, "partner grey": np.where(m[..., None] > 0, np.uint8(127), f), "partner blurred away": np.where(m[..., None] > 0, cv2.GaussianBlur(cv2.inpaint(cv2.resize(f, None, fx=.25, fy=.25), cv2.resize(m, None, fx=.25, fy=.25), 5, cv2.INPAINT_TELEA), (0, 0), 6).repeat(4, 0).repeat(4, 1)[:f.shape[0], :f.shape[1]], f)}
    c = k.mean(0); true_box = np.float32([c[0] - .42 * h, c[1] - .62 * h, c[0] + .42 * h, c[1] + .55 * h])
    for nm, im in fills.items():
        bs, ks = DET.detect(im, max_num=0, metric="default"); best = None
        if len(bs):
            j = int(np.argmin([np.linalg.norm((b[:2] + b[2:4]) / 2 - c) for b in bs]))
            if np.linalg.norm((bs[j][:2] + bs[j][2:4]) / 2 - c) < .6 * h: best = j
        add("detector, " + nm, ks[best] if best is not None else None, k, h)
        for bn, bx in (("its own box", bs[best][:4] if best is not None else None), ("a box of the right size and place", true_box)):
            if bx is None: add("3D model, %s, %s" % (nm, bn), None, k, h); continue
            add("3D model, %s, %s" % (nm, bn), five3(np.asarray(L3.get(im, Face(bbox=np.float32(bx), det_score=.9)))), k, h)
print("%-62s | found | off: mean, worst | sideways, up-down (mean) | shake" % "covered head A, frames 50-124")
for n, v in R.items():
    v = np.array(v); q = ~np.isnan(v[:, 0]); d = np.diff(v[:, :2], axis=0); print("%-62s | %2d/%d | %.2f %.2f | %+.2f %+.2f | %.3f" % (n, q.sum(), len(v), np.nanmean(v[:, 2]), np.nanmax(v[:, 2]), np.nanmean(v[:, 0]), np.nanmean(v[:, 1]), np.nanmean(np.linalg.norm(d, axis=1))))
