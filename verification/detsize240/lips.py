"""lips.py CLIP: which of insightface's 106 points are the OUTER lip and which the INNER one.

Measured, not assumed: the inner contour must sit inside the outer one's hull and be smaller in both directions."""
import sys, os, cv2, numpy as np
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", root=os.environ.get("PHOENIX_MODEL_DIR", "."),
                  providers=["CPUExecutionProvider"], allowed_modules=["detection", "landmark_2d_106"])
fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.28)
cap = cv2.VideoCapture(sys.argv[1]); best = None
for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
    ok, fr = cap.read()
    if not ok:
        break
    g = fa.get(fr)
    if not g or getattr(g[0], "landmark_2d_106", None) is None:
        continue
    p = np.asarray(g[0].landmark_2d_106, np.float32)
    gap = float(np.ptp(p[64:72, 1]))          # how open the inner contour is
    if best is None or gap > best[0]:
        best = (gap, p, i)
cap.release()
assert best, "no landmarks"
gap, p, i = best
A, B = p[52:64], p[64:72]
hull = cv2.convexHull(np.round(A).astype(np.int32))
inside = sum(1 for q in B if cv2.pointPolygonTest(hull, (float(q[0]), float(q[1])), False) >= 0)
print("widest-open frame %d" % i)
print("points 52-63 (%d points): width %.1f px, height %.1f px" % (len(A), np.ptp(A[:, 0]), np.ptp(A[:, 1])))
print("points 64-71 (%d points): width %.1f px, height %.1f px" % (len(B), np.ptp(B[:, 0]), np.ptp(B[:, 1])))
print("of the 8 points 64-71, %d lie INSIDE the hull of 52-63" % inside)
print("verdict: 52-63 is the %s contour, 64-71 the %s one"
      % (("OUTER", "INNER") if (inside >= 6 and np.ptp(B[:, 0]) < np.ptp(A[:, 0])) else ("?", "?")))
