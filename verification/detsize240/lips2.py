"""lips2.py IMAGE: which 106-point indices are the lips, measured on a real photograph.

For every run of consecutive indices it reports where that run sits in the face box, so the lip runs identify themselves
by position rather than by a table nobody could cite."""
import sys, os, cv2, numpy as np
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", root=os.environ.get("PHOENIX_MODEL_DIR", "."),
                  providers=["CPUExecutionProvider"], allowed_modules=["detection", "landmark_2d_106"])
fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.3)
img = cv2.imread(sys.argv[1])
for fi, f in enumerate(fa.get(img)):
    p = np.asarray(f.landmark_2d_106, np.float32)
    b = f.bbox; w, h = b[2] - b[0], b[3] - b[1]
    rel = (p - np.array([b[0], b[1]], np.float32)) / np.array([w, h], np.float32)
    print("face %d  box %.0fx%.0f px" % (fi, w, h))
    for a, z, name in [(52, 64, "52-63"), (64, 72, "64-71"), (72, 87, "72-86"), (87, 97, "87-96")]:
        q = rel[a:z]
        print("   %-7s n=%2d  centre x %.2f y %.2f   width %.2f  height %.2f of the face box"
              % (name, len(q), q[:, 0].mean(), q[:, 1].mean(), np.ptp(q[:, 0]), np.ptp(q[:, 1])))
    A, B = p[52:64], p[64:72]
    hull = cv2.convexHull(np.round(A).astype(np.int32))
    inside = sum(1 for t in B if cv2.pointPolygonTest(hull, (float(t[0]), float(t[1])), False) >= 0)
    print("   of the 8 points 64-71, %d of 8 lie inside the hull of 52-63" % inside)
    print("   52-63 spans %.1f x %.1f px, 64-71 spans %.1f x %.1f px"
          % (np.ptp(A[:, 0]), np.ptp(A[:, 1]), np.ptp(B[:, 0]), np.ptp(B[:, 1])))
    break
