"""lie_probe.py CLIP [step]: per frame of a make_turn.py clip: does the detector find the head, how far its 5 points are from the true ones,
the 106-point outline against the true visible face (IoU), and what the 3D-landmark model reads for the turn - as the job sees the frame,
and with the frame first turned upright (the head's own up direction)."""
import sys, numpy as np, cv2
from insightface.app import FaceAnalysis
CLIP = sys.argv[1]; STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 10
g = np.load(CLIP[:-4] + "_gt.npz"); KP = g["kps"]; Y = g["yaw"]; R = g["roll"]; A = g["a"]; UP = g["up"]
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "landmark_2d_106", "landmark_3d_68"])
fa.prepare(ctx_id=-1, det_size=(640, 640)); fa.det_thresh = 0.28
for m in fa.models.values():
    if getattr(m, "taskname", "") == "detection": m.det_thresh = 0.28
cap = cv2.VideoCapture(CLIP); i = 0
def best(fs, kp):
    if not fs: return None
    return min(fs, key=lambda f: float(np.linalg.norm(f.kps.mean(0) - kp.mean(0))))
def iou(L, vis):
    m = np.zeros(vis.shape, np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(np.round(L).astype(np.int32)), 1)
    return float((m.astype(bool) & vis).sum()) / max(1, float((m.astype(bool) | vis).sum()))
print("frame true_yaw roll | as is: found score kp_err iou106 yaw3d | upright: found score kp_err iou106 yaw3d")
while True:
    ok, f = cap.read()
    if not ok: break
    if i % STEP == 0:
        kp = KP[i]; vis = cv2.resize(A[i], (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        ed = float(np.linalg.norm(kp[0] - kp[1])) + 1e-6
        row = ["%3d %5.0f %5.0f |" % (i, Y[i], R[i])]
        # as is
        fs = fa.get(f); b = best(fs, kp)
        if b is None: row.append("  -    -     -     -     -   |")
        else: row.append("  y %.2f %5.2f %5.2f %4.0f/%3.0f/%3.0f |" % (b.det_score, float(np.linalg.norm(b.kps - kp, axis=1).mean()) / ed, iou(b.landmark_2d_106, vis), b.pose[1], b.pose[0], b.pose[2]))
        # upright: turn the frame about the face centre so the head's up points up
        c = tuple(float(v) for v in kp.mean(0))
        ev = kp[1] - kp[0]; th = float(np.degrees(np.arctan2(ev[1], ev[0])))
        Mr = None
        for sgn in (1.0, -1.0):
            Mt = cv2.getRotationMatrix2D(c, sgn * th, 1.0); kt = kp @ Mt[:, :2].T + Mt[:, 2]
            if abs(kt[1, 1] - kt[0, 1]) < 0.2 * abs(kt[1, 0] - kt[0, 0]) and kt[1, 0] > kt[0, 0]: Mr = Mt; break
        if Mr is None: Mr = cv2.getRotationMatrix2D(c, th, 1.0)
        fr = cv2.warpAffine(f, Mr, (f.shape[1], f.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        IMr = cv2.invertAffineTransform(Mr)
        fs2 = fa.get(fr); kpr = kp @ Mr[:, :2].T + Mr[:, 2]; b2 = best(fs2, kpr)
        if b2 is None: row.append("  -    -     -     -     -")
        else:
            Lb = b2.landmark_2d_106 @ IMr[:, :2].T + IMr[:, 2]; kb = b2.kps @ IMr[:, :2].T + IMr[:, 2]
            row.append("  y %.2f %5.2f %5.2f %4.0f/%3.0f/%3.0f" % (b2.det_score, float(np.linalg.norm(kb - kp, axis=1).mean()) / ed, iou(Lb, vis), b2.pose[1], b2.pose[0], b2.pose[2]))
        print(" ".join(row), flush=True)
    i += 1
