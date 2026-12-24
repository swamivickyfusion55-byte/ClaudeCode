"""turn_features.py CLIP.mp4 [head]: what can tell a face in profile (up to ~88 deg) from a head turned past it. Per band of the TRUE turn: the 3D model's turn / nod / tilt,
the detector's score, the 5 points' nose offset, the box's shape."""
import sys, types, numpy as np, cv2, logging; logging.disable(50)
g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, "/home/user/ClaudeCode/v11.2.231_SteadySide"); import swap_engine as E
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_2d_106"], providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.28)
c = sys.argv[1]; g = np.load(c[:-4] + "_gt.npz"); Y = np.abs(np.asarray(g["yaw"], float)); K = np.asarray(g["kps"])
if Y.ndim > 1: h = int(sys.argv[2]) if len(sys.argv) > 2 else 0; Y, K = Y[:, h], K[:, h]
cap = cv2.VideoCapture(c); R = []; i = -1
while True:
    ok, f = cap.read(); i += 1
    if not ok: break
    if i % 2 or Y[i] < 55: continue
    ctr = K[i].mean(0); fs = [q for q in fa.get(f) if np.linalg.norm((q.bbox[:2] + q.bbox[2:]) / 2 - ctr) < 0.8 * (q.bbox[3] - q.bbox[1])]
    if not fs: R.append([Y[i], 0] + [np.nan] * 6); continue
    q = max(fs, key=lambda q: q.det_score); r = E.turn_pose(f, q) or (np.nan,) * 3; b = q.bbox; vis = float(g["vis"][i] if np.ndim(g["vis"][i]) == 0 else g["vis"][i][0])
    R.append([Y[i], 1, r[0], r[1], r[2], q.det_score, E._yaw_offset(q.kps), (b[2] - b[0]) / (b[3] - b[1])])
R = np.array(R); print(c.split("/")[-1], "| true turn | frames found | read turn median (p10-p90) | nod | tilt | score | nose offset | box w/h")
for lo, hi in ((55, 65), (65, 72), (72, 78), (78, 84), (84, 88), (88, 93), (93, 100), (100, 111)):
    m = (R[:, 0] >= lo) & (R[:, 0] < hi)
    if not m.any(): continue
    q = R[m & (R[:, 1] > 0)]; p = lambda k: "%5.2f (%5.2f-%5.2f)" % tuple(np.nanpercentile(q[:, k], (50, 10, 90))) if len(q) else "-"
    print("%3d-%3d | %d/%d | %s | %s | %s | %s | %s | %s" % (lo, hi, len(q), m.sum(), p(2), p(3), p(4), p(5), p(6), p(7)))
