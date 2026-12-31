"""angle.py CLIP OUT_VIDEO GT LABEL [step]: are the pasted eyes, nose and mouth where the footage's own are, and is the head tilted and turned the same? Both pictures are
read by the same detector and 3D-landmark model; the truth picks who is who. Errors in face widths and degrees, split by how far the head is really turned."""
import sys, glob, os, numpy as np, cv2, warnings; warnings.filterwarnings("ignore")
import onnxruntime as ort; from insightface.app import FaceAnalysis
S = "/tmp/claude-0/s/646435861116/scratchpad"; clip, out, GT, lab = sys.argv[1:5]; st = int(sys.argv[5]) if len(sys.argv) > 5 else 3
if os.path.isdir(out): out = sorted(glob.glob(out + "/out/**/*.mp4", recursive=True))[0]
root = os.environ.get("IF_ROOT") or os.path.expanduser("~/.insightface")
o = ort.SessionOptions(); o.intra_op_num_threads = 2
fa = FaceAnalysis("buffalo_l", root=root, allowed_modules=["detection", "landmark_3d_68"], providers=["CPUExecutionProvider"], sess_options=o); fa.prepare(ctx_id=-1, det_size=(480, 480), det_thresh=0.25)
z = np.load(GT); K, Y = z["kps"], z["yaw"]; a, b = cv2.VideoCapture(clip), cv2.VideoCapture(out); R = []; i = -1
while True:
    i += 1; oa, x = a.read(); ob, y = b.read()
    if not oa or not ob or i >= len(K): break
    if i % st: continue
    if y.shape != x.shape: y = cv2.resize(y, (x.shape[1], x.shape[0]))
    fx, fy = fa.get(x), fa.get(y)
    for h in range(K.shape[1]):
        c = K[i, h].mean(0); w = 2.2 * np.linalg.norm(K[i, h, 3:].mean(0) - K[i, h, :2].mean(0))
        near = lambda F: min(F, key=lambda f: np.linalg.norm(f.kps.mean(0) - c), default=None)
        p, q = near(fx), near(fy)
        if p is None: continue
        if np.linalg.norm(p.kps.mean(0) - c) > 0.35 * w: continue
        if q is None or np.linalg.norm(q.kps.mean(0) - c) > 0.5 * w: R.append((abs(Y[i, h]), np.nan, np.nan, np.nan, np.nan)); continue
        up = lambda k: np.degrees(np.arctan2(*(k[:2].mean(0) - k[3:].mean(0))))
        eye = np.linalg.norm(p.kps[:2].mean(0) - q.kps[:2].mean(0)) / w; al = np.linalg.norm(p.kps - q.kps, axis=1).mean() / w
        d = (up(p.kps) - up(q.kps) + 180) % 360 - 180; R.append((abs(Y[i, h]), eye, al, abs(d), abs(float(p.pose[1] - q.pose[1]))))
R = np.array(R)
for lo, hi in ((0, 30), (30, 60), (60, 75), (75, 90), (90, 120)):
    r = R[(R[:, 0] >= lo) & (R[:, 0] < hi)]
    if len(r): print("%-10s turned %2d-%3d deg: %3d faces | eyes off %.3f (worst %.3f) | all five points off %.3f | tilt off %.1f deg | turn off %.1f deg | not found again %d"
                     % (lab, lo, hi, len(r), np.nanmean(r[:, 1]), np.nanmax(r[:, 1]), np.nanmean(r[:, 2]), np.nanmean(r[:, 3]), np.nanmean(r[:, 4]), int(np.isnan(r[:, 1]).sum())))
