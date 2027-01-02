"""roll.py: how often the detector (SCRFD, 480, threshold 0.28, as the job uses it) finds a clear head turned in the picture by 0-180 deg, and where; on rendered heads, front and side."""
import sys, numpy as np, cv2, warnings; warnings.filterwarnings("ignore")
import onnxruntime as ort; from insightface.app import FaceAnalysis
S = "/tmp/claude-0/s/646435861116/scratchpad"; o = ort.SessionOptions(); o.intra_op_num_threads = 1
fa = FaceAnalysis("buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"], sess_options=o); fa.prepare(ctx_id=-1, det_size=(480, 480), det_thresh=0.28)
which = sys.argv[1]; clip, fr = {"front": ("cv/turn_grain", range(0, 70, 7)), "side": ("mv/away_grain", [34, 36, 38, 40, 42, 44, 46, 108, 110, 112]), "kiss": ("mv/kiss_grain", range(54, 126, 7))}[which]
c = cv2.VideoCapture(S + "/" + clip + ".mp4"); K = np.load(S + "/" + clip.replace("_grain", "") + "_gt.npz")["kps"]; F = {}; i = 0
while True:
    ok, f = c.read()
    if not ok: break
    if i in fr: F[i] = f
    i += 1
for a in range(0, 181, 15):
    hit = n = false = 0; sc = []; err = []
    for i, f in F.items():
        H, W = f.shape[:2]; D = 1470; M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0); M[:, 2] += (D / 2 - W / 2, D / 2 - H / 2)
        g = cv2.warpAffine(f, M, (D, D), borderMode=cv2.BORDER_REPLICATE); s = 840 / D; g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        fs = fa.get(g); used = set()
        for h in range(K.shape[1]):
            k = (K[i, h] @ M[:, :2].T + M[:, 2]) * s; w = 2.2 * np.linalg.norm(k[3:].mean(0) - k[:2].mean(0)); n += 1
            e = [(np.linalg.norm(q.kps - k, axis=1).mean() / w, j) for j, q in enumerate(fs)]
            if e and min(e)[0] < 0.25: hit += 1; err.append(min(e)[0]); sc.append(fs[min(e)[1]].det_score); used.add(min(e)[1])
        false += len([q for j, q in enumerate(fs) if j not in used])
    print("%-6s turned %3d deg: found %2d of %2d | score %.2f | points off %.3f | false finds %d" % (which, a, hit, n, np.mean(sc) if sc else 0, np.mean(err) if err else 0, false))
