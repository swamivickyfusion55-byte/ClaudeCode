"""score.py CLIP GT : the detector's score and how far its points are off (face widths), frame by frame, with how much of the face is covered."""
import sys, numpy as np, cv2, warnings; warnings.filterwarnings("ignore")
import onnxruntime as ort; from insightface.app import FaceAnalysis
o = ort.SessionOptions(); o.intra_op_num_threads = 1
fa = FaceAnalysis("buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"], sess_options=o); fa.prepare(ctx_id=-1, det_size=(480, 480), det_thresh=0.2)
z = np.load(sys.argv[2]); K = z["kps"]; A = z["a"]; O = z["o"]; c = cv2.VideoCapture(sys.argv[1]); i = -1; sc, off, cov = [], [], []
while True:
    ok, f = c.read(); i += 1
    if not ok or i >= len(K): break
    f = cv2.resize(f, None, fx=840 / f.shape[1], fy=840 / f.shape[1]); k = K[i, 0] * (840 / 1280); w = 2.2 * np.linalg.norm(k[3:].mean(0) - k[:2].mean(0)); fs = fa.get(f)
    e = min([(np.linalg.norm(q.kps - k, axis=1).mean() / w, float(q.det_score)) for q in fs] or [(9, 0)]); sc.append(e[1] if e[0] < .5 else 0); off.append(min(e[0], .99)); cov.append((A[i][0] > 128).sum())
m = np.array(cov, float); print("visible%", " ".join("%2d" % min(99, 100 * v / m.max()) for v in m)); print("score%  ", " ".join("%2d" % (100 * v) for v in sc)); print("off%    ", " ".join("%2d" % (100 * v) for v in off))
