"""idsim.py PACK IMAGE LABEL: what similarity does ArcFace give the SAME face across frames?

A known, smooth motion is applied to a still picture, so the face is the same person throughout.
Whatever the embeddings score against the first frame's is the best this pipeline can expect for
one person. The identity gate's floor is 0.25 and its wall 0.38."""
import sys, os, math, numpy as np, cv2
sys.path.insert(0, sys.argv[1]); os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
IMG, LAB = sys.argv[2], sys.argv[3]
GRAIN = len(sys.argv) > 4 and sys.argv[4] == "grain"
import insightface
app = insightface.app.FaceAnalysis(name="buffalo_l", root=os.environ.get("PHOENIX_MODEL_DIR", "."),
                                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(480, 480))
im = cv2.imread(IMG); H, W = im.shape[:2]
rng = np.random.default_rng(3); N = 24
embs, anchor = [], [None]
for i in range(N):
    dx, dy = 18.0 * math.sin(2*math.pi*i/N), 7.0 * math.sin(4*math.pi*i/N)
    s = 1.0 + 0.05 * math.sin(2*math.pi*i/N)
    M = np.array([[s,0,dx+(1-s)*W/2],[0,s,dy+(1-s)*H/2]], np.float32)
    fr = cv2.warpAffine(im, M, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if GRAIN:
        fr = np.clip(fr.astype(np.int16)+rng.normal(0,9,fr.shape).astype(np.int16),0,255).astype(np.uint8)
        fr = cv2.imdecode(cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY,55])[1], cv2.IMREAD_COLOR)
    fs = app.get(fr)
    if not fs: continue
    Mi = cv2.invertAffineTransform(M)
    def home(f):
        k = np.asarray(f.kps, np.float64)
        return cv2.transform(k.reshape(-1,1,2).astype(np.float32), Mi).reshape(-1,2).mean(axis=0)
    if anchor[0] is None:
        f = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])); anchor[0] = home(f)
    else:
        f = min(fs, key=lambda x: float(np.linalg.norm(home(x)-anchor[0])))
        anchor[0] = 0.7*anchor[0] + 0.3*home(f)
    e = getattr(f, "normed_embedding", None)
    if e is not None: embs.append(np.asarray(e, np.float32))
if len(embs) < 4:
    print(LAB, "| only", len(embs), "embeddings"); sys.exit(0)
ref = embs[0]
sims = np.array([float(np.dot(e, ref)) for e in embs[1:]])
print("%-32s same person against frame 1: median %.2f, lowest %.2f, highest %.2f | under the 0.25 floor on %d of %d | under the 0.38 wall on %d"
      % (LAB, float(np.median(sims)), sims.min(), sims.max(), int((sims < 0.25).sum()), len(sims), int((sims < 0.38).sum())))
