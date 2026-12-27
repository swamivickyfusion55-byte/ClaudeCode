"""tremble.py PACK IMAGE LABEL [grain]: does REAL facial texture make the detector's 5 points tremble?

The question 11.2.246 turns on.  A known, smooth motion is applied to a still picture, so where the
face is on every frame is known exactly.  Whatever the detector reports BEYOND that known motion is
its own tremble - the thing the jiggle filter exists to hold.  No swap is produced: this runs the
detector alone.
"""
import sys, os, math, numpy as np, cv2
sys.path.insert(0, sys.argv[1]); os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
IMG, LAB = sys.argv[2], sys.argv[3]
GRAIN = len(sys.argv) > 4 and sys.argv[4] == "grain"
import insightface
im = cv2.imread(IMG)
app = insightface.app.FaceAnalysis(name="buffalo_l",
                                   root=os.environ.get("PHOENIX_MODEL_DIR", "."),
                                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(480, 480))   # the size the engine uses since 11.2.242

N, rng, anchor = 40, np.random.default_rng(3), [None]
H, W = im.shape[:2]
read, truth = [], []
for i in range(N):
    # a known, smooth motion: a slow pan and a slow zoom, nothing else
    dx, dy = 18.0 * math.sin(2 * math.pi * i / N), 7.0 * math.sin(4 * math.pi * i / N)
    s = 1.0 + 0.05 * math.sin(2 * math.pi * i / N)
    M = np.array([[s, 0, dx + (1 - s) * W / 2], [0, s, dy + (1 - s) * H / 2]], np.float32)
    fr = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if GRAIN:
        fr = np.clip(fr.astype(np.int16) + rng.normal(0, 9, fr.shape).astype(np.int16), 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 55])
        fr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    fs = app.get(fr)
    if not fs:
        continue
    Mi0 = cv2.invertAffineTransform(M)
    # follow the SAME person: the face nearest where the first frame's face sits once the known
    # motion is undone.  Picking "the largest" lets a six-face picture swap people between frames
    # and reads that as tremble.
    def home(f):
        k = np.asarray(f.kps, np.float64)
        return cv2.transform(k.reshape(-1, 1, 2).astype(np.float32), Mi0).reshape(-1, 2).mean(axis=0)
    if anchor[0] is None:
        f = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        anchor[0] = home(f)
    else:
        f = min(fs, key=lambda x: float(np.linalg.norm(home(x) - anchor[0])))
        if float(np.linalg.norm(home(f) - anchor[0])) > 0.6 * float(
                np.linalg.norm(np.asarray(f.kps)[0] - np.asarray(f.kps)[1])) * 3.0:
            continue                      # nobody near where that person was: not that person
        anchor[0] = 0.7 * anchor[0] + 0.3 * home(f)
    read.append((i, np.asarray(f.kps, np.float64), M))
if len(read) < 6:
    print(LAB, "| the detector found a face on only", len(read), "of", N, "frames"); sys.exit(0)

# put every reading back into the still picture's own frame, where it must not move at all
back = []
for i, k, M in read:
    Mi = cv2.invertAffineTransform(M)
    back.append(cv2.transform(k.reshape(-1, 1, 2).astype(np.float32), Mi).reshape(-1, 2))
back = np.array(back, np.float64)
ref = np.median(back, axis=0)
scale = float(np.linalg.norm(ref[:2].mean(axis=0) - ref[3:5].mean(axis=0))) + 1e-6
spread = float(np.mean(np.linalg.norm(back - ref, axis=2)))
step = float(np.mean(np.linalg.norm(np.diff(back, axis=0), axis=2)))
print("%-34s | the detector wanders %.2f px (%.2f%% of the eye-mouth distance), %.2f px a frame"
      " | eye-mouth %.0f px | %d of %d frames"
      % (LAB, spread, 100.0 * spread / scale, step, scale, len(read), N))
