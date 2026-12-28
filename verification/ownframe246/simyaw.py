"""simyaw.py PACK CLIP GT LABEL: ArcFace similarity to the FRONTAL frame, against the head's true turn.
The identity gate's rescue floor is 0.25 and its wall 0.38."""
import sys, os, numpy as np, cv2
sys.path.insert(0, sys.argv[1]); os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import insightface
app = insightface.app.FaceAnalysis(name="buffalo_l", root=os.environ.get("PHOENIX_MODEL_DIR", "."),
                                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(480, 480))
Y = np.load(sys.argv[3])["yaw"]
cap = cv2.VideoCapture(sys.argv[2]); rows = []; i = 0
while True:
    ok, fr = cap.read()
    if not ok or i >= len(Y): break
    fs = app.get(fr)
    if fs:
        f = max(fs, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
        e = getattr(f, "normed_embedding", None)
        if e is not None: rows.append((abs(float(Y[i][0])), np.asarray(e, np.float32)))
    i += 1
cap.release()
if len(rows) < 6: print(sys.argv[4], "| too few"); sys.exit(0)
ref = min(rows, key=lambda r: r[0])[1]          # the most frontal frame is the reference
print("%s  (reference = the most frontal frame, %.0f deg)" % (sys.argv[4], min(r[0] for r in rows)))
band = [(0,20),(20,40),(40,55),(55,70),(70,85),(85,200)]
for lo, hi in band:
    v = [float(np.dot(e, ref)) for y, e in rows if lo <= y < hi]
    if not v: continue
    v = np.array(v)
    print("   %3d-%3d deg: %2d frames, similarity median %.2f (lowest %.2f) | under the 0.25 floor: %2d | under the 0.38 wall: %2d"
          % (lo, hi, len(v), float(np.median(v)), v.min(), int((v < 0.25).sum()), int((v < 0.38).sum())))
