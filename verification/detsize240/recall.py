"""recall.py CLIP size1,size2,...: how often the detector finds the face on every frame of a clip, per input size.

The point is motion blur: a still-frame test said 256 finds a face as well as 640, but a job's frames are not stills."""
import sys, os, cv2, numpy as np
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", root=os.environ.get("PHOENIX_MODEL_DIR", "."),
                  providers=["CPUExecutionProvider"], allowed_modules=["detection"])
sizes = [int(v) for v in sys.argv[2].split(",")]
cap = cv2.VideoCapture(sys.argv[1]); frames = []
while True:
    okf, fr = cap.read()
    if not okf:
        break
    frames.append(fr)
cap.release()
import time
print("%-28s %8s %8s %9s" % (os.path.basename(sys.argv[1]) + "  (%d frames)" % len(frames), "found", "mean score", "ms/frame"))
for s in sizes:
    fa.prepare(ctx_id=-1, det_size=(s, s), det_thresh=0.28)
    n, sc, t0 = 0, [], time.perf_counter()
    for fr in frames:
        g = fa.get(fr)
        if g:
            n += 1; sc.append(max(float(q.det_score) for q in g))
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(frames))
    print("   %-25s %5d/%d %8.2f %9.0f" % ("%dx%d" % (s, s), n, len(frames), float(np.mean(sc)) if sc else 0.0, ms))
