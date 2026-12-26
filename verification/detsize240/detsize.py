"""detsize.py PACK CLIP: does the detector lose a face as it fills more of the frame, and does a smaller input find it again?

Takes one frame, makes versions where the face fills 20-85% of the frame height, and runs SCRFD at several input sizes.
Tests insightface issue #1518 (the keypoint models under-score large faces) on THIS build, with no footage of the user's.
"""
import sys, os, cv2, numpy as np
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
from insightface.app import FaceAnalysis

cap = cv2.VideoCapture(sys.argv[2]); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, fr = cap.read(); cap.release()
assert ok, "no frame"
fa = FaceAnalysis(name="buffalo_l", root=os.environ.get("PHOENIX_MODEL_DIR", "."),
                  providers=["CPUExecutionProvider"],
                  allowed_modules=["detection", "landmark_2d_106"])
H, W = fr.shape[:2]

# find the face once, generously, to know where it is
fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.1)
f0 = fa.get(fr)
assert f0, "no face in the source frame"
b = f0[0].bbox
cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
fh = float(b[3] - b[1])

print("source frame %dx%d; the face is %.0f px tall (%.0f%% of the frame)" % (W, H, fh, 100 * fh / H))
sizes = [640, 512, 480, 384, 320, 256]
print("\n%-12s" % "face fills" + "".join("%12s" % ("%dx%d" % (s, s)) for s in sizes))
for want in (0.20, 0.35, 0.50, 0.65, 0.80):
    # cut a window round the face so the face fills `want` of the height, then resize to 1280x720
    wh = fh / want
    ww = wh * 16.0 / 9.0
    x0, y0 = cx - ww / 2, cy - wh / 2
    M = np.array([[1280.0 / ww, 0, -x0 * 1280.0 / ww], [0, 720.0 / wh, -y0 * 720.0 / wh]], np.float32)
    img = cv2.warpAffine(fr, M, (1280, 720), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # where the face really is in this version
    tb = np.array([640 - 1280 * fh * 16.0 / 9.0 / wh / 2 * 0, 0, 0, 0])
    tcx, tcy = 640.0, 360.0
    row = []
    for s in sizes:
        fa.prepare(ctx_id=-1, det_size=(s, s), det_thresh=0.28)
        g = fa.get(img)
        hit = [q for q in g if abs((q.bbox[0] + q.bbox[2]) / 2 - tcx) < 0.25 * 1280 and abs((q.bbox[1] + q.bbox[3]) / 2 - tcy) < 0.25 * 720]
        row.append("%s @%.2f/%d" % ("YES" if hit else "no ", max((float(q.det_score) for q in hit), default=0.0), len(g)))
    print("%-12s" % ("%.0f%%" % (100 * want)) + "".join("%12s" % v for v in row))
print("\n(each cell: was the real face found @ its score / how many boxes in all; det_thresh 0.28, as in a job)")
print("the face sits in the middle of every version, so a box within a quarter-frame of the centre is the real one")
