"""feature_probe.py CLIP.mp4 OUT.mp4 LABEL: where the pasted face's features (eyes, nose tip, mouth corners) are, against where the head's are. On a make_turn.py clip
(its _gt.npz: the TRUE 5 points per frame, also when hidden) the detector's 5 points are read on the input frame and on the output frame; per band of the head's true turn
the mean distance to the truth in head heights (input = the detector's own error; output = that plus what the swap moved), and the signed sideways offset of the
output's nose tip against the input's (in head widths; positive = toward the way the face is turned, i.e. the pasted face is MORE turned than the head's own)."""
import sys, numpy as np, cv2
from insightface.app import FaceAnalysis
CLIP, OUT, LABEL = sys.argv[1:4]
g = np.load(CLIP[:-4] + "_gt.npz"); TY = np.asarray(g["yaw"], float); GK = np.asarray(g["kps"], float)
fa = FaceAnalysis(name="buffalo_l", root="/root/.insightface", allowed_modules=["detection"], providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640))
for m in fa.models.values():
    if getattr(m, "taskname", "") == "detection": m.det_thresh = 0.2
def read(img, gk):
    fs = fa.get(img)
    if not fs: return None
    c = gk.mean(0); f = min(fs, key=lambda q: np.linalg.norm(q.kps.mean(0) - c))
    return f.kps.astype(float), float(f.bbox[3] - f.bbox[1]), float(f.bbox[2] - f.bbox[0])
ci, co = cv2.VideoCapture(CLIP), cv2.VideoCapture(OUT); rows = []; i = 0
while True:
    a, fi = ci.read(); b, fo = co.read()
    if not (a and b): break
    ri, ro = read(fi, GK[i]), read(fo, GK[i])
    if ri and ro: rows.append((abs(TY[i]), np.sign(TY[i]) or 1.0, GK[i], ri, ro))
    i += 1
print("%s: pasted face's features against the head's (5 points; errors in head heights; offset in head widths, + = the pasted face more turned than the head)" % LABEL)
print("true turn   | frames | error input | error output | output nose - input nose (sideways)")
for lo, hi in [(0, 30), (30, 45), (45, 60), (60, 70), (70, 76), (76, 80), (80, 86)]:
    s = [r for r in rows if lo <= r[0] < hi]
    if not s: print("%3d-%3d deg | none" % (lo, hi)); continue
    ei = np.mean([np.linalg.norm(r[3][0] - r[2], axis=1).mean() / r[3][1] for r in s]); eo = np.mean([np.linalg.norm(r[4][0] - r[2], axis=1).mean() / r[4][1] for r in s])
    off = np.mean([(r[4][0][2][0] - r[3][0][2][0]) * r[1] / r[4][2] for r in s])
    print("%3d-%3d deg | %3d | %.3f | %.3f | %+.3f" % (lo, hi, len(s), ei, eo, off))
