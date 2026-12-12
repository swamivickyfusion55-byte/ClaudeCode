"""angle_probe.py CLIP.mp4 OUT.mp4 [LABEL]: the turn of the face the swap pasted, against the turn of the head it was pasted on. insightface's 3D-landmark
model (1k3d68, buffalo_l) reads the head's yaw on the input frame and on the output frame (the same model, the same crop rules); on a make_turn.py clip
(its _gt.npz holds the true yaw) the difference output - input is how far the pasted face is turned differently from the head: a swap that draws the replacement
LESS turned than the head reads a smaller |yaw| on the output. Printed by the head's true turn band: frames read on both, mean / worst (output - input) in the
direction of the turn (negative = less turned), and the mean |yaw| of the input and of the output. Synthetic test clips only."""
import sys, numpy as np, cv2
from insightface.app import FaceAnalysis
CLIP, OUT = sys.argv[1:3]; LABEL = sys.argv[3] if len(sys.argv) > 3 else "out"
g = np.load(CLIP[:-4] + "_gt.npz"); TY = np.asarray(g["yaw"], float)
fa = FaceAnalysis(name="buffalo_l", root="/root/.insightface", allowed_modules=["detection", "landmark_3d_68"], providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
for m in fa.models.values():
    if getattr(m, "taskname", "") == "detection": m.det_thresh = 0.25
def yaw(img):
    fs = fa.get(img)
    if not fs: return None
    f = max(fs, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1]))
    return float(f.pose[1]) if getattr(f, "pose", None) is not None else None
ci, co = cv2.VideoCapture(CLIP), cv2.VideoCapture(OUT)
rows = []; i = 0
while True:
    a, fi = ci.read(); b, fo = co.read()
    if not (a and b): break
    yi, yo = yaw(fi), yaw(fo)
    rows.append((i, TY[i] if i < len(TY) else np.nan, yi, yo)); i += 1
R = rows
bands = [(0, 30), (30, 45), (45, 60), (60, 70), (70, 76), (76, 80), (80, 86), (86, 181)]
print("%s: the turn of the pasted face against the head's (3D-landmark model, yaw degrees; negative difference = the pasted face is LESS turned than the head)" % LABEL)
print("true turn   | frames read on both | head read (|yaw|) | output read (|yaw|) | output - head: mean, worst")
for lo, hi in bands:
    sel = [(abs(t), yi, yo) for (_, t, yi, yo) in R if lo <= abs(t) < hi and yi is not None and yo is not None]
    if not sel: print("%3d-%3d deg | none" % (lo, hi)); continue
    d = [(abs(yo) - abs(yi)) for (_, yi, yo) in sel]
    print("%3d-%3d deg | %3d | %5.1f | %5.1f | %+5.1f, %+5.1f" % (lo, hi, len(sel), np.mean([abs(s[1]) for s in sel]), np.mean([abs(s[2]) for s in sel]), np.mean(d), min(d)))
