"""inner_probe.py CLIP.mp4 OUT.mp4 LABEL: where the pasted face's EYES and MOUTH are, against the head's own. insightface's 3D-landmark model (68 points, 2D part)
is read on the input frame and on the output frame. Per band of the head's true turn (make_turn.py _gt.npz): the sideways position of the eyes' centre and of the mouth's
centre in the output minus the input, in head widths, signed in the direction the face is turned (the nose's side): negative = the pasted eyes / mouth sit toward the
camera side of where the head's own are, i.e. the replacement is drawn LESS turned than the head. Also the spread of the 68 points' x (a face turned more is narrower)."""
import sys, numpy as np, cv2
from insightface.app import FaceAnalysis
CLIP, OUT, LABEL = sys.argv[1:4]
g = np.load(CLIP[:-4] + "_gt.npz"); TY = np.asarray(g["yaw"], float); GK = np.asarray(g["kps"], float)
fa = FaceAnalysis(name="buffalo_l", root="/root/.insightface", allowed_modules=["detection", "landmark_3d_68"], providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640))
for m in fa.models.values():
    if getattr(m, "taskname", "") == "detection": m.det_thresh = 0.2
def read(img, gk):
    fs = fa.get(img)
    if not fs: return None
    c = gk.mean(0); f = min(fs, key=lambda q: np.linalg.norm(q.kps.mean(0) - c)); L = f.landmark_3d_68[:, :2].astype(float)
    return dict(eyes=np.vstack([L[36:42], L[42:48]]).mean(0), mouth=L[48:60].mean(0), nose=L[30], xs=(L[:, 0].min(), L[:, 0].max()), w=float(f.bbox[2] - f.bbox[0]))
ci, co = cv2.VideoCapture(CLIP), cv2.VideoCapture(OUT); rows = []; i = 0
while True:
    a, fi = ci.read(); b, fo = co.read()
    if not (a and b): break
    ri, ro = read(fi, GK[i]), read(fo, GK[i])
    if ri and ro: rows.append((abs(TY[i]), np.sign(TY[i]) or 1.0, ri, ro))
    i += 1
print("%s: the pasted eyes and mouth against the head's own (68-point model; head widths; + = more turned than the head, - = less turned)" % LABEL)
print("true turn   | frames | eyes  sideways | mouth sideways | nose sideways | width of the 68 points (output / input)")
for lo, hi in [(0, 30), (30, 45), (45, 60), (60, 70), (70, 76), (76, 80), (80, 86)]:
    s = [r for r in rows if lo <= r[0] < hi]
    if not s: print("%3d-%3d deg | none" % (lo, hi)); continue
    f = lambda k: np.mean([(r[3][k][0] - r[2][k][0]) * r[1] / r[3]["w"] for r in s])
    wd = np.mean([(r[3]["xs"][1] - r[3]["xs"][0]) / max(1.0, (r[2]["xs"][1] - r[2]["xs"][0])) for r in s])
    print("%3d-%3d deg | %3d | %+.3f | %+.3f | %+.3f | %.2f" % (lo, hi, len(s), f("eyes"), f("mouth"), f("nose"), wd))
