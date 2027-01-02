"""sidelook.py WD CLIP OUT frames : the two outlines and five points the side rule was given, and the side it kept, drawn on the footage."""
import sys, pickle, numpy as np, cv2
wd, clip, out, fr = sys.argv[1:5]; fr = [int(v) for v in fr.split(",")]; D = pickle.load(open(wd + "/side.pkl", "rb")); c = cv2.VideoCapture(clip); F = {}; i = 0
while True:
    ok, f = c.read()
    if not ok: break
    if i in fr: F[i] = f
    i += 1
R = []
for g in fr:
    row = []
    for d in [x for x in D if x["g"] == g][:2]:
        al = d.get("al"); S = d["size"]; M = d["M"].reshape(2, 3)
        if al is None: continue
        im = al.copy(); p = lambda q: np.round(q.reshape(-1, 2) @ M[:, :2].T + M[:, 2]).astype(np.int32)
        for q, col in ((d["lmk"], (0, 255, 0)), (d["plmk"], (0, 0, 255))): [cv2.circle(im, tuple(int(v) for v in t), 1, col, -1) for t in p(q)]
        for q, col in ((d["kps"], (255, 255, 0)), (d["pkps"], (255, 0, 255))): [cv2.circle(im, tuple(int(v) for v in t), 4, col, 2) for t in p(q)]
        w = np.zeros((64, 64)) if d["w"] is None else d["w"]; pm = d.get("pm"); pm = np.zeros((64, 64)) if pm is None else pm
        g3 = lambda a: cv2.cvtColor((cv2.resize(a.astype(np.float32), (S, S)) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        t = np.hstack([im, g3(w), g3(pm)]); t = cv2.resize(t, (600, 200)); cv2.putText(t, "%d %s" % (g, "behind" if d["front"] else "front"), (4, 16), 0, .5, (0, 255, 255), 1); row.append(t)
    while len(row) < 2: row.append(np.zeros((200, 600, 3), np.uint8))
    R.append(np.hstack(row))
cv2.imwrite(out, np.vstack(R))
