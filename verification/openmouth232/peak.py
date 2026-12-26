"""peak.py WORKDIR_A WORKDIR_B LABEL: the per-frame difference between two runs' painted faces, worst frames first.

For a defect that is rare but visible - a single frame flashing - a whole-clip average can never show it. This lists the
frames that actually differ, which is the right question to ask of a fix that only acts on a handful of frames."""
import sys, glob, json, numpy as np, cv2
A, B, L = sys.argv[1], sys.argv[2], sys.argv[3]
def grey(d, n):
    p = sorted(glob.glob(d + "/out/*/final.mp4"))
    c = cv2.VideoCapture(p[0]); g = []
    while len(g) < n:
        ok, f = c.read()
        if not ok:
            break
        g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
    c.release(); return g
t = {p["g"]: p for p in json.load(open(A + "/trace.json"))["paint"]}
z = np.load(A + "/trace.npz")
M = {k: z["%d_%d" % (k, t[k]["slot"])].astype(np.float32) / 255 for k in t}
n = max(M) + 1
ga, gb = grey(A, n), grey(B, n)
rows = []
for i in range(min(len(ga), len(gb))):
    m = M.get(i)
    if m is None or m.max() < 0.05:
        continue
    w = cv2.resize(m, (ga[i].shape[1], ga[i].shape[0]), interpolation=cv2.INTER_LINEAR)
    s = float(w.sum())
    if s < 200:
        continue
    rows.append((float((np.abs(ga[i] - gb[i]) * w).sum()) / s, i))
rows.sort(reverse=True)
same = sum(1 for v, _ in rows if v < 0.01)
print("%s: %d frames compared | identical (under 0.01) on %d | the frames that differ:" % (L, len(rows), same))
for v, i in rows[:8]:
    if v >= 0.01:
        print("   frame %3d  difference %.2f luma levels inside the painted face" % (i, v))
