"""shimmer.py SOURCE.mp4 WORKDIR LABEL TAG: how much the RENDERED OUTPUT shimmers inside the painted face, beyond what
the footage itself does.

For each pair of neighbouring frames, the mean absolute luma change inside the painted area, for the output and for the
source. The source is the motion ground truth, so output minus source is the instability the pipeline ADDED. This is
what a viewer sees; the mask's own change is not (a harder mask edge changes more pixels per pixel of motion while
looking steadier). Lower is better; 0 would mean the swap adds nothing of its own."""
import sys, glob, json, numpy as np, cv2
SRC, D, L, T = sys.argv[1], sys.argv[2], sys.argv[3], (sys.argv[4] if len(sys.argv) > 4 else "")
out = sorted(glob.glob(D + "/out/*/final.mp4"))
if not out:
    print("%-10s %-4s | no output" % (L, T)); sys.exit(0)
t = {p["g"]: p for p in json.load(open(D + "/trace.json"))["paint"]}
z = np.load(D + "/trace.npz")
M = {k: z["%d_%d" % (k, t[k]["slot"])].astype(np.float32) / 255 for k in t}   # half-size mask in the frame

def grey(path, n):
    c = cv2.VideoCapture(path); g = []
    while len(g) < n:
        ok, f = c.read()
        if not ok:
            break
        g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
    c.release(); return g

no = int(cv2.VideoCapture(out[0]).get(cv2.CAP_PROP_FRAME_COUNT))
go, gs = grey(out[0], no), grey(SRC, no)
n = min(len(go), len(gs))
O, P = [], []
for i in range(1, n):
    m = M.get(i)
    if m is None or m.max() < 0.05:
        continue
    w = cv2.resize(m, (go[i].shape[1], go[i].shape[0]), interpolation=cv2.INTER_LINEAR)
    s = float(w.sum())
    if s < 200:
        continue
    O.append(float((np.abs(go[i] - go[i - 1]) * w).sum()) / s)
    P.append(float((np.abs(gs[i] - gs[i - 1]) * w).sum()) / s)
if not O:
    print("%-10s %-4s | nothing painted" % (L, T)); sys.exit(0)
print("%-10s %-4s | output changes %.3f, footage %.3f -> ADDED %.3f  (%d frame pairs)"
      % (L, T, float(np.mean(O)), float(np.mean(P)), float(np.mean(O)) - float(np.mean(P)), len(O)))
