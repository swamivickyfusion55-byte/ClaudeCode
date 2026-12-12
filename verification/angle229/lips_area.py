"""lips_area.py CLIP OUT_A OUT_B ...: how much red (lip) area is left in the mouth window per band of the head's true turn, as a share of what the FIRST output (the baseline) has.
Catches what a centroid cannot: lips pushed outside the pasted area and cut off (area falls to 0)."""
import sys, numpy as np, cv2
CLIP = sys.argv[1]; outs = sys.argv[2:]
g = np.load(CLIP[:-4] + "_gt.npz"); TY = np.abs(np.asarray(g["yaw"], float)); GK = np.asarray(g["kps"], float)
def area(f, gk):
    hh = 2.6 * np.linalg.norm(gk[0] - gk[1]) + 1.0; mc = gk[3:5].mean(0)
    x0, x1 = max(0, int(mc[0] - 0.16 * hh)), int(mc[0] + 0.16 * hh); y0, y1 = max(0, int(mc[1] - 0.08 * hh)), int(mc[1] + 0.08 * hh)
    w = f[y0:y1, x0:x1].astype(np.int16); return float(((w[:, :, 2] - w[:, :, 1]) > 35).sum())
A = [[] for _ in outs]                                           # per output: the lip area of every frame (one frame in memory at a time)
caps = [cv2.VideoCapture(p) for p in outs]; i = 0
while True:
    fs = [c.read() for c in caps]
    if not all(ok for ok, _ in fs): break
    for k, (_, f) in enumerate(fs): A[k].append(area(f, GK[i]))
    i += 1
print("band deg | frames | red lip area per output, as a share of the first (baseline) output's")
for lo, hi in ((40, 55), (55, 65), (65, 72), (72, 78), (78, 86)):
    idx = [i for i in range(len(A[0])) if lo <= TY[i] < hi]
    if not idx: continue
    base = sum(A[0][i] for i in idx) + 1e-6
    print("%3d-%3d  | %3d | %s" % (lo, hi, len(idx), "  ".join("%.2f" % (sum(a[i] for i in idx) / base) for a in A)))
