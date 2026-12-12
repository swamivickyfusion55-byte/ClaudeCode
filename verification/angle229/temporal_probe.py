"""temporal_probe.py CLIP OUT_A OUT_B ...: how much the picture changes from one frame to the next round the head, per band of the head's true turn:
mean absolute frame difference of each output minus that of the input clip itself (so the head's own movement is taken out), and the largest single-frame
jump of that. A warp that makes the face shake shows as a larger value than the 11.2.228 output's."""
import sys, numpy as np, cv2
CLIP = sys.argv[1]; outs = sys.argv[2:]
g = np.load(CLIP[:-4] + "_gt.npz"); TY = np.abs(np.asarray(g["yaw"], float)); GK = np.asarray(g["kps"], float)
def frames(p):
    c = cv2.VideoCapture(p); r = []
    while True:
        ok, f = c.read()
        if not ok: break
        r.append(f.astype(np.float32))
    return r
fi = frames(CLIP); fo = [frames(p) for p in outs]
bands = [(40, 55), (55, 65), (65, 72), (72, 78), (78, 86)]
print("band deg | frames | " + " | ".join("out%d: mean, max" % i for i in range(len(outs))))
for lo, hi in bands:
    row = []
    idx = [i for i in range(1, len(fi)) if lo <= TY[i] < hi]
    for k, fr in enumerate(fo):
        vals = []
        for i in idx:
            gk = GK[i]; c = gk.mean(0); hh = int(1.4 * 2.6 * np.linalg.norm(gk[0] - gk[1]) + 20)
            x0, x1 = max(0, int(c[0]) - hh), int(c[0]) + hh; y0, y1 = max(0, int(c[1]) - hh), int(c[1]) + hh
            do = np.abs(fr[i][y0:y1, x0:x1] - fr[i - 1][y0:y1, x0:x1]).mean()
            di = np.abs(fi[i][y0:y1, x0:x1] - fi[i - 1][y0:y1, x0:x1]).mean()
            vals.append(do - di)
        row.append("%+.2f, %+.2f" % (np.mean(vals), np.max(vals)) if vals else "-")
    print("%3d-%3d  | %3d | %s" % (lo, hi, len(idx), " | ".join(row)))
