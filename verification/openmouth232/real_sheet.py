"""real_sheet.py CLIP OUT.jpg f1,f2.. RUN...: the finished pictures, footage in the first row. And WOBBLE: how much the picture changes from frame to frame beyond the footage, on the thing in front."""
import sys, glob, numpy as np, cv2
C, OUT, FR = sys.argv[1:4]; FR = [int(x) for x in FR.split(",")]; g = np.load(C[:-4].replace("free_", "") + "_gt.npz"); K = g["kps"][:, 0]; o = g["o"]; rows = []; V = []
for p in [C] + [glob.glob("/tmp/claude-0/bench_work/%s/out/*/final.mp4" % r)[0] for r in sys.argv[4:]]:
    c = cv2.VideoCapture(p); v = []
    while True:
        ok, f = c.read()
        if not ok: break
        v.append(f)
    V.append(v); rows.append(np.hstack([cv2.resize(v[i][int(K[i][2][1]) - 130:int(K[i][2][1]) + 150, int(K[i][2][0]) - 120:int(K[i][2][0]) + 160], (400, 400), interpolation=cv2.INTER_CUBIC) for i in FR]))
cv2.imwrite(OUT, np.vstack(rows))
if "free_" not in C:
    for r, v in zip(sys.argv[4:], V[1:]):
        e = [np.abs(cv2.GaussianBlur(v[i].astype(np.float32) - V[0][i], (0, 0), 1.5)).mean(2) for i in range(len(K))]; d = [cv2.GaussianBlur(v[i].astype(np.float32) - V[0][i], (0, 0), 1.5) for i in range(len(K))]; A = []; B = []
        for i in range(20, 56):
            z = cv2.erode(cv2.resize(o[i], (1280, 720)), np.ones((9, 9), np.uint8)) > 200; z[:, int(K[i][2][0]) + 170:] = False; A.append(e[i][z].mean()); B.append(np.abs(d[i] - d[i - 1]).mean(2)[z].mean())
        print("%s: on the thing in front: changed by %.2f grey steps (worst frame %.2f); the change itself moves by %.2f a frame (worst %.2f)" % (r, np.mean(A), max(A), np.mean(B), max(B)))
