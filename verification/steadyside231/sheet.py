"""sheet.py CLIP OUT.jpg f1,f2,... WORKDIR...: crops of the two faces, one row per run (the first row: the footage)."""
import sys, glob, cv2, numpy as np
clip, out, fr = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]; K = np.load(clip[:-4] + "_gt.npz")["kps"]; rows = []
for n, p in [("footage", clip)] + [(d.rstrip("/").split("/")[-1], glob.glob(d + "/out/*/final.mp4")[0]) for d in sys.argv[4:]]:
    cap = cv2.VideoCapture(p); t = []; i = -1
    while True:
        ok, f = cap.read(); i += 1
        if not ok: break
        if i in fr:
            c = K[i][0].mean(0) if "swing" in clip else K[i].reshape(-1, 2).mean(0); x, y = int(max(0, c[0] - 150)), int(max(0, c[1] - 130)); q = cv2.resize(f[y:y + 270, x:x + 300], (300, 270)); cv2.putText(q, "%s %d" % (n, i), (4, 14), 0, .45, (0, 255, 255), 1); t.append(q)
    rows.append(np.hstack(t))
cv2.imwrite(out, np.vstack(rows))
