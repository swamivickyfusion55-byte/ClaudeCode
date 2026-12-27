"""holes.py WORKDIR GT.npz LABEL: what the changes of 11.2.248 could help or harm, per painted frame.
holes   = share of the truly visible face where the paint is under 0.5 (the own face showing through)
object  = mean paint laid on the object in front of the face (must not go up)
gone    = frames where the visible face is mostly unpainted
With a truth 'yaw' it also splits paint by the true head turn: 60-85 deg (should be painted), over 95 (should not)."""
import sys, json, numpy as np, cv2
WD, GT, LAB = sys.argv[1:4]
z = np.load(GT); A = z["a"]; K = z["kps"]; O = z["o"] if "o" in z.files else None; Y = z["yaw"] if "yaw" in z.files else None
mk = np.load(WD + "/trace.npz"); P = json.load(open(WD + "/trace.json"))["paint"]
n, H = len(A), K.shape[1]
paint = {}
for p in P:
    k = p["g"]
    key = "%d_%d" % (k, p["slot"])
    if k < n and key in mk.files:
        paint[k] = np.maximum(paint.get(k, 0), mk[key].astype(np.float32) / 255)
holes, obj, gone, side, back = [], [], 0, [], []
for k in range(n):
    for h in range(H):
        vis = cv2.erode((A[k][h] > 200).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=8) > 0
        if vis.sum() < 200: 
            continue
        m = paint.get(k); m = np.zeros(vis.shape, np.float32) if m is None else m
        hole = float((m[vis] < 0.5).mean()); cov = float(m[vis].mean())
        holes.append(hole); gone += int(cov < 0.15)
        if Y is not None:
            y = abs(float(Y[k][h]))
            if 60 <= y <= 85: side.append(cov)
            if y > 95: back.append(cov)
    if O is not None and k in paint:
        o = cv2.erode((O[k] > 200).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        if o.sum() > 100:
            obj.append(float(paint[k][o].mean()))
f = lambda v: "-" if not v else "%.3f" % float(np.mean(v))
print("%-16s holes %s (worst %.2f) | gone %d | on object %s (worst %s) | paint at 60-85 deg %s | past 95 deg %s"
      % (LAB, f(holes), max(holes or [0]), gone, f(obj), "-" if not obj else "%.2f" % max(obj), f(side), f(back)))
