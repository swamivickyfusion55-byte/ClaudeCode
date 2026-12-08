"""line_probe.py PACK CLIP MOTION STRENGTH FRAMES [ai] [name=value ...]: how a camera-like pan the 3D effect makes the background: thin white
vertical lines are drawn into every input frame of the still-camera room (make_room.py ... still), at x = 90, 200 (far left of the
people), 340 (just left of them), 1060 (just right of them), 1130, 1230 (far right), rows 130-650. After the effect (depth motion;
MOTION = sway / orbit) each line is found again row by row. A camera moving sideways shifts every line the same and keeps it vertical.
Per line: shift (mean px; the zoom's own scaling about the centre is removed by comparing with the same effect on a still frame
is NOT done: shifts include it), tilt (px between its top and its bottom rows), waviness (largest distance from the straight line
fitted to it, px)."""
import sys, cv2, numpy as np
PACK, CLIP, MOTION, STR, FRS = sys.argv[1:6]; FRS = [int(x) for x in FRS.split(",")]
AI = "ai" in sys.argv[6:]
sys.path.insert(0, PACK)
import logging; logging.disable(logging.CRITICAL)
import depth3d as D
for a in sys.argv[6:]:
    if "=" in a:
        k, v = a.split("=", 1); D.P[k] = type(D.P[k])(float(v))
cap = cv2.VideoCapture(CLIP); W, H = int(cap.get(3)), int(cap.get(4))
kw = {"motion": MOTION} if MOTION != "sway" else {}
e = D.Effect3D("depth", W, H, 30, STR, "none", ai=AI, **kw)
XS = [100, 340, 1060, 1230]; ROWS = list(range(130, 651, 10))
def find(img, x0):
    v = img[:, :, :].min(axis=2).astype(np.float32)          # a white line is bright in all channels
    xs = []
    for r in ROWS:
        lo, hi = max(0, int(x0) - 95), min(W, int(x0) + 95)
        seg = cv2.GaussianBlur(v[r:r + 1, lo:hi], (0, 0), 1.2)[0]; xs.append(lo + int(np.argmax(seg)) + 0.0)
    return np.array(xs)
i = 0
while i <= max(FRS):
    ok, f = cap.read()
    for x in XS: cv2.line(f, (x, 100), (x, 680), (255, 255, 255), 3)
    o = e.apply(f, i)
    if i in FRS:
        out = []
        for x in XS:
            xo = find(o, x)
            A = np.polyfit(ROWS, xo, 1); res = xo - np.polyval(A, ROWS)
            zoomed = (x - (W - 1) / 2.0) * (1.0 - 1.0 / (1.0 + (float(D.P["zoom"]) - 1.0) * e.k))      # the zoom's own shift of this line
            out.append("x%4d: %+5.1f/%+5.1f/%4.1f" % (x, float(xo.mean() - x - zoomed), float(np.polyval(A, ROWS[-1]) - np.polyval(A, ROWS[0])), float(np.abs(res).max())))
        print("frame %3d  (move beyond the zoom / tilt / waviness, px)  " % i + " | ".join(out))
    i += 1
