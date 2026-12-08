"""disp_probe.py PACK CLIP STRENGTH FRAMES name=value ...: how far the 3D effect moves the people and the background on each of FRAMES
(comma list): the displacement (px, phase correlation of the effect's picture against the input picture of the same frame) of the
region around the people and of the background corner; with P[name]=value overrides. Prints px; and the people's share of it."""
import sys, cv2, numpy as np
PACK, CLIP, STR, FRS = sys.argv[1:5]; FRS = [int(x) for x in FRS.split(",")]
sys.path.insert(0, PACK)
import logging; logging.disable(logging.CRITICAL)
import depth3d as D
MOTION = "sway"
for a in sys.argv[5:]:
    k, v = a.split("=", 1)
    if k == "motion": MOTION = v
    else: D.P[k] = type(D.P[k])(float(v))
cap = cv2.VideoCapture(CLIP); W, H = int(cap.get(3)), int(cap.get(4))
kw = {"motion": MOTION} if MOTION != "sway" else {}
e = D.Effect3D("depth", W, H, 30, STR, "none", ai=False, **kw)
rec = []
_orig = e._maps
e._maps = lambda a, idx, bgd=None: rec.append(_orig(a, idx, bgd)) or rec[-1]
PEOPLE = (555, 280); BG = (650, 40)
def disp(m, pt):
    mx, my = m; x, y = pt; return x - float(mx[y, x]), y - float(my[y, x])
i = 0; res = []
while i <= max(FRS):
    ok, f = cap.read()
    o = e.apply(f, i)
    if i in FRS and rec: res.append((i, disp(rec[-1], PEOPLE), disp(rec[-1], BG)))
    i += 1
for fr, p, b in res:
    print("frame %3d: people move (%+5.1f, %+5.1f) px | background moves (%+5.1f, %+5.1f) px" % (fr, p[0], p[1], b[0], b[1]))
