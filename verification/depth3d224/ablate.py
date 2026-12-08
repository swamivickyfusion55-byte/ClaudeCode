"""ablate.py PACK CLIP FRAME OUT.jpg STRENGTH [ai] name=value ...: runs the 3D effect (depth look + motion) on CLIP up to FRAME with P[name]=value
overrides and writes that frame's crop (x 640-1040, y 180-520, 1.6x) for a side-by-side of what each piece of Extra does."""
import sys, cv2, numpy as np
PACK, CLIP, FR, OUT, STR = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
rest = sys.argv[6:]; AI = "ai" in rest
sys.path.insert(0, PACK)
import logging; logging.disable(logging.CRITICAL)
import depth3d as D
MOTION = "sway"
for a in rest:
    if a.startswith("motion="): MOTION = a.split("=", 1)[1]; continue
    if "=" in a:
        k, v = a.split("=", 1); D.P[k] = type(D.P[k])(float(v)) if not isinstance(D.P[k], tuple) else D.P[k]
cap = cv2.VideoCapture(CLIP); W, H = int(cap.get(3)), int(cap.get(4))
e = D.Effect3D("look_depth", W, H, 30, STR, "light", ai=AI, **({"motion": MOTION} if MOTION != "sway" else {}))
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    o = e.apply(f, i)
    if i == FR: break
    i += 1
box = [int(x) for x in (sys.argv[-1].split(",") if sys.argv[-1].count(",") == 3 else "640,180,1040,520".split(","))]
cv2.imwrite(OUT, o)
