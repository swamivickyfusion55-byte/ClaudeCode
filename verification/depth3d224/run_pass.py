"""run_pass.py PACK SRC DST MODE [strength] [blur] [ai]: the PACK's depth3d.apply_file on SRC (a test clip), prints its summary."""
import sys, json
sys.path.insert(0, sys.argv[1])
import logging; logging.basicConfig(level=logging.WARNING)
import depth3d as D
MOTION = None
a = [x for x in sys.argv[2:] if "=" not in x]
for x in sys.argv[2:]:
    if "=" in x:
        k, v = x.split("=", 1)
        if k == "motion": MOTION = v                                     # (226: motion=orbit)
        else: D.P[k] = type(D.P[k])(float(v))          # P overrides, e.g. depth_focus=1.0
kw = {"ai": a[5]} if len(a) > 5 else {}
if MOTION: kw["motion"] = MOTION                 # (older packs have no ai)
r = D.apply_file(a[0], a[1], a[2], strength=a[3] if len(a) > 3 else "normal", blur=a[4] if len(a) > 4 else "light", **kw)
print(json.dumps(r))
