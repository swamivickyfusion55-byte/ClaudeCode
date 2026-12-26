"""unit242.py PACK: a skipped restore keeps the strength the face had, instead of resetting it to zero."""
import sys, os, types, numpy as np
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
# the Space's web layer is not needed to test one function of the pipeline (same stub the bench uses)
_g = types.ModuleType("gradio"); _g.Request = type("Request", (), {}); _g.update = lambda **k: k; _g.Error = Exception
sys.modules["gradio"] = _g
import core_pipeline as cp

ok = [0, 0]
def check(name, cond, info=""):
    ok[1] += 1; ok[0] += bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + (" | " + info if info else ""))

if cp._gpen_session() is None:
    print("  the restorer is not available here; nothing to check"); sys.exit(0)

rng = np.random.default_rng(4)
sharp = np.clip(128 + rng.normal(0, 40, (128, 128, 3)), 0, 255).astype(np.uint8)   # lots of fine detail
import cv2
soft = cv2.GaussianBlur(sharp, (0, 0), 4.0)                                        # the footage, softer than the swap

# a soft target against a detailed swap is exactly the "nothing to restore" case
out, det, bl = cp._gpen_restore(sharp, target=soft, prev_detail=None, prev_blend=0.42)
skipped = det is None
check("a soft shot against a detailed swap takes the skip path", skipped, "detail layer returned: %s" % (det is not None))
if skipped:
    check("the skipped frame gives back the strength the face HAD, not 0.0 (11.2.240's bug)",
          bl == 0.42, "it gave back %r" % (bl,))
    check("...and the crop comes back at the restorer's size, not half it",
          out is not None and out.shape[0] == 256, "shape %s" % (None if out is None else out.shape,))

# and a frame that is NOT skipped still eases from the strength before it
o2, d2, b2 = cp._gpen_restore(sharp, target=sharp, prev_detail=None, prev_blend=0.0)
o3, d3, b3 = cp._gpen_restore(sharp, target=sharp, prev_detail=None, prev_blend=0.42)
check("a frame that is restored eases from the strength before it", b3 > b2, "from 0.00 -> %.3f, from 0.42 -> %.3f" % (b2, b3))
check("the easing setting is there", "blend_ema" in (getattr(__import__("config"), "ENHANCE_GPEN", {}) or {}))

print("\n%d of %d checks pass" % (ok[0], ok[1]))
sys.exit(0 if ok[0] == ok[1] else 1)
