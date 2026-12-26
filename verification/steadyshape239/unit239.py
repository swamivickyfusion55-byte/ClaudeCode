"""unit239.py PACK: the 11.2.239 rules on made-up inputs, no video and no model."""
import sys, os, types, numpy as np
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E

ok = [0, 0]
def check(name, cond, info=""):
    ok[1] += 1
    ok[0] += bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + (" | " + info if info else ""))

# ---- 1. the placement hold, at the paste (the tracker runs a whole pass earlier, before anything is painted) ----
class _F:
    def __init__(self, kps): self.kps = np.asarray(kps, np.float32)

def run(occ_frac, moves, steady=None):
    """five points jumping by the same noise every frame; returns how far the PASTE's points move per frame"""
    if steady is not None:
        E.configure(occ_steady=steady)
    comp = E.AlignedCompositor.__new__(E.AlignedCompositor)
    t = E.TrackState(0)
    base = np.array([[40., 50.], [88., 50.], [64., 75.], [45., 100.], [85., 100.]], np.float32)
    out, prev, rng = [], None, np.random.RandomState(7)
    for mv in moves:
        f = _F(base + np.array([mv, 0.0], np.float32) + rng.normal(0, 1.2, base.shape).astype(np.float32))
        t.occ_frac = occ_frac
        comp._steady_kps(f, t)
        if prev is not None:
            out.append(float(np.mean(np.linalg.norm(f.kps - prev, axis=1))))
        prev = f.kps.copy()
    return out

E.configure(occ_steady=0.55)
still_free = np.mean(run(0.0, [0.0] * 20))
still_cov = np.mean(run(0.05, [0.0] * 20))
check("a still face with something over it: the paste moves less from frame to frame than with nothing over it",
      still_cov < 0.7 * still_free, "covered %.3f px vs free %.3f px" % (still_cov, still_free))
check("nothing over the face: the placement is exactly 11.2.238 (the hold is off)",
      abs(still_free - np.mean(run(0.0, [0.0] * 20, steady=0.0))) < 1e-9,
      "%.6f vs %.6f" % (still_free, np.mean(run(0.0, [0.0] * 20, steady=0.0))))
E.configure(occ_steady=0.55)
mv = [0.0] + [14.0 * i for i in range(1, 20)]     # a face really travelling, 14 px a frame (the eyes travel with it)
fast_cov = np.mean(run(0.05, mv)[4:])
fast_off = np.mean(run(0.05, mv, steady=0.0)[4:])
E.configure(occ_steady=0.55)
check("a covered face that is really moving is not held back (the eyes' own travel switches the hold off)",
      fast_cov > 0.95 * fast_off, "held %.2f px a frame vs %.2f px with the hold off" % (fast_cov, fast_off))
check("a little covered (under the floor): nothing is held",
      abs(np.mean(run(0.004, [0.0] * 20)) - still_free) < 1e-9)
check("the hold works on the five points the swap network is given, not only on the paste",
      "_steady_kps(face, track)" in open(sys.argv[1] + "/swap_engine.py").read().split("fake, M = self._raw_swap")[0][-400:])

# ---- 2. the side view's face map: trust, hold, easing -----------------------
size = 128
pts = np.array([[40., 55.], [86., 55.], [63., 80.], [47., 100.], [80., 100.]], np.float32)
pts = np.vstack([pts, np.array([[35., 40.], [90., 40.], [63., 112.]], np.float32)])
good = np.zeros((size, size), np.float32); good[30:110, 30:95] = 0.95    # the model finds the face
poor = np.zeros((size, size), np.float32); poor[0:12, 0:12] = 0.95       # it has lost it
img = np.full((size, size, 3), 128, np.uint8)

def pmask(seg, track, **kw):
    """profile_mask with the occlusion model replaced by a fixed answer"""
    old_raw, old_mouth = E.occ_net_raw, E._mouth_is_face
    E.occ_net_raw = lambda a: seg
    E._mouth_is_face = lambda m, p, s, **kw: m      # v11.2.241 added track=/vote= to the real one
    try:
        return E.profile_mask(img, pts, size, side=None, track=track, **kw)
    finally:
        E.occ_net_raw, E._mouth_is_face = old_raw, old_mouth

t = E.TrackState(0); t.occ_frac = 0.0
a = pmask(good, t)
n_good = int(getattr(t, "side_free", np.zeros(1)).size)
check("a trusted face map on a plain side view is remembered", n_good == size * size and t.side_free_age == 0)
b = pmask(poor, t)
check("the model loses the face: the map it had a moment ago is used, not the empty one",
      float(np.abs(b - a).max()) < 0.2 and t.side_free_age == 1,
      "largest difference from the trusted frame %.3f, age %d" % (float(np.abs(b - a).max()), t.side_free_age))
for _ in range(int(E._P["side_free_age_max"]) + 2):
    c = pmask(poor, t)
check("it is not kept for ever: after side_free_age_max frames the empty map is used again",
      float(np.abs(c - a).max()) > 0.2, "difference %.3f" % float(np.abs(c - a).max()))

E.configure(side_free_hold=0)
t2 = E.TrackState(0); t2.occ_frac = 0.0
pmask(good, t2); d = pmask(poor, t2)
check("side_free_hold=0 restores 11.2.238 exactly (no hold)", float(np.abs(d - c).max()) < 1e-6)
E.configure(side_free_hold=1)

# the shape is eased while the face is covered
wide = np.zeros((size, size), np.float32); wide[30:110, 30:95] = 0.95
narrow = np.zeros((size, size), np.float32); narrow[30:70, 30:95] = 0.95
t3 = E.TrackState(0); t3.occ_frac = 0.40
e1 = pmask(wide, t3); e2 = pmask(narrow, t3)
t4 = E.TrackState(0); t4.occ_frac = 0.0
f1 = pmask(wide, t4); f2 = pmask(narrow, t4)
check("a covered side view: the shape changes less from one frame to the next than it would uneased",
      float(np.abs(e2 - e1).mean()) < 0.75 * float(np.abs(f2 - f1).mean()),
      "eased %.4f vs %.4f" % (float(np.abs(e2 - e1).mean()), float(np.abs(f2 - f1).mean())))
check("nothing over the face: the shape is exactly this frame's, as in 11.2.238",
      float(np.abs(f2 - pmask(narrow, E.TrackState(0))).max()) < 1e-6)
E.configure(side_shape_ema=0.0)
t5 = E.TrackState(0); t5.occ_frac = 0.40
g1 = pmask(wide, t5); g2 = pmask(narrow, t5)
check("side_shape_ema=0 restores 11.2.238 exactly", float(np.abs(g2 - f2).max()) < 1e-6)
E.configure(side_shape_ema=0.6)
_src = open(sys.argv[1] + "/swap_engine.py").read()
check("what covers the face is still cut by the occlusion model on the very frame it arrives (that cut is applied after the easing)",
      ("mask = mask * _K" in _src) or ("_least(mask, _K)" in _src))

# ---- 3. the covered share is recorded --------------------------------------
check("the settings are all there", all(k in E._P for k in
      ("occ_steady", "occ_steady_lo", "occ_steady_hi", "side_free_hold", "side_free_trust",
       "side_free_age_max", "side_shape_ema", "side_shape_fast_cut")))
check("a new face starts with nothing over it", float(E.TrackState(0).occ_frac) == 0.0)
check("the engine names a version of 11.2.239 or later", E.ENGINE_VERSION.startswith("aequus-1.2.2") and int(E.ENGINE_VERSION.split("-")[1].split(".")[-1]) >= 239, E.ENGINE_VERSION)

print("\n%d of %d checks pass" % (ok[0], ok[1]))
sys.exit(0 if ok[0] == ok[1] else 1)
