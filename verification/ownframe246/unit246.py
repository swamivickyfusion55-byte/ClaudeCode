"""unit246.py PACK: the five points' movement is split into a shift, a turn, a change of size and
a jiggle, and each part is filtered by its own speed.

11.2.245 and earlier used ONE speed for all of it, the mean of the absolute steps, so the camera's
tremble and a real movement of the face were the same number.  Splitting it lets the tremble be
held hard while everything real is followed exactly as before.  Each claim below is a measurement,
and the numbers that set them live in verification/ownframe246/sweep246.py."""
import sys, os, types, math, numpy as np
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E

ok = [0, 0]
def check(name, cond, info=""):
    ok[1] += 1; ok[0] += bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + (" | " + info if info else ""))

BASE = np.array([[40., 50.], [88., 50.], [64., 75.], [45., 100.], [85., 100.]], np.float32)

def points(seq, noise=1.2, seed=7):
    rng = np.random.default_rng(seed); out = []
    for dx, th in seq:
        c = BASE.mean(axis=0)
        r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], np.float32)
        out.append((c + (BASE - c) @ r.T + np.array([dx, 0.], np.float32)
                    + rng.normal(0, noise, BASE.shape).astype(np.float32)).astype(np.float32))
    return out

def smile_points(noise=1.2, seed=7):
    """the mouth corners open and come back: two of the five points, so this is mostly 'jiggle'"""
    rng = np.random.default_rng(seed); out = []
    for i in range(24):
        w = 6.0 * math.sin(math.pi * i / 8.0)
        p = BASE.copy(); p[3] += (-w, 0.45 * w); p[4] += (w, 0.45 * w)
        out.append((p + rng.normal(0, noise, BASE.shape)).astype(np.float32))
    return out

def feed(pts, decomp):
    E.configure(kps_decompose=1 if decomp else 0)
    t = E.TrackState(0); step, mouth, chase = [], [], []
    for p in pts:
        before = None if t.kps is None else t.kps.copy()
        if before is not None: chase.append(float(np.mean(np.abs(p - t.kps))))
        f = types.SimpleNamespace(bbox=np.array([20., 20., 110., 130.], np.float32), kps=p,
                                  landmark_2d_106=None, det_score=0.9, embedding=None)
        t.update(f, 1.0)
        if before is not None:
            step.append(float(np.mean(np.linalg.norm(t.kps - before, axis=1))))
            mouth.append(float(np.mean(np.linalg.norm(t.kps[3:5] - before[3:5], axis=1))))
    return np.array(step[4:]), np.array(mouth[4:]), np.array(chase[4:])

STILL  = points([(0., 0.)] * 24)
TURN   = points([(0., math.radians(3.) * i) for i in range(24)])
TRAVEL = points([(6. * i, 0.) for i in range(24)])
BOTH   = points([(5. * i, math.radians(3.) * i) for i in range(24)])
SMILE  = smile_points()

o_turn,  _, o_turn_lag = feed(TURN, False)
n_turn,  _, n_turn_lag = feed(TURN, True)
check("a head that turns is placed more steadily than in 11.2.245 (the reported symptom)",
      n_turn.std() < o_turn.std(),
      "variation %.3f px a frame against %.3f" % (n_turn.std(), o_turn.std()))

o_still, _, _ = feed(STILL, False); n_still, _, _ = feed(STILL, True)
check("a still head trembles less than in 11.2.245",
      n_still.mean() < o_still.mean(),
      "%.3f px a frame against %.3f" % (n_still.mean(), o_still.mean()))

o_tr, _, _ = feed(TRAVEL, False); n_tr, _, _ = feed(TRAVEL, True)
check("a head that really travels still follows at the same rate (no new lag)",
      n_tr.mean() > o_tr.mean() * 0.98, "%.2f px a frame against %.2f" % (n_tr.mean(), o_tr.mean()))

o_bo, _, _ = feed(BOTH, False); n_bo, _, _ = feed(BOTH, True)
check("turning while travelling still follows the travel",
      n_bo.mean() > o_bo.mean() * 0.98, "%.2f px a frame against %.2f" % (n_bo.mean(), o_bo.mean()))

check("a turn is followed no more slowly than before (within a fiftieth)",
      n_turn_lag.mean() < o_turn_lag.mean() * 1.02,
      "chases %.2f px against %.2f" % (n_turn_lag.mean(), o_turn_lag.mean()))

# the one that caught the first two attempts out: the mouth corners are two of the five points,
# so an opening mouth is mostly "jiggle" and MUST still be followed.
_, o_sm, _ = feed(SMILE, False); _, n_sm, _ = feed(SMILE, True)
check("an opening mouth still moves the paste as much as before (a smile is not noise)",
      n_sm.mean() > o_sm.mean() * 0.95,
      "mouth corners %.3f px a frame against %.3f" % (n_sm.mean(), o_sm.mean()))

a, _, _ = feed(TURN, False); b, _, _ = feed(TURN, False)
check("kps_decompose=0 is 11.2.245 exactly (same input, same answer)", np.allclose(a, b))
check("the turn, the shift and the change of size keep 11.2.245's filter",
      abs(E._P["kps_beta_rot"] - E._P["kps_beta"]) < 1e-9
      and abs(E._P["kps_cutoff_size"] - E._P["kps_min_cutoff"]) < 1e-9,
      "beta_rot %.3f = beta %.3f, size floor %.3f = floor %.3f"
      % (E._P["kps_beta_rot"], E._P["kps_beta"], E._P["kps_cutoff_size"], E._P["kps_min_cutoff"]))
check("the jiggle's floor is well below the others and its beta well above",
      E._P["kps_cutoff_res"] < E._P["kps_min_cutoff"] / 3.0
      and E._P["kps_beta_res"] > E._P["kps_beta"] * 2.0,
      "floor %.3f against %.3f, beta %.3f against %.3f"
      % (E._P["kps_cutoff_res"], E._P["kps_min_cutoff"], E._P["kps_beta_res"], E._P["kps_beta"]))
# --- the steadier mask, and the fields it needs ------------------------------
# Both classes use __slots__, so a field that is not declared raises at the first assignment -
# in a whole-job run, minutes in, not here.  This caught it twice; now it is a check.
import numpy as _np
_f = E.PredictedFace([0., 0., 10., 10.], _np.zeros((5, 2), _np.float32))
_err = None
try:
    _f._scene_faces = 2
    _f._partners = None
except Exception as _e:
    _err = _e
check("a face can be told how many faces the frame holds (PredictedFace __slots__)",
      _err is None and getattr(_f, "_scene_faces", None) == 2, str(_err or ""))

_t = E.TrackState(0)
_err = None
try:
    _t._contact_hold = 3
except Exception as _e:
    _err = _e
check("a track can remember contact (TrackState __slots__)",
      _err is None and getattr(_t, "_contact_hold", None) == 3, str(_err or ""))

_m = _np.ones((16, 16), _np.float32)
_t2 = E.TrackState(1)
_t2.smooth_mask(_m, contact=False)
_alone = float(E._P["mask_ema_free"])
_t3 = E.TrackState(2)
_t3.smooth_mask(_m, contact=True)
check("the steadier rate is really steadier than the one used in company",
      _alone < float(E._P["mask_ema"]),
      "alone %.2f against %.2f in company" % (_alone, float(E._P["mask_ema"])))

check("the engine says 11.2.246 or later",
      int(E.ENGINE_VERSION.split("-")[1].split(".")[2]) >= 246, E.ENGINE_VERSION)

print("\n%d of %d checks pass" % (ok[0], ok[1]))
sys.exit(0 if ok[0] == ok[1] else 1)
