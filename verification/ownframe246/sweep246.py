"""sweep246.py PACK: choose the per-part settings by measurement, against the real base (0.06 / 0.015)."""
import sys, os, types, math, numpy as np, itertools
sys.path.insert(0, sys.argv[1]); os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E
BASE = np.array([[40., 50.], [88., 50.], [64., 75.], [45., 100.], [85., 100.]], np.float32)

def seq_pts(seq, noise=1.2, seed=7):
    rng = np.random.default_rng(seed); out = []
    for dx, th in seq:
        c = BASE.mean(axis=0)
        r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], np.float32)
        out.append((c + (BASE - c) @ r.T + np.array([dx, 0.], np.float32)
                    + rng.normal(0, noise, BASE.shape).astype(np.float32)).astype(np.float32))
    return out

# the five points are the two eyes, the nose and the two MOUTH CORNERS, so a smile or an
# opening mouth is mostly "what no shift, turn or scaling explains" - it must still be followed.
EXPR = 24
CASES = {"still": [(0., 0.)]*24,
         "turn": [(0., math.radians(3.)*i) for i in range(24)],
         "travel": [(6.*i, 0.) for i in range(24)],
         "both": [(5.*i, math.radians(3.)*i) for i in range(24)]}
PTS = {k: seq_pts(v) for k, v in CASES.items()}

def expr_pts(noise=1.2, seed=7):
    """the mouth corners move apart and down, the rest of the face still"""
    rng = np.random.default_rng(seed); out = []
    for i in range(EXPR):
        w = 6.0 * math.sin(math.pi * i / 8.0)        # the mouth widens and comes back
        p = BASE.copy(); p[3] += (-w, 0.45 * w); p[4] += (w, 0.45 * w)
        out.append((p + rng.normal(0, noise, BASE.shape)).astype(np.float32))
    return out
CASES["expression"] = None
PTS["expression"] = expr_pts()

def run(name, **kw):
    E.configure(**kw)
    t = E.TrackState(0); step, chase, mouth = [], [], []
    for p in PTS[name]:
        before = None if t.kps is None else t.kps.copy()
        if before is not None: chase.append(float(np.mean(np.abs(p - t.kps))))
        f = types.SimpleNamespace(bbox=np.array([20., 20., 110., 130.], np.float32), kps=p,
                                  landmark_2d_106=None, det_score=0.9, embedding=None)
        t.update(f, 1.0)
        if before is not None:
            step.append(float(np.mean(np.linalg.norm(t.kps - before, axis=1))))
            mouth.append(float(np.mean(np.linalg.norm(t.kps[3:5] - before[3:5], axis=1))))
    return np.array(step[4:]), np.array(chase[4:]), np.array(mouth[4:])

base = {}
for n in CASES:
    s, c, m = run(n, kps_decompose=0)
    base[n] = (s.std(), s.mean(), c.mean(), m.mean())
print("11.2.245  turn jitter %.3f | still step %.3f | travel step %.3f | turn lag %.3f | both step %.3f"
      " | smile, mouth corners %.3f"
      % (base["turn"][0], base["still"][1], base["travel"][1], base["turn"][2], base["both"][1],
         base["expression"][3]))
print()
best = None
for cr, bs in itertools.product((0.06, 0.04, 0.03, 0.02, 0.015, 0.01),
                                (0.015, 0.03, 0.06, 0.10, 0.20, 0.35, 0.60)):
    br, cs = 0.015, 0.06
    kw = dict(kps_decompose=1, kps_beta_rot=br, kps_cutoff_size=cs, kps_cutoff_res=cr, kps_beta_res=bs)
    r = {n: run(n, **kw) for n in CASES}
    tj = r["turn"][0].std(); st = r["still"][0].mean()
    tv = r["travel"][0].mean(); tl = r["turn"][1].mean(); bo = r["both"][0].mean()
    ex = r["expression"][2].mean()
    good = (tj < base["turn"][0] and st <= base["still"][1] * 1.02
            and tv > base["travel"][1] * 0.93 and bo > base["both"][1] * 0.90
            and ex > base["expression"][3] * 0.93)
    line = ("jiggle floor %.3f beta %.3f | turn jitter %.3f  still %.3f  travel %.3f"
            "  turn lag %.3f  both %.3f  smile %.3f %s"
            % (cr, bs, tj, st, tv, tl, bo, ex, "  OK" if good else ""))
    print(line)
    if good:
        score = (tj + st, tl)
        if best is None or score < best[0]: best = (score, (br, cs, cr), line)
print()
print("chosen:", best[1] if best else "none passes", "\n ", best[2] if best else "")
