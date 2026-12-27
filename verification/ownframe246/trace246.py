"""trace246.py PACK: for the SAME input, what each branch chases and how far it moves."""
import sys, os, types, math, numpy as np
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

def run(pts, decomp):
    E.configure(kps_decompose=1 if decomp else 0)
    t = E.TrackState(0); chase, step = [], []
    for p in pts:
        if t.kps is not None:
            chase.append(float(np.mean(np.abs(p - t.kps))))
            before = t.kps.copy()
        else:
            before = None
        f = types.SimpleNamespace(bbox=np.array([20., 20., 110., 130.], np.float32), kps=p,
                                  landmark_2d_106=None, det_score=0.9, embedding=None)
        t.update(f, 1.0)
        if before is not None:
            step.append(float(np.mean(np.linalg.norm(t.kps - before, axis=1))))
    return np.array(chase[4:]), np.array(step[4:])

for name, seq in (("still", [(0., 0.)]*24),
                  ("turn 3 deg a frame", [(0., math.radians(3.)*i) for i in range(24)])):
    pts = seq_pts(seq)
    for lab, d in (("11.2.245", False), ("11.2.246", True)):
        c, s = run(pts, d)
        print("%-20s %s  chases %.3f px, moves %.3f px a frame (variation %.3f)"
              % (name, lab, c.mean(), s.mean(), s.std()))
