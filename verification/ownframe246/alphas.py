"""alphas.py PACK: print how wide each filter actually opens, instead of guessing."""
import sys, os, types, math, numpy as np
sys.path.insert(0, sys.argv[1]); os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E
BASE = np.array([[40., 50.], [88., 50.], [64., 75.], [45., 100.], [85., 100.]], np.float32)

def run(seq, noise=1.2, seed=7):
    rng = np.random.default_rng(seed); t = E.TrackState(0); rows = []
    for dx, th in seq:
        c = BASE.mean(axis=0)
        r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], np.float32)
        pts = (c + (BASE - c) @ r.T + np.array([dx, 0.], np.float32)
               + rng.normal(0, noise, BASE.shape).astype(np.float32)).astype(np.float32)
        if t.kps is not None:
            de = pts - t.kps
            p0 = t.kps - t.kps.mean(axis=0); n0 = float((p0**2).sum())
            dc = de.mean(axis=0); rest = de - dc
            th_ = float((p0[:,0]*rest[:,1] - p0[:,1]*rest[:,0]).sum()/n0)
            sc = float((p0*rest).sum()/n0)
            rot = np.stack([-p0[:,1]*th_, p0[:,0]*th_], axis=1); siz = p0*sc
            res = rest - rot - siz
            def al(sp, mc, bt):
                cc = mc + bt*sp; rr = 2*math.pi*cc; return rr/(rr+1.0)
            rows.append((al(np.mean(np.abs(de)), .1, .1),          # 11.2.245: one opening
                         al(np.mean(np.abs(dc)), .1, .1),
                         al(np.mean(np.abs(rot)), .1, .1),
                         al(np.mean(np.abs(siz)), .1, .1),
                         al(np.mean(np.abs(res)), .1, .0),
                         float(np.mean(np.abs(dc))), float(np.mean(np.abs(rot))),
                         float(np.mean(np.abs(siz))), float(np.mean(np.abs(res)))))
        f = types.SimpleNamespace(bbox=np.array([20.+dx,20.,110.+dx,130.], np.float32), kps=pts,
                                  landmark_2d_106=None, det_score=0.9, embedding=None)
        t.update(f, 1.0)
    a = np.array(rows[4:])
    return a.mean(axis=0)

for name, seq in (("still", [(0., 0.)]*24),
                  ("turn 3 deg a frame", [(0., math.radians(3.)*i) for i in range(24)]),
                  ("travel 6 px a frame", [(6.*i, 0.) for i in range(24)])):
    E.configure(kps_decompose=1)
    m = run(seq)
    print("%-20s opening: one filter %.3f | shift %.3f turn %.3f size %.3f jiggle %.3f"
          % (name, m[0], m[1], m[2], m[3], m[4]))
    print("%-20s   the step each part asks for (px): shift %.2f turn %.2f size %.2f jiggle %.2f"
          % ("", m[5], m[6], m[7], m[8]))
