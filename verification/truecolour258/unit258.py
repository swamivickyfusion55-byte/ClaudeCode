"""unit258.py PACK OLD257: red-cyan without the green look (SDOS-258); everything else as 11.2.257. Through the glasses is a MODEL (typical lens values, the brighter
eye counting more), not a measurement with real glasses."""
import sys, os, importlib.util, subprocess, tempfile
import numpy as np, cv2
def load(pack, name):
    sp = importlib.util.spec_from_file_location(name, pack + "/depth3d.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
os.environ.pop("PHOENIX_3D_WARM", None); D, O = load(sys.argv[1], "d258"), load(sys.argv[2], "d257"); bad = 0
def ok(n, v, info=""):
    global bad; bad += (not v); print(("ok    " if v else "FAIL  ") + n + ("   [" + str(info) + "]" if str(info) else ""))
W, H = 640, 360; rng = np.random.default_rng(2); frame = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 1.2)
alpha = np.zeros((H, W), np.float32); cv2.ellipse(alpha, (320, 240), (90, 150), 0, 0, 360, 1.0, -1); alpha = cv2.GaussianBlur(alpha, (0, 0), 2)
for m in (D, O): m.Effect3D.person_alpha = lambda self, f: alpha.copy()
for mode in ("popout", "depth", "popout_depth", "look", "look_depth", "sbs", "tb"):
    for st in ("normal", "extra"):
        a, b = D.Effect3D(mode, W, H, 30, st), O.Effect3D(mode, W, H, 30, st); ok("%s / %s: identical to 11.2.257" % (mode, st), all(np.array_equal(a.apply(np.roll(frame, 3 * i, 1), i), b.apply(np.roll(frame, 3 * i, 1), i)) for i in range(15)))
a, b = D.Effect3D("anaglyph", W, H, 30, "extra"), O.Effect3D("anaglyph", W, H, 30, "extra"); d = a._stereo_depth(alpha, 1.0, None); ok("red-cyan depth: the two views are identical to 11.2.257", all(np.array_equal(x, y) for x, y in zip(a._views(frame, d), b._views(frame, d))))
lin = lambda v: (np.asarray(v, float) / 255) ** 2.2; LUM = np.array([.0722, .7152, .2126])
LENSES = {"typical": ([.02, .04, .85], [.75, .75, .04]), "dark red lens": ([.01, .02, .6], [.8, .8, .04]), "leaky": ([.05, .08, .85], [.75, .75, .12])}; LENS = LENSES["typical"]
def seen(bgr):                                         # what the two eyes make of it together
    c = lin(bgr); l = c * LENS[0]; r = c * LENS[1]; wl, wr = np.sqrt((l * LUM).sum()), np.sqrt((r * LUM).sum()); return (wl * l + wr * r) / (wl + wr)
def green(bgr, like):                                  # green against red and blue, compared with the original colour: 0 = as the original, + = greener
    s, o = seen(bgr), lin(like); return float(np.log2(s[1] / np.sqrt(s[0] * s[2])) - np.log2(o[1] / np.sqrt(o[0] * o[2])))
P = {"skin": (140, 170, 220), "dark skin": (60, 90, 140), "grey": (128, 128, 128), "white": (235, 235, 235), "beige wall": (150, 185, 200)}
def pk(e, c): f = np.full((16, 16, 3), c, np.uint8); return e._pack(f, f)[8, 8]
e, o = D.Effect3D("anaglyph", 16, 16, 30), O.Effect3D("anaglyph", 16, 16, 30); ok("default is 2 of 3", e.warm == 2)
for n, c in P.items():
    g = []
    for w in range(4): e.warm = w; g.append(green(pk(e, c), c))
    was = green(pk(o, c), c); print("      %-10s greener than the original by: 11.2.257 %.2f | now 0..3: %s" % (n, was, " ".join("%.2f" % v for v in g)))
    ok("%s: less green at each step" % n, g[0] <= was + .02 and g[0] > g[1] > g[2] > g[3]); ok("%s: the default does not overshoot to pink (limit 0.25)" % n, g[2] > -.25)
for k in LENSES:
    LENS = LENSES[k]; e.warm = 2; A, B = ([abs(green(pk(x, c), c)) for c in P.values()] for x in (o, e)); ok("%s: the default is closer to the original than 11.2.257, on average" % k, np.mean(B) < np.mean(A), "%.2f -> %.2f" % (np.mean(A), np.mean(B)))
LENS = LENSES["typical"]
e.warm = 0; f = np.float32([pk(e, c) for c in P.values()]); q = np.float32(list(P.values())); ok("without the balance (0) the colours are the original's, only a little brighter", float(np.abs(f / f.sum(1, keepdims=True) - q / q.sum(1, keepdims=True)).max()) < .012)
e.warm = 2; red, cy, bl = (np.full((16, 16, 3), c, np.uint8) for c in ((0, 0, 200), (200, 200, 0), (0, 0, 0))); x, y = e._pack(red, bl)[8, 8], e._pack(bl, cy)[8, 8]; ok("each eye still gets only its own picture", x[0] == x[1] == 0 and y[2] == 0 and x[2] > 80 and y[1] > 100, (x.tolist(), y.tolist()))
os.environ["PHOENIX_3D_WARM"] = "3"; ok("PHOENIX_3D_WARM sets it", D.Effect3D("anaglyph", 16, 16, 30).warm == 3); os.environ["PHOENIX_3D_WARM"] = "x"; ok("...nonsense there is ignored", D.Effect3D("anaglyph", 16, 16, 30).warm == 2)
print("%d check(s) failed" % bad if bad else "all checks passed"); sys.exit(bool(bad))
