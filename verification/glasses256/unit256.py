"""unit256.py PACK OLDPACK: the glasses formats (SDOS-256) without any model, and the old 3D looks exactly as 11.2.255 made them."""
import sys, importlib.util, types
import numpy as np, cv2
def load(pack, name):
    sp = importlib.util.spec_from_file_location(name, pack + "/depth3d.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D, O = load(sys.argv[1], "d256"), load(sys.argv[2], "d255")
bad = 0
def ok(n, v, info=""):
    global bad; bad += (not v); print(("ok    " if v else "FAIL  ") + n + ("   [" + str(info) + "]" if str(info) else ""))
for v, want in (("anaglyph", "anaglyph"), ("Red-Cyan", "anaglyph"), ("3D glasses", "anaglyph"), ("side_by_side", "sbs"), ("SBS", "sbs"), ("top-bottom", "tb"), ("tb", "tb"), (6, "anaglyph"), (7, "sbs"), (8, "tb")):
    ok("setting %r -> %s" % (v, want), D.parse_mode(v) == want, D.parse_mode(v))
for v in ("none", "popout", "depth", "popout_depth", "look", "look_depth", "pop-out + depth", 0, 1, 2, 3, 4, 5, "nonsense", None, "both", "nobars"):
    ok("old setting %r unchanged" % (v,), D.parse_mode(v) == O.parse_mode(v), (D.parse_mode(v), O.parse_mode(v)))
rng = np.random.default_rng(1); W, H = 640, 360
frame = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 1.2)
alpha = np.zeros((H, W), np.float32); cv2.ellipse(alpha, (320, 200), (80, 130), 0, 0, 360, 1.0, -1); alpha = cv2.GaussianBlur(alpha, (0, 0), 2)
seq = [np.roll(frame, 3 * i, axis=1) for i in range(40)]
for mod_ in (D, O):
    mod_.Effect3D.person_alpha = lambda self, f: alpha.copy()
for mode in ("popout", "depth", "popout_depth", "look", "look_depth"):
    for strength, motion in (("normal", "sway"), ("extra", "sway"), ("strong", "orbit")):
        a = D.Effect3D(mode, W, H, 30, strength, motion=motion); b = O.Effect3D(mode, W, H, 30, strength, motion=motion)
        same = all(np.array_equal(a.apply(f, i), b.apply(f, i)) for i, f in enumerate(seq))
        ok("%s / %s / %s: every frame identical to 11.2.255" % (mode, strength, motion), same)
def shift(l, r, x0, x1, y0, y1):          # how far left the patch sits in the right view (px): positive = in front of the screen
    t = cv2.cvtColor(l[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY); res = cv2.matchTemplate(cv2.cvtColor(r[y0 - 2:y1 + 2, x0 - 60:x1 + 60], cv2.COLOR_BGR2GRAY), t, cv2.TM_CCOEFF_NORMED)
    return 60 - int(np.unravel_index(res.argmax(), res.shape)[1])
for st in ("subtle", "normal", "strong", "extra"):
    e = D.Effect3D("sbs", W, H, 30, st); d = e._stereo_depth(alpha, 1.0, None); l, r = e._views(frame, d)
    p, b = shift(l, r, 300, 340, 190, 210), shift(l, r, 60, 130, 60, 90)
    ok("%s: person in front of the screen, background behind (left view / right view the right way round)" % st, p > 0 and b < 0, "person %+d px, background %+d px" % (p, b))
    if st == "subtle": prev = p - b
    else:
        ok("%s: more depth than the step below" % st, p - b > prev, p - b); prev = p - b
    ok("%s: no black border" % st, min(int(l[:, :3].max()), int(l[:, -3:].max()), int(r[:, :3].max()), int(r[:, -3:].max())) > 0)
for mode in ("anaglyph", "sbs", "tb"):
    for wh in ((640, 360), (642, 362), (360, 640)):
        e = D.Effect3D(mode, wh[0], wh[1], 30); f = np.full((wh[1], wh[0], 3), 90, np.uint8); out = e._pack(f, f)
        ok("%s %dx%d: same size out" % (mode, *wh), out.shape == f.shape and out.dtype == np.uint8, out.shape)
    e = D.Effect3D(mode, W, H, 30); e.person_alpha = types.MethodType(lambda self, f: None, e); out = e.apply(frame, 0)
    ok("%s: a frame the segmenter fails on is still packed" % mode, out.shape == frame.shape and np.array_equal(out, e._pack(frame, frame)) and not np.array_equal(out, frame))
w = np.full((16, 16, 3), 255, np.uint8); ok("white stays white in the anaglyph", int(D.Effect3D("anaglyph", 16, 16, 30)._pack(w, w).min()) >= 254)
print("%d check(s) failed" % bad if bad else "all checks passed"); sys.exit(bool(bad))
