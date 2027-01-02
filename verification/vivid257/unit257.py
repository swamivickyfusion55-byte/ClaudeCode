"""unit257.py PACK OLD256: red-cyan in natural colours and a stronger Extra (SDOS-257); everything else as 11.2.256."""
import sys, importlib.util
import numpy as np, cv2
def load(pack, name):
    sp = importlib.util.spec_from_file_location(name, pack + "/depth3d.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D, O = load(sys.argv[1], "d257"), load(sys.argv[2], "d256")
bad = 0
def ok(n, v, info=""):
    global bad; bad += (not v); print(("ok    " if v else "FAIL  ") + n + ("   [" + str(info) + "]" if str(info) else ""))
W, H = 640, 360
rng = np.random.default_rng(2)
frame = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 1.2)
alpha = np.zeros((H, W), np.float32); cv2.ellipse(alpha, (320, 240), (90, 150), 0, 0, 360, 1.0, -1); alpha = cv2.GaussianBlur(alpha, (0, 0), 2)
for m in (D, O): m.Effect3D.person_alpha = lambda self, f: alpha.copy()
seq = [np.roll(frame, 3 * i, axis=1) for i in range(25)]
for mode in ("popout", "depth", "popout_depth", "look", "look_depth", "sbs", "tb"):
    for st in ("normal", "extra"):
        a, b = D.Effect3D(mode, W, H, 30, st), O.Effect3D(mode, W, H, 30, st)
        ok("%s / %s: identical to 11.2.256" % (mode, st), all(np.array_equal(a.apply(f, i), b.apply(f, i)) for i, f in enumerate(seq)))
# colours: with both eyes given the same picture, how far is the red-cyan frame from the picture (Lab colour, not brightness)
def chroma(x, y): return float(np.abs(cv2.cvtColor(x, cv2.COLOR_BGR2LAB).astype(np.float32)[:, :, 1:] - cv2.cvtColor(y, cv2.COLOR_BGR2LAB).astype(np.float32)[:, :, 1:]).mean())
patches = {"skin": (140, 170, 220), "dark skin": (60, 90, 140), "blue shirt": (150, 90, 50), "green": (70, 150, 80), "yellow": (60, 210, 230), "white": (245, 245, 245), "grey": (128, 128, 128), "red dress": (40, 40, 200), "lips": (100, 100, 190)}
e, o = D.Effect3D("anaglyph", 64, 64, 30), O.Effect3D("anaglyph", 64, 64, 30)
for n, c in patches.items():
    f = np.full((64, 64, 3), c, np.uint8); new, old = chroma(e._pack(f, f), f), chroma(o._pack(f, f), f)
    ok("colour of %s: nearer the original than 11.2.256" % n, new <= old + 0.5, "off %.1f, was %.1f" % (new, old))
red, cyan, black = np.full((16, 16, 3), (0, 0, 200), np.uint8), np.full((16, 16, 3), (200, 200, 0), np.uint8), np.zeros((16, 16, 3), np.uint8)
x, y = e._pack(red, black)[8, 8].astype(int), e._pack(black, cyan)[8, 8].astype(int)
ok("the left eye's picture goes to the red channel only", x[2] > 80 and x[0] < 10 and x[1] < 10, x.tolist())
ok("the right eye's picture goes to green and blue only", y[0] > 120 and y[1] > 120 and y[2] < 10, y.tolist())
w = np.full((64, 64, 3), 255, np.uint8); ok("white stays white", int(e._pack(w, w).min()) >= 254)
# depth: red-cyan Extra is deeper than before and comes out of the screen; at the border nothing does
def disp(mod, st, mode="anaglyph"):
    ef = mod.Effect3D(mode, W, H, 30, st); d = ef._stereo_depth(alpha, 1.0, None); l, r = ef._views(frame, d)
    def sh(x0, x1, y0, y1):
        t = cv2.cvtColor(l[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY); res = cv2.matchTemplate(cv2.cvtColor(r[y0 - 2:y1 + 2, x0 - 60:x1 + 60], cv2.COLOR_BGR2GRAY), t, cv2.TM_CCOEFF_NORMED)
        return 60 - int(np.unravel_index(res.argmax(), res.shape)[1])
    return sh(305, 335, 225, 245), sh(70, 130, 60, 90), sh(308, 332, 350, 357)
for st in ("normal", "strong", "extra"):
    p, b, edge = disp(D, st); p0, b0, _ = disp(O, st)
    print("      %-6s person %+d px (was %+d) · background %+d px (was %+d) · person at the bottom border %+d px" % (st, p, p0, b, b0, edge))
    if st == "extra":
        ok("extra: more depth than before", p - b > 1.3 * (p0 - b0), (p - b, p0 - b0))
        ok("extra: people come clearly out of the screen", p >= 2 * max(1, p0), (p, p0))
        ok("extra: at the border they stay near the screen", abs(edge) <= max(2, p // 4), edge)
    else:
        ok("%s: depth as before in the middle" % st, abs((p - b) - (p0 - b0)) <= 1, (p - b, p0 - b0))
print("%d check(s) failed" % bad if bad else "all checks passed"); sys.exit(bool(bad))
