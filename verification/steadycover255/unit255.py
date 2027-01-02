"""unit255.py PACK: the turned-picture search, the reading checks and the tilted turn rule (SDOS-255), without any model."""
import sys, os, types
g = types.ModuleType("gradio"); g.Request = type("Request", (), {}); g.update = lambda **k: k; g.Error = Exception; sys.modules["gradio"] = g
h = types.ModuleType("huggingface_hub"); h.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = h
os.environ.setdefault("PHOENIX_PERSISTENT_OUTPUT_DIR", "/tmp/claude-0/hf_o"); os.environ.setdefault("PHOENIX_PERSISTENT_JOB_STATE_DIR", "/tmp/claude-0/hf_j"); sys.path.insert(0, sys.argv[1])
import numpy as np, cv2, core_pipeline as cp, config, logging; logging.disable(50); E = cp._E
bad = 0
def ok(n, v):
    global bad; bad += (not v); print(("ok    " if v else "FAIL  ") + n)
ok("version is 11.2.255 or later", tuple(int(x) for x in config.VERSION.lstrip("v").split(".")) >= (11, 2, 255))
# --- turning and back
im = np.zeros((90, 160, 3), np.uint8); im[20, 50] = 255
for q in (1, 2, 3):
    r, back = cp._turned_picture(im, q); y, x = np.argwhere(r[..., 0])[0]; p = back[:, :2] @ [x, y] + back[:, 2]; ok("a point on the picture turned %d quarter(s) comes back to its place" % q, np.allclose(p, [50, 20]))
class F(dict):
    def __getattr__(s, k): return s.get(k)
    def __setattr__(s, k, v): s[k] = v
def face(x, y, roll, w=60.0, score=0.8):
    a = np.radians(roll); d = np.array([np.sin(a), np.cos(a)]); e = np.array([d[1], -d[0]]); c = np.array([x, y], float)
    k = np.float32([c - e * .2 * w - d * .2 * w, c + e * .2 * w - d * .2 * w, c, c - e * .15 * w + d * .25 * w, c + e * .15 * w + d * .25 * w]); hw, hh = np.hypot(.5 * w * d[1], .65 * w * d[0]), np.hypot(.5 * w * d[0], .65 * w * d[1])
    f = F(); f.bbox = np.float32([x - hw, y - hh, x + hw, y + hh]); f.kps = k; f.det_score = score; t = np.linspace(0, 2 * np.pi, 106, endpoint=False); f.landmark_2d_106 = np.float32([c + e * .5 * w * np.cos(v) + d * .65 * w * np.sin(v) for v in t]); return f
for roll in (90, -90, 180): ok("the quarter turn for a face lying at %d deg makes it upright" % roll, {90: 3, -90: 1, 180: 2}[roll] == cp._quarter_for(roll))
ok("upright and slightly tilted faces need none", cp._quarter_for(0) == 0 and cp._quarter_for(40) == 0)
# a detector that sees only faces within 40 deg of upright, as the real one on side views
PEOPLE = []; SEEN = [0]
def fake(img, max_num=0, defer_embedding=False):
    SEEN[0] += 1; out = []; W, H = 400, 300; q = {(300, 400): (0, 2), (400, 300): (1, 3)}[img.shape[:2]]; q = q[1] if img[0, 0, 0] == 9 and q[1] == 2 else (q[0] if q[0] == 0 else (1 if img[0, 0, 0] == 7 else 3))
    for x, y, roll in PEOPLE:
        fw = {0: lambda p: p, 1: lambda p: np.stack([p[:, 1], W - 1 - p[:, 0]], 1), 2: lambda p: np.stack([W - 1 - p[:, 0], H - 1 - p[:, 1]], 1), 3: lambda p: np.stack([H - 1 - p[:, 1], p[:, 0]], 1)}[q]
        f = face(x, y, roll); k = fw(f.kps).astype(np.float32); r = E.face_roll(k)
        if abs(r) > 40: continue
        l = fw(f.landmark_2d_106).astype(np.float32); n = F(); n.kps = k; n.landmark_2d_106 = l; n.bbox = np.float32([*l.min(0), *l.max(0)]); n.det_score = 0.75; out.append(n)
    return out
cp._fa_get = fake
img = np.zeros((300, 400, 3), np.uint8); img[0, 0] = 1; img[0, -1] = 7; img[-1, -1] = 9; img[-1, 0] = 5          # (each turned picture can be told by its first pixel)
PEOPLE[:] = [(120, 150, 90), (290, 150, -90)]; A = cp._AngleSearch(); fs = A.look(img, fake(img), 2, 0, 30.0, [], (1, 1))
ok("two people lying head to head, unseen on the picture as it is: both found", len(fs) == 2)
ok("...at their real places and angles", all(min(np.abs(f.kps - face(*p).kps).max() for f in fs) < 1.0 for p in PEOPLE))
SEEN[0] = 0; fs = A.look(img, fake(img), 2, 30, 30.0, [], (1, 1)); ok("...a second later only those two turns are looked at (3 looks)", len(fs) == 2 and SEEN[0] == 3)
PEOPLE[:] = [(120, 150, 0), (290, 150, 5)]; A.reset(); A.calls = 10; SEEN[0] = 0; fs = A.look(img, fake(img), 2, 0, 30.0, [], (1, 1)); ok("everybody upright: no extra look", len(fs) == 2 and SEEN[0] == 1)
PEOPLE[:] = [(120, 150, 0)]; A.reset(); A.calls = 10; SEEN[0] = 0
for i in range(200): A.look(img, fake(img), 2, i, 30.0, [], (1, 1))
ok("one of two never there: %d extra looks in 200 frames, not 200" % (SEEN[0] - 200), SEEN[0] - 200 <= 70)
PEOPLE[:] = [(290, 150, -100)]; A.reset(); A.calls = 10; A.fruitless = 99; last = face(285, 150, -95); fs = A.look(img, fake(img), 1, 0, 30.0, [(last.bbox, last.kps)], (1, 1)); ok("somebody missing who was lying: looked for as they lay", len(fs) == 1 and A.hit.get(1) == 0)
ok("the same head from two turns is one face, the more upright reading", (lambda o: len(o) == 1 and o[0].tag == "up")(cp._join_angles([F(face(100, 100, 60), tag="lying", _tilt_left=60.0)], [F(face(102, 101, 60), tag="up", _tilt_left=5.0)])))
# --- readings
def rec(i, c=None, fold=False):
    f = face(100 + 2 * i if c is None else c, 150, 20, 80); l = f.landmark_2d_106.copy()
    if fold: l = l.mean(0) + 0.35 * (l - l.mean(0))
    return dict(kps=f.kps, lmk=l, bbox=f.bbox, det=True)
T = [(i, rec(i, fold=i in (10, 11))) for i in range(22)]; o = dict(cp._clean_readings(T, 0)); ar = lambda r: cv2.contourArea(cv2.convexHull(r["lmk"]))
ok("an outline folded up for two frames is replaced by its neighbours'", all(abs(ar(o[i]) / ar(o[5]) - 1) < 0.03 for i in range(22)) and np.abs(o[10]["lmk"] - rec(10)["lmk"]).max() < 1.5)
T = [(i, rec(i, c=190 if i == 9 else None)) for i in range(20)]; o = dict(cp._clean_readings(T, 0)); ok("a reading that jumps off the face for one frame is dropped", 9 not in o and len(o) == 19)
T = [(i, rec(i, c=100 if i < 10 else 250)) for i in range(20)]; ok("a real move (it stays there) is kept", len(cp._clean_readings(T, 0)) == 20)
T = [(i, rec(i * 9)) for i in range(20)]; ok("fast steady motion is kept", len(cp._clean_readings(T, 0)) == 20)
# --- the turn rule, lying
def tr(yaw, off, roll):
    a = np.radians(roll); d = np.array([np.sin(a), np.cos(a)]); e = np.array([d[1], -d[0]]); c = np.array([200., 200.]); k = np.float32([c - e * 5 - d * 30, c + e * 5 - d * 30, c + e * 10 * off, c - e * 4 + d * 30, c + e * 4 + d * 30])
    return cp._turned_away(dict(turn_yaw=yaw, kps=k, bbox=np.float32([150, 170, 250, 230]), det=True))
ok("lying in plain side view (model 84 deg, nose offset 2.8): NOT turned away", tr(84, 2.8, 90) is False); ok("lying and really turned away (offset 9): turned away", tr(85, 9, 90) is True)
# --- remembered skin, in every view
T_ = E.TrackState(0); pts = np.float32([[64 + 46 * np.cos(a), 64 + 46 * np.sin(a)] for a in np.linspace(0, 6.28, 40)]); yy, xx = np.mgrid[0:128, 0:128]; sk = np.dstack([100 + xx * .2, 125 + yy * .2, 165 + 0 * xx]).astype(np.uint8); one = np.ones((256, 256), np.float32)
E._known_face(sk, one, pts, 128, T_); arm = sk.copy(); arm[:, 70:] = (145, 167, 205); nope = np.zeros((256, 256), np.float32); m = E._known_face(arm, nope, pts, 128, T_)
ok("half the face covered and the map lost all of it: the visible half stays face", m[128, 80] > .9); ok("...the arm is not taken for face", m[128, 190] < .1)
arm2 = arm.copy(); arm2[:, 70:] = sk[:, 70:]; arm2[0, 0] = 1; m = E._known_face(arm2, nope, pts, 128, T_); ok("the same colour again where something lay: not face until the map says so", m[128, 190] < .1)
m = E._known_face(sk, one, pts, 128, T_); ok("...the map says so: face at once", m[128, 190] > .9)
T_.reset_for_cut(); ok("a cut: nothing is remembered", T_.known is None)
E._P["known_face"] = 0; T2 = E.TrackState(0); E._known_face(sk, one, pts, 128, T2); ok("switch known_face 0", getattr(T2, "known", None) is None); E._P["known_face"] = 1
T3 = E.TrackState(0); T3.side_was = None; r = [E._side_hold(T3, "a", v, .45) for v in (.9, .1, .0, .8)]; ok("a side view stays one through odd readings", all(v >= .45 for v in r)); ok("...but not for ever", [E._side_hold(T3, "a", .05, .45) for _ in range(20)][-1] < .45)
print("%d check(s) failed" % bad if bad else "all checks passed"); sys.exit(bool(bad))
