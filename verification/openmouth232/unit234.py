"""unit234.py PACK: the paint's limit (_face_limit) on made-up face maps: nothing beside the visible face, nothing jumps, an unreadable map never gives the wide oval back."""
import sys, types, numpy as np, cv2, logging
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, sys.argv[1]); logging.disable(50); import swap_engine as E
fails = 0
def check(n, ok, info=None):
    global fails; print(("PASS " if ok else "FAIL ") + n + ("  [%s]" % (info,) if info is not None else "")); fails += (not ok)
W = 256; ang = np.linspace(0, np.pi, 33); lp = np.linspace(0, 2 * np.pi, 20, endpoint=False)
pts = np.float32(np.vstack([np.stack([128 + 78 * np.cos(ang), 120 + 118 * np.sin(ang)], 1), np.tile([[128, 80]], (19, 1)), np.stack([128 + 27 * np.cos(lp), 184 + 13 * np.sin(lp)], 1), np.tile([[128, 100]], (34, 1))])) / 2
def face(cover=None):
    m = np.zeros((W, W), np.float32); cv2.ellipse(m, (128, 120), (80, 118), 0, 0, 360, 1.0, -1)
    if cover: m[:, cover:] = 0
    return cv2.GaussianBlur(m, (0, 0), 1.5)
img = np.full((128, 128, 3), 120, np.uint8); now = [face()]; E.occ_net_raw = lambda *a, **k: now[0]
f = lambda tr=None, **k: E._face_limit(img, pts, 128, track=tr, **k)
r = f(); check("a free face: painted whole, nothing beside the head", r[40:100, 40:88].min() > .99 and r[60, :18].max() < .01 and r[60, 112:].max() < .01)
now[0] = face(150); r = f(); check("hair over one side: paint up to it, none on it", r[60, 40:70].min() > .99 and r[:, 80:].max() < .01, round(float(r[:, 80:].max()), 3))
t = E.TrackState(0); R = []
for i in range(40): now[0] = face(150) if i < 10 or i >= 26 else np.zeros((W, W), np.float32); R.append(f(t).copy())
d = [float(np.abs(R[i] - R[i - 1]).max()) for i in range(1, 40)]; check("the map fails for 16 frames: the last shape is kept, then the outline comes gradually, and back gradually", max(d[:17]) < 1e-6 and 0 < max(d) <= 0.35, round(max(d), 2))
check("... and beside the head nothing is ever painted", max(float(x[60, :14].max()) for x in R) < .01 and max(float(x[60, 116:].max()) for x in R) < .01)
now[0] = np.zeros((W, W), np.float32); r = f(E.TrackState(1)); check("a map that fails from the start: the landmark outline, with the forehead", r[60, 45:85].min() > .99 and r[60, :14].max() < .01 and r[14, 64] > .9)
now[0] = face(); r = f(M=np.float32([[1, 0, 40], [0, 1, 0]]), frame_wh=(1280, 720)); check("the crop runs off the picture: not judged there", r[60, :38].min() > .99)
now[0] = face(110); riv = [pts + np.float32([34, 0])]; r = E._face_limit(img, pts, 128, rivals_aligned=riv); check("another face over most of it: inside its own outline nothing is taken away here (the two-face rules decide), beside it all", r[90, 38:88].min() > .95 and r[60, :14].max() < .01 and r[60, 116:].max() < .01, round(float(r[90, 38:88].min()), 2))
now[0] = None; check("no occlusion net: as before", f() is None); now[0] = face(); E._P["face_limit"] = 0; check("switched off: as 11.2.233", f() is None); E._P["face_limit"] = 1
check("no errors swallowed", not E.LIMIT_STATS.get("err"))
print("%d failed" % fails); sys.exit(fails > 0)
