"""ai_smooth_probe.py PACK ROOM.mp4: the AI depth as the 3D effect uses it (smoothed over frames, the people's area filled from
around them) against the room's true depth (make_room.py): the background's rank correlation and the frame-to-frame change."""
import sys, numpy as np, cv2
sys.path.insert(0, sys.argv[1])
import logging; logging.disable(logging.CRITICAL)
import depth3d as D
CLIP = sys.argv[2]; g = np.load(CLIP[:-4] + "_gt.npz"); Z, PE = g["z"], g["people"]
cap = cv2.VideoCapture(CLIP); W, H = int(cap.get(3)), int(cap.get(4))
e = D.Effect3D("look_depth", W, H, 30, "normal", "light", ai=True)
def rank(x):
    o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r
prev = prevt = None; cs, fl, flt = [], [], []; i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    a = e.person_alpha(f); jump = e._jump; e._jump = False
    d = e._ai_bg_depth(f, a, jump)
    zt = Z[i]; bg = PE[i] == 0
    ds = cv2.resize(d, (zt.shape[1], zt.shape[0]), interpolation=cv2.INTER_AREA)
    disp = 1.0 / np.maximum(zt, 0.1)
    idx = np.random.default_rng(i).choice(np.flatnonzero(bg.ravel()), 4000, replace=False)
    cs.append(np.corrcoef(rank(ds.ravel()[idx]), rank(disp.ravel()[idx]))[0, 1])
    dn = ds / D.P["ai_bg_max"]; dt = (disp - disp[bg].min()) / max(1e-6, disp[bg].max() - disp[bg].min())
    if prev is not None:
        fl.append(float(np.abs(dn - prev)[bg].mean())); flt.append(float(np.abs(dt - prevt)[bg].mean()))
    prev, prevt = dn, dt; i += 1
print("as used by the effect: background rank correlation median %.3f (min %.3f); frame-to-frame change mean %.4f (max %.4f), the true change mean %.4f (max %.4f)" % (
    np.median(cs), np.min(cs), np.mean(fl), np.max(fl), np.mean(flt), np.max(flt)))
