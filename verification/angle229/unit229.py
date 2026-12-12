"""unit229.py PACK: the turn warp's geometry, and that it is off below the cap. Synthetic crops only."""
import sys, types, numpy as np, cv2
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, sys.argv[1]); import logging; logging.disable(logging.CRITICAL)
import swap_engine as E
fails = 0
def check(n, ok, info=None):
    global fails; print(("PASS " if ok else "FAIL ") + n + ("  [%s]" % (info,) if info is not None else "")); fails += (not ok)
S = 128; cx = 0.4375 * S; R = 0.40 * S
def bars(xs, w=3):
    im = np.zeros((S, S, 3), np.uint8)
    for x in xs: im[:, int(x - w // 2):int(x + w // 2) + 1] = 255
    return im
def pos(im):
    c = im[S // 2, :, 0].astype(float); return float((c * np.arange(S)).sum() / max(1.0, c.sum())), float((c > 100).sum())
b = bars([cx + 0.3 * R, cx - 0.3 * R])
def runs(im):
    row = im[100, :, 0] > 100; out = []; x = 0
    while x < S:
        if row[x]:
            y = x
            while y < S and row[y]: y += 1
            out.append(((x + y - 1) / 2.0, y - x)); x = y
        else: x += 1
    return out
r0 = runs(b); r1 = runs(E.turn_warp_fake(b, 20.0, 1)); r2 = runs(E.turn_warp_fake(b, 20.0, -1))
print("   bars at", [round(c, 1) for c, _ in r0], "-> turned +20 toward +x:", [round(c, 1) for c, _ in r1], "| toward -x:", [round(c, 1) for c, _ in r2])
check("toward +x: the +x bar goes outward toward the silhouette (x = cx + R sin(17.5+20 deg) = 87)", len(r1) == 2 and abs(r1[1][0] - (cx + R * np.sin(np.radians(37.5)))) < 1.5, r1)
check("toward +x: the other bar moves toward the middle and on (x = cx + R sin(-17.5+20 deg) = 58)", len(r1) == 2 and abs(r1[0][0] - (cx + R * np.sin(np.radians(2.5)))) < 1.5, r1)
check("toward +x: the bar near the silhouette is foreshortened (its width does not grow)", len(r1) == 2 and r1[1][1] <= r0[1][1])
check("toward -x: the mirror image (the -x bar goes outward to x = cx - R sin(17.5+20 deg) = 25)", len(r2) == 2 and abs(r2[0][0] - (cx - R * np.sin(np.radians(37.5)))) < 1.5, r2)
e_row = E.turn_warp_fake(b, 20.0, 1)[40:44, :, 0]
check("at the eyes' height (row 40 of 128) the face is not moved at all", np.array_equal(e_row, b[40:44, :, 0]))
check("rows are not moved (a horizontal bar stays)", np.array_equal(E.turn_warp_fake(np.tile((np.arange(S) % 16 < 3)[:, None, None].astype(np.uint8) * 255, (1, S, 3)), 25.0, 1)[:, 5, 0] > 100, (np.arange(S) % 16 < 3)))
big = np.random.default_rng(1).integers(0, 255, (256, 256, 3)).astype(np.uint8)
check("a larger crop (a restored 256 face) keeps its size", E.turn_warp_fake(big, 15.0, 1).shape == big.shape)
check("outside the cylinder the crop is unchanged", np.array_equal(E.turn_warp_fake(big, 15.0, 1)[:, :4], big[:, :4]) and np.array_equal(E.turn_warp_fake(big, 15.0, 1)[:, -4:], big[:, -4:]))
# the paste-step correction: gate, sign, and the guard that keeps the lips inside the paste mask
class Tr: turn_yaw = 40.0
class Fc:
    kps = np.float32([[38.3, 51.7], [73.5, 51.5], [70.0, 72.0], [41.5, 92.4], [70.7, 92.2]]); _turn_yaw = None; _turn_yaw_now = None
M = np.float32([[1, 0, 0], [0, 1, 0]])
comp = E.AlignedCompositor.__new__(E.AlignedCompositor)
E._P["turn_warp_smooth"] = 1.0; E._P["turn_warp_gain"] = 1.0                       # (no smoothing, gain 1: each call stands alone, 72 deg = 17 deg extra)
def face_im(lip_x):
    """a skin-coloured crop with a red lip bar of 14 px width centred at lip_x, rows 95-105"""
    f = np.full((S, S, 3), (120, 150, 200), np.uint8); f[95:105, int(lip_x - 7):int(lip_x + 7)] = (60, 40, 190); return f
wide = np.ones((S, S), np.float32)                              # a paste mask that takes the whole crop
im = face_im(cx + 0.45 * R)
def go(face, yaw, mask, fake=im):
    E.TURNWARP_STATS.update(warped=0, deg_sum=0.0, max=0.0, reduced=0, dropped=0, no_lips=0, contact=0); E._TURN_D.clear(); E._TURN_SIGN.clear()
    t = Tr(); t.turn_yaw = yaw; face._turn_yaw_now = yaw
    return comp._turn_apply(fake, mask, face, M, t)
check("below the cap (a 40 deg head): the crop is returned as it is", go(Fc(), 40.0, wide) is im)
o = go(Fc(), 72.0, wide)
check("72 deg, the whole crop painted: re-projected by the full 17 deg", o is not im and not np.array_equal(o, im) and abs(E.TURNWARP_STATS["max"] - 17.0) < 0.01 and E.TURNWARP_STATS["reduced"] == 0, E.TURNWARP_STATS)
go(Fc(), 88.0, wide)
check("88 deg: capped at turn_warp_max (30)", abs(E.TURNWARP_STATS["max"] - 30.0) < 0.01, E.TURNWARP_STATS["max"])
E._P["turn_warp"] = 0
check("switched off (turn_warp = 0): the crop is returned as it is", go(Fc(), 72.0, wide) is im)
E._P["turn_warp"] = 1
fl = Fc(); fl.kps = fl.kps.copy(); fl.kps[2] = [41.0, 72.0]
oL = go(fl, 72.0, wide, fake=face_im(cx - 0.45 * R))
check("the nose on the left of the eyes' middle: turned toward -x (the other way)", np.array_equal(oL, E.turn_warp_fake(face_im(cx - 0.45 * R), 17.0, -1)))
check("the nose on the right: turned toward +x", np.array_equal(o, E.turn_warp_fake(im, 17.0, 1)))
# the guard: a mask that stops where the warp would push the lips
edge = int(cx + R * np.sin(np.radians(30.0)))                    # the lips (at 26 deg) would go to ~43 deg: past this edge
cut = np.zeros((S, S), np.float32); cut[:, :edge] = 1.0
def ret(f, m):
    i, t = E._lip_mass(f, m); return i / max(t, 1e-6)
r_base = ret(im, cut); r_full = ret(E.turn_warp_fake(im, 17.0, 1), cut)
o2 = go(Fc(), 72.0, cut)
check("the lips would leave the paste mask at the full strength (premise of the guard)", r_full < 0.85 * r_base, (round(r_base, 2), round(r_full, 2)))
check("guard: a strength is picked that keeps the painted share of the lips >= 85 % of what it was, or the picture is left as it was",
      (o2 is im) or ret(o2, cut) >= 0.85 * r_base, (E.TURNWARP_STATS, round(ret(o2, cut), 2), round(r_base, 2)))
check("guard: it was cut back or dropped, not applied in full", E.TURNWARP_STATS["reduced"] + E.TURNWARP_STATS["dropped"] >= 1, E.TURNWARP_STATS)
tight = np.zeros((S, S), np.float32); tight[:, :int(cx + 0.3 * R)] = 1.0         # a mask that already cuts the lips: nothing to keep, nothing to harm
o3 = go(Fc(), 72.0, tight)
check("lips already outside the mask: left as they were or not worse", (o3 is im) or ret(o3, tight) >= 0.85 * ret(im, tight), E.TURNWARP_STATS)
bare = np.full((S, S, 3), (120, 150, 200), np.uint8)
check("no distinct lips to judge by: left as it was (and counted)", go(Fc(), 72.0, wide, fake=bare) is bare and E.TURNWARP_STATS["no_lips"] == 1, E.TURNWARP_STATS)
fc = Fc(); fc._partners = [{"kps": None}]
check("a face touching another (a kiss): left exactly as it was, and counted", go(fc, 72.0, wide) is im and E.TURNWARP_STATS["contact"] == 1, E.TURNWARP_STATS)
fc2 = Fc(); fc2._partners = []
check("no partners (an empty list): corrected as usual", go(fc2, 72.0, wide) is not im)
print("%d failed" % fails); sys.exit(1 if fails else 0)
