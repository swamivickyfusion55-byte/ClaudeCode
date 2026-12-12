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
# the compositor's gate: off below the cap, on beyond, the sign from the 5 points, off when switched off
class Tr: turn_yaw = 40.0
class Fc:
    kps = np.float32([[38.3, 51.7], [73.5, 51.5], [70.0, 72.0], [41.5, 92.4], [70.7, 92.2]]); _turn_yaw = None
M = np.float32([[1, 0, 0], [0, 1, 0]])
comp = E.AlignedCompositor.__new__(E.AlignedCompositor)
im = big.copy()
check("below the cap (a 40 deg head): the crop is returned as it is", comp._turn_fix(im, Fc(), M, Tr()) is im)
tr = Tr(); tr.turn_yaw = 72.0
o = comp._turn_fix(im, Fc(), M, tr)
check("72 deg (cap 55, gain 1): re-projected by 17 deg", o is not im and not np.array_equal(o, im) and abs(E.TURNWARP_STATS["max"] - 17.0) < 0.01, E.TURNWARP_STATS)
tr2 = Tr(); tr2.turn_yaw = 88.0; comp._turn_fix(im, Fc(), M, tr2)
check("88 deg: capped at turn_warp_max (30)", abs(E.TURNWARP_STATS["max"] - 30.0) < 0.01, E.TURNWARP_STATS["max"])
E._P["turn_warp"] = 0
check("switched off (turn_warp = 0): the crop is returned as it is", comp._turn_fix(im, Fc(), M, tr) is im)
E._P["turn_warp"] = 1
fl = Fc(); fl.kps = fl.kps.copy(); fl.kps[2] = [41.0, 72.0]
t3 = Tr(); t3.turn_yaw = 72.0
oL = comp._turn_fix(im, fl, M, t3)
check("the nose on the left of the eyes' middle: turned toward -x (the other way)", not np.array_equal(oL, o) and np.array_equal(oL, E.turn_warp_fake(im, 17.0, -1)))
check("the nose on the right: turned toward +x", np.array_equal(o, E.turn_warp_fake(im, 17.0, 1)))
print("%d failed" % fails); sys.exit(1 if fails else 0)
