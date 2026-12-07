"""ghost_probe.py PACK ROOM.mp4 ROOM_clean.mp4 STRENGTH [on] [every=N]: how far the 3D effect's picture is from an ideal two-layer render
of the same frame (make_room.py gives the same room WITHOUT the people, and the people's TRUE colours and alpha): the people
moved as one piece by their own depth over the true background moved by the background's depth, the depth look on top. What differs from that ideal around the people is what the
eye sees as ghosts, trails and smears. Measured on the ring around the people (up to 6 % of the width from them) and on the whole
background. Prints the mean error (grey levels), the share of pixels off by more than 16 and by more than 32 levels."""
import sys, numpy as np, cv2
PACK, CLIP, CLEAN, STRENGTH = sys.argv[1:5]
AI = len(sys.argv) > 5 and sys.argv[5] == "on"
DUMP = next((a.split("=", 1)[1] for a in sys.argv[5:] if a.startswith("dump=")), None)      # dump=FRAME:PREFIX writes that frame's output and ideal
EVERY = int(next((a.split("=")[1] for a in sys.argv[5:] if a.startswith("every=")), "1"))
sys.path.insert(0, PACK)
import logging; logging.disable(logging.CRITICAL)
import depth3d as D
cap, cc = cv2.VideoCapture(CLIP), cv2.VideoCapture(CLEAN)
cf, ca = cv2.VideoCapture(CLIP[:-4] + "_fg.avi"), cv2.VideoCapture(CLIP[:-4] + "_alpha.avi")      # the true foreground colours and alpha
W, H = int(cap.get(3)), int(cap.get(4))
eff = D.Effect3D("look_depth", W, H, 30, STRENGTH, "light", ai=AI)
calls = []
_md = eff._maps_d
eff._maps_d = lambda d, i: calls.append(_md(d, i)) or calls[-1]
_pa = eff.person_alpha
eff._alpha = None
eff.person_alpha = lambda f: setattr(eff, "_alpha", _pa(f)) or eff._alpha
R = {"ring_mean": [], "ring16": [], "ring32": [], "bg32": []}
i = 0
while True:
    ok, f = cap.read(); ok2, cl = cc.read(); ok3, fgt = cf.read(); ok4, alt = ca.read()
    if not (ok and ok2 and ok3 and ok4): break
    n0 = len(calls)
    out = eff.apply(f, i)
    if (i % EVERY == 0 or (DUMP and i == int(DUMP.split(':')[0]))) and eff._alpha is not None and eff.fx_w >= 0.999:
        w = float(eff.fx_w)
        if eff.layered:
            (mxb, myb), (mxp, myp) = calls[-2], calls[-1]
        else:
            mxb, myb = eff._maps(None, i)
            mxp, myp = eff._maps_d(float(D.P["depth_person"]), i)
        at = alt[:, :, 0].astype(np.float32) / 255.0                       # the TRUE alpha and foreground colours, moved as the person is
        aw = cv2.remap(at, mxp, myp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fgf = fgt.astype(np.float32)
        if eff.extra:                                                          # (the same clarity / colour the effect gives the people)
            det = fgf - cv2.GaussianBlur(fgf, (0, 0), max(1.0, 0.006 * W)); fgf = fgf + float(D.P["clarity"]) * det
            mm = fgf.mean(axis=2, keepdims=True); fgf = np.clip(mm + (fgf - mm) * float(D.P["pop_sat"]), 0, 255)
        pw = cv2.remap(fgf, mxp, myp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        bw = cv2.remap(cl, mxb, myb, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        pre = np.clip(pw * aw[:, :, None] + bw * (1 - aw[:, :, None]) + 0.5, 0, 255).astype(np.uint8)
        ideal = eff._look(pre, aw)
        if DUMP and i == int(DUMP.split(":")[0]):
            cv2.imwrite(DUMP.split(":", 1)[1] + "_out.png", out); cv2.imwrite(DUMP.split(":", 1)[1] + "_ideal.png", ideal)
        E = np.abs(out.astype(np.float32) - ideal.astype(np.float32)).max(axis=2)
        solid = (aw > 0.5).astype(np.uint8)
        ring = (cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.06 * W) + 1,) * 2)) > 0) & (aw < 0.5)
        bg = aw < 0.1
        if ring.sum() > 500:
            R["ring_mean"].append(float(E[ring].mean())); R["ring16"].append(float((E[ring] > 16).mean())); R["ring32"].append(float((E[ring] > 32).mean()))
        R["bg32"].append(float((E[bg] > 32).mean()))
    if DUMP and i == int(DUMP.split(":")[0]): break
    i += 1
m = lambda k: float(np.mean(R[k])) if R[k] else float("nan")
print("%-10s ai=%-3s frames measured %d | ring: mean error %.2f, off by >16: %.1f %%, >32: %.1f %% | background (alpha under 0.1) >32: %.2f %%" % (
    STRENGTH, "on" if AI else "off", len(R["bg32"]), m("ring_mean"), 100 * m("ring16"), 100 * m("ring32"), 100 * m("bg32")))
