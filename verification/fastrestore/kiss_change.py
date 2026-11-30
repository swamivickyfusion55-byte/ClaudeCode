"""v11.2.215 (SDOS-215): how much of each kissing face's visible area each output changed, frame by frame, on a make_kiss3d.py clip
(its _gt.npz: per frame and face the visible face mask 'a' at half resolution). Changed = differs from the input by more than 10 grey
levels. Per face: the mean, the frames where the share fell under half the face's own median (the replacement gone or mostly
gone: the original face showing), and the frame-to-frame jumps (the swap switching on and off).
usage: kiss_change.py CLIP.mp4 LABEL=OUT.mp4 [LABEL=OUT.mp4 ...]   (synthetic test clips only)"""
import sys, numpy as np, cv2
CLIP = sys.argv[1]
OUTS = [a.split("=", 1) for a in sys.argv[2:]]
g = np.load(CLIP[:-4] + "_gt.npz"); A = g["a"]


def frames(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return out


IN = frames(CLIP)
res = {}
for lab, p in OUTS:
    O = frames(p); ch = np.full((len(IN), 2), np.nan)
    for t in range(min(len(IN), len(O), len(A))):
        d = np.abs(O[t].astype(np.int16) - IN[t].astype(np.int16)) > 10
        for k in (0, 1):
            m = cv2.resize(A[t][k], (IN[t].shape[1], IN[t].shape[0]), interpolation=cv2.INTER_NEAREST) > 127
            if m.sum() >= 200:
                ch[t, k] = float(d[m].mean())
    res[lab] = ch
ref = np.nanmedian(np.vstack([res[lab] for lab, _ in OUTS]), axis=0)      # each face's typical share, over all outputs
print("share of each face's visible area changed by the swap (frames counted where it is visible)")
for k, nm in ((0, "A (behind)"), (1, "B (in front)")):
    for lab, _ in OUTS:
        v = res[lab][:, k]; f = np.isfinite(v); d = np.abs(np.diff(v)); d = d[np.isfinite(d)]
        low = int((v[f] < 0.5 * ref[k]).sum())
        runs, cur = 0, False
        for x in v:
            on = bool(np.isfinite(x) and x < 0.5 * ref[k])
            runs += int(on and not cur); cur = on
        print("%-13s %-6s mean %.2f | frames under half its median (%.2f): %3d of %3d, in %d stretch(es) | largest frame-to-frame change "
              "%.2f, changes over 0.15: %d" % (nm, lab, float(np.nanmean(v)), 0.5 * ref[k], low, int(f.sum()), runs,
                                               float(d.max()) if len(d) else 0.0, int((d > 0.15).sum())))
