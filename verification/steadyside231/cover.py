"""cover.py WORKDIR CLIP_gt.npz [LABEL] [list]: how opaque the replacement is over each person's truly visible face, frame by frame (1 = fully replaced, 0 = the
original). For each head: the mean cover over its visible face (rim of 3 px left out), the frames that show the original (cover under 0.15), and DIPS: how far the
cover falls under what it was within the last second (its 80th percentile), i.e. what the eye sees as a return to the original; and the largest one-frame change."""
import sys, json, numpy as np, cv2
WD, GT = sys.argv[1:3]; LAB = sys.argv[3] if len(sys.argv) > 3 else ""
g = np.load(GT); A, Y, K = g["a"], g["yaw"], g["kps"]; tr = json.load(open(WD + "/trace.json")); mk = np.load(WD + "/trace.npz"); P = {}
for p in tr["paint"]:
    k = p["g"]
    if k >= len(A): continue
    b = p["bbox"]; c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); h = int(np.argmin([np.linalg.norm(K[k][q].mean(0) - c) for q in range(K.shape[1])])); P[(k, p["slot"])] = (p, h)
names = "AB"; n = len(A); cov = np.zeros((n, K.shape[1])); leak = np.zeros((n, K.shape[1])); info = {}
own = {}                                                                          # which head each replacement belongs to: the one it is mostly on
for (k, s), (p, h) in P.items(): own.setdefault(s, []).append(h)
own = {s: int(np.round(np.mean(v))) for s, v in own.items()}
vz = {}
for k in range(n):
    for h in range(K.shape[1]):
        v = cv2.erode((A[k][h] > 200).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0; vz[h] = v
    for s, h in own.items():
        if (k, s) not in P: continue
        m = mk["%d_%d" % (k, s)].astype(np.float32) / 255; info[(k, h)] = P[(k, s)][0]
        if vz[h].sum() > 40: cov[k, h] = m[vz[h]].mean()
        for o in range(K.shape[1]):
            if o != h and vz[o].sum() > 40: leak[k, h] = m[vz[o]].mean()
out = {}
for h in range(K.shape[1]):
    c = cov[:, h]; first = int(np.argmax(c > 0.5)) if (c > 0.5).any() else 0
    dip = np.array([max(0.0, np.percentile(c[max(first, k - 30):k + 1], 80) - c[k]) if k > first else 0.0 for k in range(n)]); st = np.abs(np.diff(c[first:]))
    out[h] = c
    print("%-16s head %s: mean cover %.2f; original shown on %3d of %d frames; dips over 0.15 on %3d frames, over 0.30 on %3d, deepest %.2f; largest one-frame change %.2f, sum of changes %.1f; on the other's face at most %.2f"
          % (LAB, names[h], c[first:].mean(), int((c[first:] < 0.15).sum()), n - first, int((dip > 0.15).sum()), int((dip > 0.30).sum()), dip.max(), st.max() if len(st) else 0, st.sum(), leak[:, h].max()))
if "list" in sys.argv:
    for k in range(n):
        r = ["%3d" % k]
        for h in range(K.shape[1]):
            i = info.get((k, h)); r.append("%s yaw %3.0f cover %.2f %s" % (names[h], Y[k][h], cov[k, h], "-" * 40 if i is None else "a%.2f tw%.2f rd%3.0f %s m%.2f p%d r%d w%.0f" % (i["alpha"], i["tw"] if i["tw"] is not None else -1, i["yaw"] or 0, "det" if i["det"] else "HLD", i.get("mask", 0), i["partners"], i["rivals"], i["warp"])))
        print("  | ".join(r))
np.save(WD + "/cover.npy", cov)
