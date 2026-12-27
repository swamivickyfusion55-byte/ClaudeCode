"""isfit.py PACK WORKDIR: is the paste exactly the standard alignment fitted to the reading?

If it is, then "where the template's points land" differs from the reading only by the residual that
a rigid fit of a FRONTAL template onto a turned face must leave, and that residual is not a fault -
it is what ArcFace alignment is.  The swapped face is produced in that same aligned crop, so its
features follow the crop, not the template's points."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, sys.argv[1]); os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E
recs = json.load(open(os.path.join(sys.argv[2], "trace.json")))["paint"]
DST = np.asarray(E.ARCFACE_DST, np.float32)
d_fit, d_mk, yaws = [], [], []
for r in recs:
    k = np.asarray(r.get("kps"), np.float32); m = r.get("mkps")
    if k is None or m is None or k.shape != (5, 2):
        continue
    m = np.asarray(m, np.float32)
    # the standard alignment: the best SIMILARITY (turn, scale, shift - no shear) from the
    # canonical frontal template onto the reading
    # least squares similarity (umeyama), exactly what insightface's norm_crop uses -
    # not LMEDS, which picks a subset and on five points can pick a bad one
    s1, s2 = DST.astype(np.float64), k.astype(np.float64)
    m1, m2 = s1.mean(axis=0), s2.mean(axis=0)
    x1, x2 = s1 - m1, s2 - m2
    C = (x2.T @ x1) / len(s1)
    U, D, Vt = np.linalg.svd(C)
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[1, 1] = -1
    R = U @ S @ Vt
    var1 = float((x1 ** 2).sum() / len(s1))
    sc_ = float((D * np.diag(S)).sum()) / var1
    fit = (sc_ * (s1 @ R.T) + m2).astype(np.float32)
    sc = float(np.linalg.norm(k[:2].mean(axis=0) - k[3:5].mean(axis=0))) + 1e-6
    d_fit.append(100.0 * float(np.mean(np.linalg.norm(fit - k, axis=1))) / sc)   # what a rigid fit must leave
    d_mk.append(100.0 * float(np.mean(np.linalg.norm(m - fit, axis=1))) / sc)    # how far the paste is FROM that fit
    yaws.append(abs(float(r.get("yaw", 0.0))))
a, b = np.array(d_fit), np.array(d_mk)
print("%-22s | a rigid fit of the frontal template must leave %.2f%% | the paste sits %.2f%% from that fit"
      " | yaw %.0f deg | %d frames" % (os.path.basename(sys.argv[2]), a.mean(), b.mean(),
                                       float(np.mean(yaws)), len(a)))
