"""stages.py WORKDIR CLIP_gt.npz FROM TO [STEP]: per frame and person: how far the points used are from the true ones (in face heights), and what each mask rule left."""
import sys, json, numpy as np
WD, GT, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); st = int(sys.argv[5]) if len(sys.argv) > 5 else 1
g = np.load(GT); K = g["kps"]; t = json.load(open(WD + "/trace.json")); cov = np.load(WD + "/cover.npy")
for p in t["paint"]:
    k = p["g"]
    if not (a <= k <= b) or (k - a) % st: continue
    kp = np.array(p["kps"]); c = kp.mean(0); d = [np.linalg.norm(K[k][q].mean(0) - c) for q in range(K.shape[1])]; h = p["slot"]
    H = 1.9 * np.linalg.norm(K[k][h][:2].mean(0) - K[k][h][3:].mean(0)); e = np.linalg.norm(kp - K[k][h], axis=1).mean() / H; s = p.get("st", {})
    print("%3d %s cover %.2f | points off %.2f (centre %+.0f,%+.0f px) | front %s guard %.1f | %s" % (k, "AB"[h], cov[k, h], e, *(c - K[k][h].mean(0)), p.get("front"), p.get("guard", 0), " ".join("%s %s" % (n.replace("_mask", "").replace("occluder_keep", "colour").replace("occ_net_keep", "net"), ",".join("%.2f" % v for v in q[:3])) for n, q in s.items())))
