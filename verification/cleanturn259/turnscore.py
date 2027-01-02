"""turnscore.py TAG CLIP_GT LABEL: the paint's strength on each true head, by its true turn (deg); for clips without a known turn: lowest strength, frames under 0.9. A head with no paint at all counts 0."""
import sys, json, glob, numpy as np, cv2
tag, gt, lab = sys.argv[1:4]; z = np.load(gt); K = z["kps"]; J = json.load(open("/tmp/claude-0/bench_work/%s/trace.json" % tag))["paint"]; wd = "/tmp/claude-0/bench_work/" + tag; f = lambda p: cv2.VideoCapture(p).get(4); K = K * (f(glob.glob(wd + "/out/**/*.mp4", recursive=True)[0]) / (2.0 * z["a"].shape[-2]))    # (the job scales tall pictures down)
n, h = K.shape[:2]; A = np.zeros((n, h)); G = np.full((n, h), np.nan)
for p in J:
    g = p["g"]
    if g >= n: continue
    b = np.array(p["bbox"]); c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); e = [np.linalg.norm(c - K[g, j].mean(0)) / np.linalg.norm(K[g, j, 3:].mean(0) - K[g, j, :2].mean(0)) for j in range(h)]; j = int(np.argmin(e))
    if e[j] < 1.3: A[g, j] = max(A[g, j], p["alpha"]); G[g, j] = p["gap"] if p.get("gap") is not None and p["det"] else G[g, j]
y = np.abs(z["pose"][:, 0]) if "pose" in z.files and z["pose"].ndim == 2 else (np.abs(z["yaw"][:, 0]) if "yaw" in z.files else np.zeros(n))
if h == 1 and y.max() > 1:
    print("%-12s" % lab, " | ".join("%d-%d: %.2f (n %d)" % (a, b, A[(y >= a) & (y < b), 0].mean(), ((y >= a) & (y < b)).sum()) for a, b in ((0, 60), (60, 80), (80, 90), (90, 97), (97, 104), (104, 125)) if ((y >= a) & (y < b)).any()), "| ups and downs", int((np.abs(np.diff((A[:, 0] > .5).astype(int)))).sum()))
else:
    print("%-12s" % lab, " | ".join("head %s: lowest %.2f, under 0.9 on %d of %d, lowest gap %s" % ("AB"[j], A[:, j].min(), (A[:, j] < .9).sum(), n, "-" if np.isnan(G[:, j]).all() else "%.2f" % np.nanmin(G[:, j])) for j in range(h)))
if len(sys.argv) > 4: print("   ", " ".join("%d:%.1f/%s" % (g, A[g, 0], "-" if np.isnan(G[g, 0]) else "%.2f" % G[g, 0]) for g in range(0, n, 3)))
