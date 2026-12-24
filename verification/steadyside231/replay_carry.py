"""replay_carry.py PACK STEPS.pkl CLIP.mp4 [k=v ...] [list]: the carry of 11.2.231 alone, on the geometry a job recorded (trace.py), against the clip's true points. For each head
while the two touch: how far the detector's points and the carried points are from the true ones (share of the face height), and how much each shakes: the frame-to-frame
change of that error. k=v: engine settings (_P)."""
import sys, types, pickle, ast, numpy as np, cv2, logging; logging.disable(50)
PACK, PK, CLIP = sys.argv[1:4]
g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, PACK); import swap_engine as E
src = open(PACK + "/core_pipeline.py").read(); T = ast.parse(src); L = src.splitlines(True)
want = {"_hh_head", "_hh_cover", "_hh_apply", "_hh_flow", "_hh_sim_fit", "_hh_compose", "_hh_ref_make", "_hh_ref_track", "_side_flow", "_SideHold", "_front_relations", "_bbox_iou"}
ns = {"_E": E, "np": np, "cv2": cv2, "logging": logging, "FRONT_TREND": False, "_FRONT_MEM": {}, "_FRONT_STATS": {}}
for n in T.body:
    if getattr(n, "name", None) in want: exec("".join(L[n.lineno - 1:n.end_lineno]), ns)
cv2.setRNGSeed(int(next((a[5:] for a in sys.argv if a.startswith("seed=")), "0")))
for a in [q for q in sys.argv[4:] if not q.startswith("seed=")]:
    if "=" in a: k, v = a.split("="); E._P[k] = float(v)
S = pickle.load(open(PK, "rb")); K = np.load(CLIP[:-4] + "_gt.npz")["kps"]; cap = cv2.VideoCapture(CLIP); fr = {}
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    fr[i] = f; i += 1
H = ns["_SideHold"](); D = {0: [], 1: []}
for g, recs, cut in S:
    if g not in fr or g >= len(K): continue
    H.step(g, fr[g], recs, is_cut=cut); ov = H.over.get(g) or {}
    for q, (kps, bbox, lmk) in ov.items():
        k = K[g][q]; h = 1.9 * np.linalg.norm(k[:2].mean(0) - k[3:].mean(0)); e = lambda p: ((p - k).mean(0) / h, np.linalg.norm(p - k, axis=1).mean() / h)
        a, b = e(recs[q]["kps"]), e(kps); D[q].append((g, a[1], b[1], *a[0], *b[0]))
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in H.stats.items()})
for q in D:
    d = np.array(D[q])
    if not len(d): print("head", "AB"[q], "never carried"); continue
    sh = lambda c: np.linalg.norm(np.diff(d[:, c:c + 2], axis=0), axis=1)[np.diff(d[:, 0]) == 1]
    print("head %s, frames %d-%d: points off: detector mean %.2f (worst %.2f) | carried %.2f (worst %.2f) || shake per frame: detector %.3f (worst %.3f) | carried %.3f (worst %.3f)"
          % ("AB"[q], d[0, 0], d[-1, 0], d[:, 1].mean(), d[:, 1].max(), d[:, 2].mean(), d[:, 2].max(), sh(3).mean(), sh(3).max(), sh(5).mean(), sh(5).max()))
    if "list" in sys.argv: print("   " + " ".join("%d:%.2f>%.2f(%+.2f,%+.2f)" % (r[0], r[1], r[2], r[5], r[6]) for r in d[::4]))
