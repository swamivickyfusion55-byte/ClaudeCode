"""replay_mask.py PACK STEPS.pkl CLIP.mp4 [k=v ...] [list] [dump=f1,f2 OUT.jpg]: the paint masks of two faces in contact, on the geometry a job recorded: carry, front / behind,
partners and AlignedCompositor.build_mask exactly as the paint stage calls them. For each head the cover over its truly visible face and what lies on the other one."""
import sys, pickle, ast, os, numpy as np, cv2, logging, types; logging.disable(50)
PACK, PK, CLIP = sys.argv[1:4]
g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, PACK); import swap_engine as E
import onnxruntime as ort
src = open(PACK + "/core_pipeline.py").read(); L = src.splitlines(True); ns = {"_E": E, "np": np, "cv2": cv2, "logging": logging, "FRONT_TREND": False}
for n in ast.parse(src).body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "").startswith(("_FRONT", "_SH", "_HH", "FRONT"))):
        try: exec("".join(L[(n.decorator_list[0].lineno if getattr(n, "decorator_list", None) else n.lineno) - 1:n.end_lineno]), ns)
        except Exception as e: pass
for a in sys.argv[4:]:
    if "=" in a and not a.startswith(("dump", "swap")): k, v = a.split("="); E._P[k] = float(v)
import glob; E.occ_net_load((glob.glob('/tmp/claude-0/s/646435861116/scratchpad/models/**/xseg_2.onnx', recursive=True) + [''])[0], threads=4)
S = pickle.load(open(PK, "rb")); G = np.load(CLIP[:-4] + "_gt.npz"); K, A = G["kps"], G["a"]; cap = cv2.VideoCapture(CLIP); fr = {}; i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    fr[i] = f; i += 1
lo, hi = S[0][0], S[-1][0]; first = next((g for g, r, _ in S if g > 40), 41); comp = E.AlignedCompositor.__new__(E.AlignedCompositor); tr = {0: E.TrackState(0), 1: E.TrackState(1)}
H = ns["_SideHold"](); CAP = {}
def _wrap(name):
    f = getattr(E, name)
    def w(*a, **k):
        r = f(*a, **k); CAP[name] = (a, k, r); return r
    setattr(E, name, w)
for n_ in ("_own_side_edge", "profile_mask", "occ_net_raw", "_hide_partner", "_mouth_is_face"): _wrap(n_)
BLAME = []
SW = "swap=1" in sys.argv; C = {0: [], 1: []}; Q = {0: [], 1: []}; dump = {}; want = next((a[5:] for a in sys.argv if a.startswith("dump=")), ""); want = [int(x) for x in want.split(",") if x]; flips = 0; last = None
for g, recs, cut in S:
    if g not in fr: continue
    H.step(g, fr[g], recs, is_cut=cut)
    if not (44 <= g <= 134): continue
    raw = {q: dict(r) for q, r in recs.items()}; rec = H.apply({q: dict(r) for q, r in recs.items()}, g); f = fr[g]
    ns["_FRONT_NOW"].clear(); ns["_FRONT_NOW"].update(ns["_front_relations"](raw if g in H.over else rec, g)); fn = dict(ns["_FRONT_NOW"])
    if fn and last is not None and fn != last: flips += 1
    last = fn or last
    for q, r in rec.items():
        face = E.PredictedFace(r["bbox"], r["kps"], r["lmk"], None, 0.5); face._track = tr[q]; face._partners = ns["_partner_info"](rec, q); face._hid = False; face._erase_on = False
        M = E.estimate_norm(r["kps"], 128); al = cv2.warpAffine(f, M, (128, 128), borderMode=cv2.BORDER_REPLICATE)
        m = comp.build_mask(face, M, 128, track=tr[q], occlusion_guard=0.9, aligned_target=al, rivals=ns["_rival_landmarks"](rec, q), frame_wh=(f.shape[1], f.shape[0]))
        w = cv2.warpAffine(m, cv2.invertAffineTransform(M) * 0.5, (640, 360)); vz = [cv2.erode((A[g][h] > 200).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0 for h in (0, 1)]
        if "blame" in sys.argv and (1 - q if SW else q) == 0 and "_own_side_edge" in CAP and "profile_mask" in CAP:
            pts_ = E._landmarks_to_aligned(r["lmk"], M, 128); tm = cv2.warpAffine(cv2.resize(A[g][0], (1280, 720)), M, (128, 128)) > 200; side_ = CAP["_own_side_edge"][2]; seg = cv2.resize(CAP["_mouth_is_face"][2], (128, 128))
            hm = np.zeros((128, 128), np.uint8); cv2.fillConvexPoly(hm, cv2.convexHull(np.round(pts_).astype(np.int32)), 1); hm = cv2.dilate(hm, np.ones((11, 11), np.uint8))
            lost = tm & (m < 0.5); n = max(1, tm.sum()); BLAME.append((lost.sum() / n, (lost & (side_ < 0.5)).sum() / n, (lost & (side_ >= 0.5) & (hm == 0)).sum() / n, (lost & (side_ >= 0.5) & (hm > 0) & (seg < 0.5)).sum() / n, (lost & (side_ >= 0.5) & (hm > 0) & (seg >= 0.5)).sum() / n))
        hd = 1 - q if SW else q; C[hd].append((g, w[vz[hd]].mean(), w[vz[1 - hd]].mean())); Q[hd].append(w.max())
        if g in want: dump[(g, q)] = (al, m)
for q in C:
    c = np.array(C[q]); d = np.abs(np.diff(c[:, 1])); print("head %s: cover mean %.2f lowest %.2f | under 0.5 on %d of %d | largest one-frame change %.2f, sum %.1f | on the other's face mean %.3f worst %.2f" % ("AB"[q], c[:, 1].mean(), c[:, 1].min(), (c[:, 1] < .5).sum(), len(c), d.max(), d.sum(), c[:, 2].mean(), c[:, 2].max()))
    if "list" in sys.argv: print("   " + " ".join("%d:%.2f" % (r[0], r[1]) for r in c[::3]))
if BLAME:
    B = np.array(BLAME); print("head A visible face lost: total %.2f | to the dividing line %.2f | outside the landmark outline %.2f | the net says not face %.2f | other rules %.2f (frames %d)" % (*B.mean(0), len(B)))
print("front / behind changed %d times" % flips)
if want:
    t = [np.vstack([np.hstack([cv2.resize(x, (170, 170)) for x in (al, np.where(m[..., None] > .5, al, (al * .25).astype(np.uint8)))]) for q in (0, 1) for al, m in [dump[(g, q)]]]) for g in want if (g, 0) in dump and (g, 1) in dump]; cv2.imwrite(sys.argv[-1], np.hstack(t))
