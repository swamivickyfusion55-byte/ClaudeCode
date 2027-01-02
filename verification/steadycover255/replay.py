"""replay.py PACK NAME [k=v ...] [geom=truth] [show=18,20 OUT.jpg]: build_mask alone, on what a job gave it (dumpmask.py), frame by frame with one memory: the visible face left bare."""
import sys, os, types, pickle, glob, logging, numpy as np, cv2; logging.disable(50)
PACK, N = sys.argv[1:3]; S = "/tmp/claude-0/s/646435861116/scratchpad"; sys.path.insert(0, PACK); import swap_engine as E
KW = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
for k, v in KW.items():
    if k not in ("geom", "show"): E._P[k] = float(v)
E.occ_net_load(glob.glob(S + "/models/**/xseg_2.onnx", recursive=True)[0], threads=2)
D = pickle.load(open("/tmp/claude-0/bench_work/d_%s/mask_in.pkl" % N, "rb")); z = np.load(S + "/sc/%s_gt.npz" % N); A, O, K = z["a"][:, 0], z["o"], z["kps"][:, 0]; cap = cv2.VideoCapture(S + "/sc/%s.mp4" % N)
FA = max((a > 128).sum() for a in A); 
if KW.get("geom") == "bridge":                       # the path of core_pipeline._bridge_covered, with the detector's scores measured by score.py
    g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_; hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
    os.environ.setdefault("PHOENIX_PERSISTENT_OUTPUT_DIR", "/tmp/claude-0/hf_o"); os.environ.setdefault("PHOENIX_PERSISTENT_JOB_STATE_DIR", "/tmp/claude-0/hf_j"); import core_pipeline as cp
    sc_ = [int(v) / 100 for v in [l for l in open(S + "/r254/sc_%s.txt" % N) if l.startswith("score")][0].split()[1:]]
    T = cp._bridge_covered([(d["g"], dict(kps=d["kps"], lmk=d["lmk"], bbox=d["bbox"], det=True, score=max(0.01, sc_[d["g"]]))) for d in D], 0, 30.0); T = dict(T); n_ = 0
    for d in D:
        r = T.get(d["g"])
        if r is not None and r.get("bridged"): d.update(kps=r["kps"], lmk=r["lmk"], bbox=r["bbox"], M=np.float32(E.estimate_norm(r["kps"], d["size"]))); n_ += 1
    print("bridged", n_, "frames:", [g for g, r in T.items() if r.get("bridged")]); KW.pop("geom")
comp = E.AlignedCompositor.__new__(E.AlignedCompositor); tr = E.TrackState(0); bare, over = [], []; show = [int(v) for v in KW.get("show", "").split(",") if v]; R = []
for d in D:
    ok, f = cap.read(); H, W = d["kw"]["frame_wh"][1], d["kw"]["frame_wh"][0]; f = cv2.resize(f, (W, H)); g = d["g"]; sc = W / f.shape[1]
    kps, lmk, bb = d["kps"], d["lmk"], d["bbox"]
    if KW.get("geom") == "truth":
        kt = (K[g] * (W / (1280.0 if W > H else 720.0))).astype(np.float32); M0 = E.estimate_norm(kps, 128); I = cv2.invertAffineTransform(np.float32(E.estimate_norm(kt, 128))); l = lmk @ np.float32(M0)[:, :2].T + np.float32(M0)[:, 2]; lmk = (l @ I[:, :2].T + I[:, 2]).astype(np.float32); kps = kt
    sz = d["size"]; M = np.float32(d["M"]).reshape(2, 3) if KW.get("geom") is None else np.float32(E.estimate_norm(kps, sz)); al = cv2.warpAffine(f, M, (sz, sz), borderMode=cv2.BORDER_REPLICATE)
    face = E.PredictedFace(bb, kps, lmk, None, 0.5); face._track = tr; face._partners = d["partners"]; face._scene_faces = d["scene"]; face._hid = d["hid"]; face._erase_on = True; face._turn_yaw_now = d["yaw"]
    m = comp.build_mask(face, M, sz, track=tr, aligned_target=al, **d["kw"]); h_, w_ = A[g].shape; w = cv2.warpAffine(m, cv2.invertAffineTransform(M) * (w_ / W), (w_, h_))
    v = cv2.erode((A[g] > 200).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=4) > 0; bare.append((w[v] < .5).mean() if v.sum() > 60 else 0); o = cv2.erode((O[g] > 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    fx = o & (cv2.morphologyEx((A[g] > 128).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8)) > 0); over.append((w[fx] > .5).sum() / FA)
    if g in show:
        q = lambda a: cv2.cvtColor((cv2.resize(np.float32(a), (220, 220)) * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); i2 = cv2.resize(al, (220, 220)).copy()
        for p in (lmk @ M[:, :2].T + M[:, 2]) * (220 / sz): cv2.circle(i2, (int(p[0]), int(p[1])), 1, (0, 255, 0), -1)
        kn = tr.known or {}; row = np.hstack([i2, q(E.occ_net_raw(al)), q(kn.get("keep") if kn.get("keep") is not None else np.zeros((8, 8))), cv2.resize(kn["col"].astype(np.uint8), (220, 220)) if kn else i2, q(m)]); cv2.putText(row, "%d bare %d%%" % (g, 100 * bare[-1]), (4, 16), 0, .5, (0, 255, 255), 1); R.append(row)
b, o = np.array(bare), np.array(over); print("%-6s %-40s bare mean %.3f worst %.2f over25%% %d up %d | paint on the object, share of the face: mean %.3f worst %.3f" % (N, " ".join(a for a in sys.argv[3:] if not a.startswith("show") and "=" in a), b.mean(), b.max(), (b > .25).sum(), ((b[1:] >= .15) & (b[:-1] < .15)).sum(), o.mean(), o.max()))
if "list" in sys.argv: print("   ", " ".join("%d" % round(100 * v) for v in b))
if R: cv2.imwrite(sys.argv[-1], np.vstack(R))
