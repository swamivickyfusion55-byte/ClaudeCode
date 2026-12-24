"""stage_look.py PACK CLIP SRC.jpg OUT.jpg f1,f2: one row per frame: the footage's crop, the swap network's own output, the paint weight, their mix, the net's map: where does the
footage's mouth come from? Network, detector and masks are the engine's own (memory of earlier frames: the 6 frames before)."""
import warnings; warnings.filterwarnings("ignore")
import sys, types, glob, numpy as np, cv2, logging; logging.disable(50); PACK, CLIP, SRC, OUT, FR = sys.argv[1:6]
g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, PACK); import swap_engine as E, insightface; from insightface.app import FaceAnalysis
E.occ_net_load(glob.glob("/tmp/claude-0/s/646435861116/scratchpad/models/**/xseg_2.onnx", recursive=True)[0], threads=2)
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_2d_106", "recognition"], providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.28)
sw = insightface.model_zoo.get_model("/tmp/claude-0/swapmodel/inswapper_128.onnx", providers=["CPUExecutionProvider"]); src = max(fa.get(cv2.imread(SRC)), key=lambda q: q.det_score)
cap = cv2.VideoCapture(CLIP); V = []
while True:
    ok, f = cap.read()
    if not ok: break
    V.append(f)
rows = []
for F in (int(x) for x in FR.split(",")):
    tr = E.TrackState(0); comp = E.AlignedCompositor.__new__(E.AlignedCompositor)
    for i in range(max(0, F - 6), F + 1):
        q = max(fa.get(V[i]), key=lambda q: q.det_score); M = E.estimate_norm(q.kps, 128); al = cv2.warpAffine(V[i], M, (128, 128), borderMode=cv2.BORDER_REPLICATE)
        fc = E.PredictedFace(q.bbox, q.kps, q.landmark_2d_106, None, .7); fc._track = tr; m = comp.build_mask(fc, M, 128, track=tr, occlusion_guard=0.9, aligned_target=al, rivals=[], frame_wh=(1280, 720))
    raw, _ = sw.get(V[F], q, src, paste_back=False); mix = al * (1 - m[..., None]) + raw * m[..., None]; pts = E._landmarks_to_aligned(q.landmark_2d_106, M, 128); a2 = al.copy()
    for p in pts[E._LIPS]: cv2.circle(a2, tuple(int(v) for v in p), 1, (0, 255, 0), -1)
    rows.append(np.hstack([cv2.resize(x.astype(np.uint8), (300, 300), interpolation=cv2.INTER_CUBIC) for x in (a2, raw, np.repeat(m[..., None] * 255, 3, 2), mix, np.repeat(E._mouth_is_face(E.occ_net_raw(al), pts, 128)[::2, ::2, None] * 255, 3, 2))]))
cv2.imwrite(OUT, np.vstack(rows))
