"""up_probe.py PACK CLIP [step]: the PACK's own detection (core_pipeline._fa_get) and turn reading (swap_engine.turn_pose) on a
make_turn.py clip: 5-point error (eye distances), outline IoU with the true visible face, the turn read (true turn alongside)."""
import sys, types, numpy as np, cv2
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
PACK, CLIP = sys.argv[1:3]; STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, PACK)
import logging; logging.disable(logging.CRITICAL)
import core_pipeline as cp
E = cp._E
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition", "landmark_2d_106"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
for m in fa.models.values():
    if getattr(m, "taskname", "") == "detection": m.det_thresh = 0.28
cp._fa = fa
E.turn_model_load(None, "/root/.insightface/models/buffalo_l/1k3d68.onnx")
g = np.load(CLIP[:-4] + "_gt.npz"); KP = g["kps"]; Y = g["yaw"]; A = g["a"]
cap = cv2.VideoCapture(CLIP); i = 0; errs, ious, dy = [], [], []
while True:
    ok, f = cap.read()
    if not ok: break
    if i % STEP == 0:
        kp = KP[i]; ed = float(np.linalg.norm(kp[0] - kp[1])) + 1e-6
        vis = cv2.resize(A[i], (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        fs = cp._fa_get(f)
        if not fs: print("%3d true %3.0f | none" % (i, Y[i])); i += 1; continue
        b = min(fs, key=lambda q: float(np.linalg.norm(q.kps.mean(0) - kp.mean(0))))
        e = float(np.linalg.norm(b.kps - kp, axis=1).mean()) / ed
        m = np.zeros(vis.shape, np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(np.round(b.landmark_2d_106).astype(np.int32)), 1)
        io = float((m.astype(bool) & vis).sum()) / max(1, float((m.astype(bool) | vis).sum()))
        tp = E.turn_pose(f, b)
        errs.append(e); ious.append(io)
        if tp: dy.append(abs(tp[0] - abs(Y[i])))
        print("%3d true %3.0f | kp_err %.2f iou %.2f | turn read %s" % (i, Y[i], e, io, "-" if tp is None else "%3.0f nod %3.0f tilt %3.0f" % tp), flush=True)
    i += 1
print("MEAN kp_err %.2f, iou %.2f, |turn read - true| %.1f deg; upright stats %s" % (np.mean(errs), np.mean(ious), np.mean(dy) if dy else -1, getattr(E, "UPRIGHT_STATS", {})))
