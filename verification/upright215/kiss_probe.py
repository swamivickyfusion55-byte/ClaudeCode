"""kiss_probe.py PACK CLIP [step=1]: on a make_kiss3d.py clip, every frame: the PACK's own detection (_fa_get) and its turn reading
(_turn_read on a per-face stand-in track, as the job does), matched to the true faces A / B. Prints per face: readings, the share of
frames in each turn band, the turn weight (how much of the replacement is painted by the turn rule) and how often it changes by
more than 0.25 from one frame to the next (the swap going on / off)."""
import sys, types, numpy as np, cv2
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
PACK, CLIP = sys.argv[1:3]; STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 1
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
g = np.load(CLIP[:-4] + "_gt.npz"); KP = g["kps"]; Y = g["yaw"]


class Tr:
    turn_yaw = None


trs = [Tr(), Tr()]
rows = {0: [], 1: []}
cap = cv2.VideoCapture(CLIP); i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % STEP == 0:
        fs = cp._fa_get(f) or []
        for k in (0, 1):
            kp = KP[i, k]; ed = float(np.linalg.norm(kp[0] - kp[1])) + 1e-6
            c = [q for q in fs if float(np.linalg.norm(q.kps.mean(0) - kp.mean(0))) < 1.5 * max(ed, 20)]
            if not c:
                rows[k].append((i, None, None, trs[k].turn_yaw)); continue
            b = min(c, key=lambda q: float(np.linalg.norm(q.kps.mean(0) - kp.mean(0))))
            b._turn_yaw = None
            cp._turn_read(f, b, trs[k])
            rows[k].append((i, getattr(b, "_turn_yaw", None), float(np.linalg.norm(b.kps - kp, axis=1).mean()) / ed, trs[k].turn_yaw))
    i += 1
for k, nm in ((0, "A (behind)"), (1, "B (front)")):
    r = rows[k]
    raw = np.array([x[1] for x in r if x[1] is not None], float)
    sm = [x[3] for x in r]
    w = np.array([float(E.turn_weight(s)) if s is not None else 1.0 for s in sm])
    det = sum(1 for x in r if x[1] is not None)
    flips = int((np.abs(np.diff(w)) > 0.25).sum()) if len(w) > 1 else 0
    print("%s: detected %d/%d frames | reading %s | raw >= 78: %d frames | smoothed >= 78: %d | weight mean %.2f, min %.2f, frames < 0.5: %d, "
          "frame-to-frame changes > 0.25: %d" % (nm, det, len(r), ("%.0f-%.0f (median %.0f)" % (raw.min(), raw.max(), np.median(raw))) if len(raw) else "-",
                                                 int((raw >= 78).sum()), sum(1 for s in sm if s is not None and s >= 78), w.mean(), w.min(), int((w < 0.5).sum()), flips))
    print("   true yaw %.0f-%.0f; per frame (frame:raw/smoothed/weight):" % (Y[:, k].min(), Y[:, k].max()),
          " ".join("%d:%s/%s/%.1f" % (x[0], "-" if x[1] is None else "%.0f" % x[1], "-" if x[3] is None else "%.0f" % x[3], ww)
                   for x, ww in zip(r, w) if x[0] % 3 == 0))
print("turn stats", dict(cp._TURN_STATS), "upright", getattr(E, "UPRIGHT_STATS", {}))
