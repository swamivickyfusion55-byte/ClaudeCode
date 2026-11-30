"""behind_probe.py PACK CLIP GT a-b: the PACK's _fa_get on frames a..b - every face's 5 points against the true ones of both people"""
import sys, types, numpy as np, cv2
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
PACK, CLIP, GT, RG = sys.argv[1:5]; a, b = map(int, RG.split("-")); sys.path.insert(0, PACK)
import logging; logging.disable(logging.CRITICAL)
import core_pipeline as cp
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition", "landmark_2d_106"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
for m in fa.models.values():
    if getattr(m, "taskname", "") == "detection": m.det_thresh = 0.28
cp._fa = fa
K = np.load(GT)["kps"]; cap = cv2.VideoCapture(CLIP); i = 0
while True:
    ok, f = cap.read()
    if not ok or i > b: break
    if i >= a:
        out = []
        for q in cp._fa_get(f) or []:
            e = [float(np.linalg.norm(q.kps - K[i, p], axis=1).mean()) for p in (0, 1)]
            out.append("score %.2f ctr(%.0f,%.0f) err to A %.0f px, to B %.0f px" % (q.det_score, *q.kps.mean(0), *e))
        print(i, "A true ctr(%.0f,%.0f)" % tuple(K[i, 0].mean(0)), " | ".join(out), flush=True)
    i += 1
