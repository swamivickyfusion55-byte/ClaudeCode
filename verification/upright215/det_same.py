"""det_same.py PACK CLIP OUT.npz: the PACK's _fa_get on every 3rd frame - kps, 106 points, scores - saved; and UPRIGHT stats"""
import sys, types, numpy as np, cv2
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
PACK, CLIP, OUT = sys.argv[1:4]; sys.path.insert(0, PACK)
import logging; logging.disable(logging.CRITICAL)
import core_pipeline as cp
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition", "landmark_2d_106", "genderage"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
for m in fa.models.values():
    if getattr(m, "taskname", "") == "detection": m.det_thresh = 0.28
cp._fa = fa
cap = cv2.VideoCapture(CLIP); i = 0; rec = []
while True:
    ok, f = cap.read()
    if not ok: break
    if i % 3 == 0:
        for q in cp._fa_get(f) or []:
            rec.append(np.concatenate([[i], np.asarray(q.bbox).ravel(), np.asarray(q.kps).ravel(), np.asarray(q.landmark_2d_106).ravel()]))
    i += 1
np.save(OUT, np.array(rec)); print("faces", len(rec), "upright", getattr(cp._E, "UPRIGHT_STATS", None))
