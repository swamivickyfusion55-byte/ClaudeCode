"""cost_probe.py PACK CLIP: detector passes (and their input size) per lying face in the PACK's _fa_get; time per _fa_get"""
import sys, types, time, numpy as np, cv2
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
PACK, CLIP = sys.argv[1:3]; sys.path.insert(0, PACK)
import logging; logging.disable(logging.CRITICAL)
import core_pipeline as cp
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition", "landmark_2d_106"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
calls = []
for m in fa.models.values():
    if getattr(m, "taskname", "") == "detection":
        m.det_thresh = 0.28; o = m.detect
        def wd(img, input_size=None, max_num=0, metric="default", _o=o):
            calls.append(input_size[0] if input_size else 640); return _o(img, input_size=input_size, max_num=max_num, metric=metric)
        m.detect = wd
cp._fa = fa
cap = cv2.VideoCapture(CLIP); i = 0; ts = []
while True:
    ok, f = cap.read()
    if not ok: break
    if i % 10 == 5:
        cp._fa_get(f)              # warm
        n0 = len(calls); t = time.time(); cp._fa_get(f); ts.append(time.time() - t)
    i += 1
print("per _fa_get: %.0f ms; detector passes at 640: %d, at 320: %d over %d frames" % (1000 * np.median(ts), calls.count(640) // 2, calls.count(320) // 2, len(ts)))
