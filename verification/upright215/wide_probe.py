"""wide_probe.py CLIP...: per clip, the detector's faces: box width/height and the 5 points' turn in the picture; and what the 215
pack's _upright_refine does with those it looks at only for a wide box (5 points under 40 deg)"""
import sys, types, numpy as np, cv2
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, "/home/user/ClaudeCode/v11.2.215_Upright")
import logging; logging.disable(logging.CRITICAL)
import core_pipeline as cp
E = cp._E
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "landmark_2d_106"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
det = [m for m in fa.models.values() if getattr(m, "taskname", "") == "detection"][0]; det.det_thresh = 0.28
lm = {k: m for k, m in fa.models.items() if k != "detection"}
from insightface.app.common import Face
for clip in sys.argv[1:]:
    cap = cv2.VideoCapture(clip); i = 0; n = wl = wr = ly = 0; ratios = []
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % 5 == 0:
            bb, kk = det.detect(f, max_num=0, metric="default")
            for j in range(len(bb)):
                b = bb[j]; r = (b[2] - b[0]) / max(1.0, b[3] - b[1]); ratios.append(r); n += 1
                ro = E.face_roll(kk[j])
                if ro is not None and abs(ro) >= 40: ly += 1; continue
                if r >= 1.10:
                    wl += 1
                    fc = Face(bbox=b[:4], kps=kk[j], det_score=b[4])
                    wr += int(cp._upright_refine(f, fc, det, lm))
        i += 1
    ratios = np.array(ratios)
    print("%s: faces %d | box w/h median %.2f, max %.2f | lying by its 5 points %d | wide only %d, of them refined %d" % (
        clip.split("/")[-1], n, np.median(ratios), ratios.max(), ly, wl, wr), flush=True)
