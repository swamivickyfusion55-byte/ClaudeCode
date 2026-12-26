"""clipcut.py PACK CLIP: how much of the face the occlusion model cuts on each frame of a clip, as the pipeline measures it.

Used to check a test clip reproduces a real job's occluder strength before trusting any measurement made on it."""
import sys, os, cv2, numpy as np
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E
assert E.occ_net_load(os.path.join(os.environ["PHOENIX_MODEL_DIR"], "xseg_2.onnx")), E._OCCNET.get("error")
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", root=os.environ["PHOENIX_MODEL_DIR"], providers=["CPUExecutionProvider"],
                  allowed_modules=["detection", "landmark_2d_106"])
fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.28)
cap = cv2.VideoCapture(sys.argv[2]); V = []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    g = fa.get(fr)
    if not g or getattr(g[0], "landmark_2d_106", None) is None:
        continue
    f = g[0]; M = E.estimate_norm(f.kps, 128)
    if M is None:
        continue
    pa = E._landmarks_to_aligned(np.asarray(f.landmark_2d_106, np.float32), M, 128)
    hull = np.zeros((128, 128), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.round(pa).astype(np.int32)), 1)
    e = int(round(0.06 * 128)) | 1
    ins = cv2.erode(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))) > 0
    crop = cv2.warpAffine(fr, M, (128, 128), borderMode=cv2.BORDER_REPLICATE)
    r = cv2.resize(E.occ_net_raw(crop, cache=False), (128, 128), interpolation=cv2.INTER_LINEAR)
    V.append(100.0 * float((r[ins] < 0.5).mean()))
cap.release()
V = np.array(V)
cutf = V[V > 1.0]
print("%s: %d frames | the model cuts on %d of them | mean over those %.1f%% | worst %.1f%%"
      % (os.path.basename(sys.argv[2]), len(V), len(cutf), cutf.mean() if len(cutf) else 0.0, V.max()))
print("   (a real job: cut on 1078 of 1935 face-frames, 56%%, mean 9.9%% of the face crop)")
