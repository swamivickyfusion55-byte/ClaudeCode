"""cutprobe.py PACK CLIP: how much of the face crop the occlusion model cuts for different things held over the mouth.

Takes one frame, pastes a shape over the mouth, aligns the crop as the pipeline does, and asks the model. The target is a
real job's figure: about 10% of the crop cut. Nothing is a model of the user's footage; these are the shapes a test clip
could use."""
import sys, os, cv2, numpy as np
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
os.environ.setdefault("PHOENIX_MODEL_DIR", os.environ.get("PHOENIX_MODEL_DIR", "."))
import swap_engine as E
assert E.occ_net_load(os.path.join(os.environ["PHOENIX_MODEL_DIR"], "xseg_2.onnx")), E._OCCNET.get("error")
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", root=os.environ["PHOENIX_MODEL_DIR"], providers=["CPUExecutionProvider"],
                  allowed_modules=["detection", "landmark_2d_106"])
fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.28)
cap = cv2.VideoCapture(sys.argv[2]); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, fr = cap.read(); cap.release()
g = fa.get(fr); assert g, "no face"
f = g[0]; l = np.asarray(f.landmark_2d_106, np.float32)
mouth = l[52:72].mean(0); fh = float(np.linalg.norm(l[:2].mean(0) - l[52:72].mean(0))) or 40.0
rng = np.random.default_rng(3)

def shapes(img):
    H, W = img.shape[:2]
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    out = {}
    # skin-coloured smooth bar, as the current test clips draw it
    d = np.abs((X - mouth[0]) * np.cos(.5) + (Y - mouth[1]) * np.sin(.5))
    m = d < 0.45 * fh
    c = np.float32([150, 175, 205]) * (0.6 + 0.5 * np.sqrt(np.clip(1 - (d / (0.45 * fh)) ** 2, 0, 1)))[..., None]
    out["skin-coloured smooth bar (today's test)"] = (m, c)
    # an ice-cream bar: bright, hard edges, a stick, a highlight
    bw, bh = 0.85 * fh, 0.62 * fh
    m2 = (np.abs(X - mouth[0]) < bw / 2) & (np.abs(Y - (mouth[1] + 0.1 * fh)) < bh / 2)
    m2 |= (np.abs(X - mouth[0]) < 0.08 * fh) & (Y > mouth[1] + 0.1 * fh) & (Y < mouth[1] + 1.4 * fh)
    base = np.float32([235, 240, 248]) + rng.normal(0, 6, (H, W, 1))
    base = base + 40 * np.clip(1 - np.abs(X - mouth[0] + 0.2 * bw) / (0.25 * bw), 0, 1)[..., None]
    out["ice-cream bar (bright, hard edges, stick)"] = (m2, base)
    # a hand: skin coloured but with finger gaps and hard edges
    m3 = np.zeros((H, W), bool)
    for k in range(4):
        cx = mouth[0] - 0.6 * fh + k * 0.34 * fh
        m3 |= (np.abs(X - cx) < 0.13 * fh) & (np.abs(Y - (mouth[1] + 0.05 * fh)) < 0.75 * fh)
    c3 = np.float32([140, 165, 200]) + rng.normal(0, 4, (H, W, 1))
    out["a hand, fingers apart (skin, hard edges)"] = (m3, c3)
    # a dark object
    out["a dark object (a phone, a mug)"] = (m2.copy(), np.float32([40, 42, 48]) + rng.normal(0, 5, (H, W, 1)))
    return out

M = E.estimate_norm(f.kps, 128)
# the pipeline only cuts INSIDE the face's own landmark outline, eroded - so that is what to measure
pa = E._landmarks_to_aligned(l, M, 128)
hull = np.zeros((128, 128), np.uint8)
cv2.fillConvexPoly(hull, cv2.convexHull(np.round(pa).astype(np.int32)), 1)
e = int(round(0.06 * 128)) | 1
inside = cv2.erode(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))) > 0

def cut(img):
    crop = cv2.warpAffine(np.clip(img, 0, 255).astype(np.uint8), M, (128, 128), borderMode=cv2.BORDER_REPLICATE)
    r = cv2.resize(E.occ_net_raw(crop, cache=False), (128, 128), interpolation=cv2.INTER_LINEAR)
    return 100.0 * float((r[inside] < 0.5).mean())

print("%-45s %s" % ("what is held over the mouth", "share of the FACE ITSELF the model cuts"))
print("%-45s %.1f%%" % ("nothing (the face as filmed)", cut(fr.astype(np.float32))))
for name, (m, c) in shapes(fr).items():
    img = fr.astype(np.float32).copy()
    a = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.8)[..., None]
    img = img * (1 - a) + np.clip(c, 0, 255) * a
    print("%-45s %.1f%%" % (name, cut(img)))
