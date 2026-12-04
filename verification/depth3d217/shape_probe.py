"""shape_probe.py SRC OUT...: how much each output changes the SHAPE of the face, frame by frame: the face's own proportions
(eye distance / eyes-to-mouth height, from the detector's 5 points) in the output against the same frame of the input. A face
that keeps its shape moving with the sway keeps the ratio at 1.00; a face squeezed and stretched moves it."""
import sys, numpy as np, cv2
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection"])
fa.prepare(ctx_id=-1, det_size=(640, 640))
def shape(f):
    fs = fa.get(f)
    if not fs: return None
    k = max(fs, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1])).kps
    w = np.linalg.norm(k[1] - k[0]); h = np.linalg.norm((k[3] + k[4]) / 2 - (k[0] + k[1]) / 2)
    return w / max(h, 1e-6)
def frames(p, step=3):
    c = cv2.VideoCapture(p); i = 0; out = []
    while True:
        ok, f = c.read()
        if not ok: break
        if i % step == 0: out.append(f)
        i += 1
    return out
src = frames(sys.argv[1]); base = [shape(f) for f in src]
for p in sys.argv[2:]:
    r = []
    for b, f in zip(base, frames(p)):
        s = shape(f)
        if b and s: r.append(s / b)
    r = np.array(r)
    print("%-28s face width/height against the input: mean %.3f, min %.3f, max %.3f, swing (max-min) %.3f" % (p.split("/")[-1], r.mean(), r.min(), r.max(), r.max() - r.min()))
