"""warp_probe.py PACK CLIP strength: over the clip, how unevenly the 3D motion stretches the face: inside the face's box, the
spread of the local horizontal and vertical scale of the warp (max - min, in %) and the largest difference between them
(a face squeezed sideways). A face moved as one solid piece: 0 and 0."""
import sys, cv2, numpy as np
P, CLIP, ST = sys.argv[1:4]
sys.path.insert(0, P)
import depth3d as D
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection"]); fa.prepare(ctx_id=-1, det_size=(640, 640))
c = cv2.VideoCapture(CLIP); e = None; i = 0; spread = []; aniso = []
while True:
    ok, f = c.read()
    if not ok: break
    if e is None: e = D.Effect3D("depth", f.shape[1], f.shape[0], 30, ST)
    a = e.person_alpha(f)
    if i % 5 == 0:
        fs = fa.get(f)
        if fs:
            x0, y0, x1, y1 = fs[0].bbox.astype(int); mw, mh = (x1 - x0) // 10, (y1 - y0) // 10
            mx, my = e._maps(a, i)
            sx = np.gradient(mx, axis=1)[y0 + mh:y1 - mh, x0 + mw:x1 - mw]; sy = np.gradient(my, axis=0)[y0 + mh:y1 - mh, x0 + mw:x1 - mw]
            spread.append(100 * max(sx.max() - sx.min(), sy.max() - sy.min()) / float(np.median(sx)))
            aniso.append(100 * float(np.abs(sx - sy).max()) / float(np.median(sx)))
    i += 1
print("%-26s %s: uneven stretch over the face, worst frame %.1f %% (mean %.1f %%); sideways squeeze, worst %.1f %% (mean %.1f %%)" % (
    P.split("/")[-1], ST, max(spread), np.mean(spread), max(aniso), np.mean(aniso)))
