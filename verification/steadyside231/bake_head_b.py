"""bake_head_b.py OUT_TEX.jpg: another identity for the second head: the frontal render is given a face of the public insightface sample photo (t1.jpg, not one
of the replacement photos of the bench) with the swap model, and the change is carried back onto the head's texture."""
import sys, numpy as np, cv2
sys.path.insert(0, "/home/user/ClaudeCode/verification/fastrestore")
from head3d import Head
import insightface; from insightface.app import FaceAnalysis
S = "/tmp/claude-0/s/646435861116/scratchpad"; W = H = 1400
h = Head("/tmp/claude-0/head3d/LeePerrySmith.glb", "/tmp/claude-0/head3d/Map-COL.jpg")
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640))
sw = insightface.model_zoo.get_model("/tmp/claude-0/swapmodel/inswapper_128.onnx", providers=["CPUExecutionProvider"])
bg = np.full((H, W, 3), 128, np.uint8); C, HP = (W / 2, H / 2), 1250
im, cov, idb = h.render(0, 0, 0, W, H, C, HP, bg); f0 = max(fa.get(im), key=lambda q: q.det_score)
src = [f for f in fa.get(cv2.imread(S + "/t1.jpg"))]
sims = [float(np.dot(f.normed_embedding, f0.normed_embedding)) for f in src]; order = np.argsort(sims); print("sample faces' likeness to the head:", np.round(sims, 2))
g = src[int(order[0])]; out = sw.get(im, f0, g, paste_back=True)
f1 = max(fa.get(out), key=lambda q: q.det_score); out = sw.get(out, f1, g, paste_back=True)
delta = cv2.GaussianBlur(out.astype(np.float32) - im.astype(np.float32), (0, 0), 1.0)
th, tw = h.tex.shape[:2]; sc = 1024.0 / max(th, tw); tw2, th2 = int(tw * sc), int(th * sc)
u, v, z, X = h._cam(np.eye(3), W, H, C, HP)
tid = np.full((th2, tw2), -1, np.int32); uv = np.stack([h.UV[:, 0] * tw2, (h.UV[:, 1] if len(sys.argv) < 3 else 1 - h.UV[:, 1]) * th2], 1)
for t, (a, b, c) in enumerate(h.F): cv2.fillConvexPoly(tid, np.round(uv[[a, b, c]]).astype(np.int32), int(t))
ys, xs = np.nonzero(tid >= 0); T = h.F[tid[ys, xs]]; p = np.stack([xs, ys], 1).astype(float)
a, b, c = uv[T[:, 0]], uv[T[:, 1]], uv[T[:, 2]]; d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]); d[np.abs(d) < 1e-9] = 1e-9
w1 = ((p[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1])) / d; w2 = ((b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (p[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
W3 = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1); W3 /= W3.sum(1, keepdims=True)
px = (u[T] * W3).sum(1).astype(np.float32); py = (v[T] * W3).sum(1).astype(np.float32); nz = (h.N[T][:, :, 2] * W3).sum(1)
mxy = np.zeros((2, th2, tw2), np.float32); mxy[0][ys, xs] = px; mxy[1][ys, xs] = py; col = cv2.remap(delta, mxy[0], mxy[1], cv2.INTER_LINEAR)[ys, xs]; wt = np.clip((nz - 0.10) / 0.35, 0, 1)[:, None]
D = np.zeros((th2, tw2, 3), np.float32); D[ys, xs] = col * wt * 1.25
tex = np.clip(h.tex.astype(np.float32) + cv2.resize(D, (tw, th)), 0, 255).astype(np.uint8); cv2.imwrite(sys.argv[1], tex, [cv2.IMWRITE_JPEG_QUALITY, 95])
h.tex = tex; im2, _, _ = h.render(0, 0, 0, W, H, C, HP, bg); f2 = max(fa.get(im2), key=lambda q: q.det_score)
print("baked head against the first head: %.2f, against the sample face: %.2f" % (np.dot(f2.normed_embedding, f0.normed_embedding), np.dot(f2.normed_embedding, g.normed_embedding)))
cv2.imwrite(sys.argv[1][:-4] + "_look.jpg", cv2.resize(np.hstack([im, out, im2]), None, fx=0.4, fy=0.4))
