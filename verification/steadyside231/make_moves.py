"""make_moves.py MODE OUT.mp4 [frames=180] [k=v...]: test footage for faces in MOVING side view and in kisses, with a known pose on every frame.
The head is the public "Lee Perry-Smith" scan (CC BY 3.0, head3d.py); no user media. Two people: head B is the same scan re-shaped (wider, shorter, other nose
and jaw) with another skin tone, so the identity model tells them apart.
  swing   one head: looks at the camera (so the job learns who it is), turns to the side and then keeps moving between ylo and yhi degrees
  swing2  the same, with the second person standing beside it looking at the camera (the job has two people to tell apart)
  kiss    both look at the camera, turn to each other, kiss for about half of the clip pressing and sliding (B overlaps A by `over`), and part
Ground truth OUT_gt.npz: yaw, kps (true 5 points), vis, a (visible face masks, half resolution) per frame and head."""
import sys, os, math, subprocess
import numpy as np, cv2
sys.path.insert(0, "/home/user/ClaudeCode/verification/fastrestore")
from head3d import Head
from insightface.app import FaceAnalysis
MODE, OUT = sys.argv[1:3]
KW = dict(a.split("=", 1) for a in sys.argv[3:])
N = int(KW.get("frames", 180)); YLO = float(KW.get("ylo", 62)); YHI = float(KW.get("yhi", 86)); PER = float(KW.get("period", 34))
YK = float(KW.get("yaw", 76)); OVER = float(KW.get("over", 0.42)); W, H = 1280, 720
T1 = "/tmp/claude-0/s/646435861116/scratchpad/t1.jpg"
bg = cv2.GaussianBlur(cv2.resize(cv2.imread(T1), (W, H)), (0, 0), 18)
GLB, TEX = "/tmp/claude-0/head3d/LeePerrySmith.glb", "/tmp/claude-0/head3d/Map-COL.jpg"
A = Head(GLB, TEX); B = Head(GLB, "/tmp/claude-0/s/646435861116/scratchpad/mv/texB.jpg")       # bake_head_b.py
P = B.P.copy(); hh = B.h; x, y, z = P[:, 0] / hh, P[:, 1] / hh, P[:, 2] / hh
P[:, 0] *= 1.0 + 0.16 * np.exp(-((y + 0.12) / 0.16) ** 2)                       # a wide jaw
P[:, 2] -= hh * 0.035 * np.exp(-(x / 0.05) ** 2 - ((y + 0.02) / 0.06) ** 2) * (z > 0.2)     # a flatter nose
P[:, 2] += hh * 0.03 * np.exp(-(x / 0.10) ** 2 - ((y + 0.26) / 0.05) ** 2) * (z > 0.1)      # a stronger chin
P[:, 1] = np.where(y > 0.05, hh * (0.05 + (y - 0.05) * 0.90), P[:, 1])          # eyes / brows lower
B.P = P
hsv = cv2.cvtColor(B.tex, cv2.COLOR_BGR2HSV).astype(np.float32); hsv[..., 1] = np.clip(hsv[..., 1] * 1.10, 0, 255); hsv[..., 2] *= 0.86
B.tex = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640))
C0, HP = (640, 400), 640
def prep(h):
    im, cov, idb = h.render(0, 0, 0, W, H, C0, HP, bg); f = max(fa.get(im), key=lambda q: q.det_score)
    D = 4.0 * h.h; fo = HP * D / h.h
    def back(pt):
        a, b, c = h.F[int(idb[int(round(pt[1])), int(round(pt[0]))])]
        o = np.array([0, 0, D]); d = np.array([(pt[0] - C0[0]) / fo, -(pt[1] - C0[1]) / fo, -1.0]); n = np.cross(h.P[b] - h.P[a], h.P[c] - h.P[a])
        return o + float(np.dot(h.P[a] - o, n) / np.dot(d, n)) * d
    k3 = np.array([back(p) for p in f.kps]); l = f.landmark_2d_106
    top = float(l[:, 1].min()) - 0.10 * float(np.ptp(l[:, 1])); o = l[:33]
    hull = cv2.convexHull(np.vstack([o, [[o[:, 0].min(), top], [o[:, 0].max(), top]]]).astype(np.float32))
    fm = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(fm, hull.astype(np.int32), 1)
    ft = np.zeros(len(h.F), bool); ft[np.unique(idb[(fm > 0) & (idb >= 0)])] = True
    return f, k3, ft, float(((fm > 0) & (idb >= 0)).sum()), im
fA, KA, FA_, aA, iA = prep(A); fB, KB, FB_, aB, iB = prep(B)
print("identity likeness of the two heads (frontal): %.2f" % float(np.dot(fA.normed_embedding, fB.normed_embedding)), flush=True)
cv2.imwrite(OUT[:-4] + "_refA.jpg", iA); cv2.imwrite(OUT[:-4] + "_refB.jpg", iB)
if KW.get("only") == "refs": sys.exit(0)
RIGHT = 1.0 if (lambda q: q[2, 0] > (q[0, 0] + q[1, 0]) / 2)(A.project(KA, 40, 0, 0, W, H, C0, HP)) else -1.0
sm = lambda t: 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, t)))
def frame(i):
    heads = []                                            # (head, k3, face tris, area0, yaw, pitch, roll, centre, height)
    if MODE.startswith("swing"):
        s = sm((i - 22) / 18.0); mid, amp = (YLO + YHI) / 2, (YHI - YLO) / 2
        ya = s * (mid + amp * math.sin(2 * math.pi * (i - 40) / PER)) if i > 22 else 0.0
        hp = 560; ca = (520 + 40 * math.sin(i / 21.0), 400 + 10 * math.cos(i / 17.0))
        if MODE == "swing2":
            hp = 430; ca = (400 + 34 * math.sin(i / 21.0), 390 + 9 * math.cos(i / 17.0))
            heads.append((B, KB, FB_, aB, 12 * math.sin(i / 30.0), 2 * math.sin(i / 19.0), 2.0, (930, 380), 430))
        heads.append((A, KA, FA_, aA, RIGHT * ya, 5 * math.sin(i / 13.0), 4 * math.sin(i / 23.0), ca, hp))
    else:
        t_in, t_k0, t_k1, t_out = 20, 58, int(N * 0.78), int(N * 0.78) + 24
        tn = sm((i - t_in) / (t_k0 - t_in)); s = tn if i < t_k1 else 1.0 - sm((i - t_k1) / (t_out - t_k1)); HK = 460.0
        yA = tn * (YK + 8 * math.sin(i / 9.0)); yB = tn * (YK + 7 * math.sin(i / 8.0 + 1.3))
        sep = HK * (0.98 - (0.98 - OVER) * s + 0.030 * s * math.sin(i / 4.5)); dy = 14 * s * math.sin(i / 7.0)
        cx, cy = 640 + 16 * math.sin(i / 25.0), 390
        heads.append((A, KA, FA_, aA, RIGHT * yA, 5 * math.sin(i / 12.0), 13 * s + 4 * s * math.sin(i / 10.0), (cx - sep / 2, cy + dy), HK))
        heads.append((B, KB, FB_, aB, -RIGHT * yB, 4 * math.sin(i / 11.0), -13 * s + 4 * s * math.sin(i / 9.0 + 1), (cx + sep / 2, cy - dy), HK * 1.05))
    im = bg.astype(np.float32); cov = []; vis = []
    for h, k3, ft, a0, yw, pt, rl, c, hp in heads:
        r, cv_, idb = h.render(yw, pt, rl, W, H, c, hp, bg)
        al = cv2.GaussianBlur(cv_.astype(np.float32), (3, 3), 0.7)[..., None]; im = im * (1 - al) + r.astype(np.float32) * al
        for q in range(len(vis)): vis[q] = vis[q] & ~cv_
        vis.append((idb >= 0) & ft[np.clip(idb, 0, None)])
    im = np.clip(im + np.random.default_rng(1000 + i).integers(-3, 4, im.shape), 0, 255).astype(np.uint8)
    if MODE == "swing2": heads, vis = heads[::-1], vis[::-1]            # A is always index 0
    return im, dict(yaw=[abs(q[4]) for q in heads], kps=[q[0].project(q[1], q[4], q[5], q[6], W, H, q[7], q[8]) for q in heads],
                    vis=[float(v.sum()) / q[3] * (HP / q[8]) ** 2 for v, q in zip(vis, heads)],
                    a=[cv2.resize(v.astype(np.uint8) * 255, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for v in vis])
del fa
import multiprocessing as mp
tmp = OUT + ".avi"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H)); G = {k: [] for k in ("yaw", "kps", "vis", "a")}
cv2.setNumThreads(1)
with mp.get_context("fork").Pool(int(KW.get("procs", 4))) as pool:
    for im, g in pool.imap(frame, range(N), chunksize=2):
        vw.write(im)
        for k in G: G[k].append(g[k])
vw.release(); FF = "/tmp/claude-0/bin/ffmpeg"
# phone quality: noise, blur, lossy H.264
subprocess.run([FF, "-y", "-loglevel", "error", "-i", tmp, "-vf", "noise=alls=8:allf=t,gblur=sigma=0.9", "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p", OUT], check=True)
os.remove(tmp); np.savez_compressed(OUT[:-4] + "_gt.npz", **{k: np.array(v) for k, v in G.items()})
print("done", OUT, "yaw A %.0f-%.0f" % (min(q[0] for q in G["yaw"][60:]), max(q[0] for q in G["yaw"])), "visible A %.2f-%.2f" % (min(v[0] for v in G["vis"]), max(v[0] for v in G["vis"])))
