"""make_cover.py OUT.mp4 [frames=70] [yaw=10] [light=1] [kind=arm|hair|head|bar|none] [sweep=5] [rollsweep=3] [col=B,G,R] [seed=0]: the rendered head, turning a little, with something in FRONT of it that comes in,
stays and slides slowly, and leaves: an arm (skin coloured, shaded), a curtain of hair (dark strands), the back of another head. Truth OUT_gt.npz (half size): a = the visible
face, o = the thing in front, kps."""
import sys, os, math, subprocess, numpy as np, cv2
sys.path.insert(0, "/home/user/ClaudeCode/verification/fastrestore"); from head3d import Head
OUT = sys.argv[1]; KW = dict(a.split("=", 1) for a in sys.argv[2:]); N = int(KW.get("frames", 70)); YAW = float(KW.get("yaw", 10)); LT = float(KW.get("light", 1)); KIND = KW.get("kind", "arm"); COL = np.float32([float(v) for v in KW.get("col", "150,172,212").split(",")]); W, H = 1280, 720; S = "/tmp/claude-0/s/646435861116/scratchpad"
bg = cv2.GaussianBlur(cv2.resize(cv2.imread(S + "/t1.jpg"), (W, H)), (0, 0), 18)
if "plain" in KW: bg[:] = (96, 104, 92)        # SDOS-259: plain=1: nothing in the background a detector could take for a person
h = Head("/tmp/claude-0/head3d/LeePerrySmith.glb", "/tmp/claude-0/head3d/Map-COL.jpg"); C0, HP = (640, 400), 700
from insightface.app import FaceAnalysis
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_2d_106"], providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640))
im, cov, idb = h.render(0, 0, 0, W, H, C0, HP, bg); f = max(fa.get(im), key=lambda q: q.det_score); D = 4 * h.h; fo = HP * D / h.h
def back(pt):
    a, b, c = h.F[int(idb[int(round(pt[1])), int(round(pt[0]))])]; o = np.array([0, 0, D]); d = np.array([(pt[0] - C0[0]) / fo, -(pt[1] - C0[1]) / fo, -1.0]); n = np.cross(h.P[b] - h.P[a], h.P[c] - h.P[a]); return o + float(np.dot(h.P[a] - o, n) / np.dot(d, n)) * d
K3 = np.array([back(p) for p in f.kps]); l = f.landmark_2d_106; fm = np.zeros((H, W), np.uint8); o_ = l[:33]; top = l[:, 1].min() - .1 * np.ptp(l[:, 1]); cv2.fillConvexPoly(fm, cv2.convexHull(np.vstack([o_, [[o_[:, 0].min(), top], [o_[:, 0].max(), top]]]).astype(np.int32)), 1); FT = np.zeros(len(h.F), bool); FT[np.unique(idb[(fm > 0) & (idb >= 0)])] = True; del fa
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); rg = np.random.default_rng(5); tex = cv2.GaussianBlur(rg.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6) * 40; strand = cv2.GaussianBlur(rg.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=1.6, sigmaY=40) * 260
def frame(i):
    # v11.2.245: SWEEP turns the head properly. Every clip until now moved it +-5 deg, which is why no measurement here
    # could ever see what a rule that damps rotation costs on a head that really turns.
    _sw, _rs = float(KW.get("sweep", 5)), float(KW.get("rollsweep", 3))
    yw, pt, rl = YAW + _sw * math.sin(i / 16.0), 3 * math.sin(i / 21.0) + float(KW.get("pitch", 0)) * (0.5 - 0.5 * math.cos(2 * math.pi * i / float(KW.get("pper", 70)))), _rs * math.sin(i / 25.0) + float(KW.get("roll", 0)); _mv = float(KW.get("move", 0)); c = (640 + 14 * math.sin(i / 19.0) + _mv * math.sin(i / 8.0), 400 + 0.5 * _mv * math.sin(i / 5.5)); r, _, ib = h.render(yw, pt, rl, W, H, c, HP, bg); q = h.project(K3, yw, pt, rl, W, H, c, HP); face = (ib >= 0) & FT[np.clip(ib, 0, None)]
    s = np.clip((i - 8) / 14.0, 0, 1) * np.clip((N - 6 - i) / 12.0, 0, 1); s = s * s * (3 - 2 * s); m_ = q[3:].mean(0); e_ = q[:2].mean(0); fh = np.linalg.norm(m_ - e_); sl = 0.16 * fh * math.sin(i / 7.0)                       # comes in, slides to and fro
    if "per" in KW: s = 0.5 - 0.5 * math.cos(2 * math.pi * i / float(KW["per"]))             # SDOS-255: per=: the object crosses the face and leaves again every so many frames
    if KIND == "none": m = np.zeros((H, W), bool); col = np.zeros((H, W, 3), np.float32)
    elif KIND == "arm":                                                                                                    # lies across the cheek and the mouth's corner, from the lower right
        p0 = np.float32([m_[0] + 0.25 * fh + (1 - s) * 3.4 * fh, m_[1] - 0.15 * fh + sl]); u = np.float32([math.cos(.55), math.sin(.55)]); ha = 0.42 * fh * float(KW.get("big", 1)); al = (XX - p0[0]) * u[0] + (YY - p0[1]) * u[1]; ac = -(XX - p0[0]) * u[1] + (YY - p0[1]) * u[0]
        d = np.where(al < 0, np.hypot(al, ac), np.abs(ac)); m = d < ha; sh = 0.55 + 0.5 * np.sqrt(np.clip(1 - (d / ha) ** 2, 0, 1)); col = COL * sh[..., None] + np.roll(tex, (int(p0[1]), int(p0[0])), (0, 1))[..., None]
    elif KIND == "hair":                                                                                                 # a curtain over one side of the face, its edge uneven
        x0 = m_[0] + 0.30 * fh + (1 - s) * 2.6 * fh + sl + 10 * np.sin(YY / 37.0 + i / 9.0) + 5 * np.sin(YY / 11.0); m = (XX > x0) & (XX < x0 + 2.4 * fh) & (YY > e_[1] - 2.2 * fh) & (YY < m_[1] + 1.8 * fh); col = np.float32([28, 34, 48]) + np.clip(np.roll(strand, int(x0.mean()), 1), -18, 60)[..., None] * np.float32([.6, .8, 1.0])
    elif KIND == "bar":
        # v11.2.240: an ice-cream bar held at the mouth. Bright, hard-edged, with a stick and a highlight - what the
        # occlusion model confidently calls "not face". Calibrated against a real job: this cuts about 10% of the face,
        # against 9.9% measured on the user's own footage, where the skin-coloured smooth bar above cuts 43% and a dark
        # object 8%. The point of the clip is to reproduce a real occluder's strength, not merely to put something there.
        bx = m_[0] + (1 - s) * 2.8 * fh + sl
        by = m_[1] + 0.10 * fh
        bw, bh = float(KW.get("barw", 0.53)) * fh, float(KW.get("barh", 0.39)) * fh
        m = (np.abs(XX - bx) < bw / 2) & (np.abs(YY - by) < bh / 2)
        m |= (np.abs(XX - bx) < 0.08 * fh) & (YY > by) & (YY < by + 1.5 * fh)
        col = (np.float32([236, 240, 248])
               + 42.0 * np.clip(1 - np.abs(XX - bx + 0.22 * bw) / (0.26 * bw), 0, 1)[..., None]
               + np.roll(tex, (i * 2, i), (0, 1))[..., None] * 0.12)
    else:                                                                                                                # the back of somebody's head
        c1 = np.float32([m_[0] + 1.15 * fh + (1 - s) * 3.2 * fh + sl, m_[1] - 0.2 * fh]); d = np.hypot((XX - c1[0]) / (1.15 * fh), (YY - c1[1]) / (1.6 * fh)); m = d < 1; col = (np.float32([30, 38, 55]) + np.clip(np.roll(strand, int(c1[0]), 1), -18, 50)[..., None]) * (0.6 + 0.5 * np.sqrt(np.clip(1 - d * d, 0, 1)))[..., None]
    a = cv2.GaussianBlur(m.astype(np.float32), (3, 3), .8)[..., None]; r = r * (1 - a) + np.clip(col, 0, 255) * a; im = np.clip(r * LT + np.random.default_rng(i).normal(0, 2.5 if LT == 1 else 4, r.shape), 0, 255).astype(np.uint8); hf = lambda z: cv2.resize(z.astype(np.uint8) * 255, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    return im, q, hf(face & ~m), hf(m), (yw, pt, rl)
def lie(r):
    # SDOS-255: lie=1: the whole picture turned a quarter, as for somebody lying on their side (the truth with it)
    im, q, a, o, pose = r; im, a, o = (np.ascontiguousarray(np.rot90(x)) for x in (im, a, o)); q = np.stack([q[:, 1], W - 1 - q[:, 0]], 1)
    return im, q, a, o, pose
if __name__ == "__main__":
    import multiprocessing as mp; cv2.setNumThreads(1); tmp = OUT + ".avi"; LIE = KW.get("lie") == "1"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), 30, (H, W) if LIE else (W, H)); G = []
    with mp.get_context("fork").Pool(int(KW.get("procs", 2))) as pool:
        for r in pool.imap(frame, range(N), chunksize=2):
            r = lie(r) if LIE else r
            vw.write(r[0]); G.append(r[1:])
    vw.release(); subprocess.run(["/tmp/claude-0/bin/ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-vf", "gblur=sigma=0.8", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", OUT], check=True); os.remove(tmp)
    np.savez_compressed(OUT[:-4] + "_gt.npz", kps=np.array([g[0] for g in G])[:, None], a=np.array([g[1] for g in G])[:, None], o=np.array([g[2] for g in G]), yaw=np.zeros((N, 1)), pose=np.array([g[3] for g in G])); print("done", OUT)
