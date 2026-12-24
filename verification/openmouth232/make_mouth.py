"""make_mouth.py OUT.mp4 [frames=120] [yaw=10] [light=1.0] [tongue=1] [open=1.0]: the public Lee Perry-Smith head (CC BY 3.0) opening and closing its mouth, NOTHING in it: dark cavity,
upper teeth, tongue. The jaw's points move down and back below the line between the lips; what opens between them is the cavity. Truth OUT_gt.npz: gap (opening, face heights), kps,
bar=B,G,R [angle=25]: an ice cream bar of that colour is held in it, coming from the side below. per frame masks at half size: a = the visible face, lip = the lower lip and chin, cav = the open mouth."""
import sys, os, math, subprocess, numpy as np, cv2
sys.path.insert(0, "/home/user/ClaudeCode/verification/fastrestore"); from head3d import Head
from insightface.app import FaceAnalysis
OUT = sys.argv[1]; KW = dict(a.split("=", 1) for a in sys.argv[2:]); N = int(KW.get("frames", 120)); YAW = float(KW.get("yaw", 10)); LT = float(KW.get("light", 1)); TG = float(KW.get("tongue", 1)); OP = float(KW.get("open", 1)); BAR = KW.get("bar"); BANG = float(KW.get("angle", 25)); W, H = 1280, 720
bg = cv2.GaussianBlur(cv2.resize(cv2.imread("/tmp/claude-0/s/646435861116/scratchpad/t1.jpg"), (W, H)), (0, 0), 18)
h = Head("/tmp/claude-0/head3d/LeePerrySmith.glb", "/tmp/claude-0/head3d/Map-COL.jpg"); P0 = h.P.copy(); hh = h.h
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_2d_106"], providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640))
C0, HP = (640, 400), 700; im, cov, idb = h.render(0, 0, 0, W, H, C0, HP, bg); f = max(fa.get(im), key=lambda q: q.det_score); D = 4 * hh; fo = HP * D / hh
def back(pt):
    a, b, c = h.F[int(idb[int(round(pt[1])), int(round(pt[0]))])]; o = np.array([0, 0, D]); d = np.array([(pt[0] - C0[0]) / fo, -(pt[1] - C0[1]) / fo, -1.0]); n = np.cross(P0[b] - P0[a], P0[c] - P0[a]); return o + float(np.dot(P0[a] - o, n) / np.dot(d, n)) * d
K3 = np.array([back(p) for p in f.kps]); l = f.landmark_2d_106; inner = l[[52, 61, 66, 62, 70, 69, 57, 60, 54]]; seam_y = float(np.median([back(p)[1] for p in l[[66, 62, 70, 69, 57, 60, 54]]])); mL, mR = K3[3], K3[4]; mx, hw = (mL[0] + mR[0]) / 2, abs(mR[0] - mL[0]) / 2; fh = K3[:2, 1].mean() - K3[3:, 1].mean()
seam_y = 0.5 * (mL[1] + mR[1])
x, y, z = P0[:, 0], P0[:, 1], P0[:, 2]; front = z > np.percentile(z, 60); chin = float(seam_y - 1.15 * fh)
inside = np.clip(1.0 - (np.abs(x - mx) / (hw * 1.02)) ** 2, 0, 1)                                    # 1 mid mouth .. 0 at the corners
s = np.clip((seam_y + 0.45 * fh * (1 - inside ** .5) - y) / (0.02 * fh + 0.9 * fh * (1 - inside ** .5)), 0, 1); w = s * s * (3 - 2 * s)
w = w * np.clip((y - (chin - 0.55 * fh)) / (0.5 * fh), 0, 1) * np.clip((z - np.percentile(z, 45)) / (0.12 * hh), 0, 1) * np.clip((1.9 * hw * 1.3 - np.abs(x - mx)) / (0.9 * hw), 0, 1)
V = w[h.F]; mid = np.abs(P0[h.F][:, :, 0].mean(1) - mx) < hw * 0.97; near = np.abs(P0[h.F][:, :, 1].mean(1) - seam_y) < 0.35 * fh; SPAN = mid & near & ((V.max(1) - V.min(1)) > 0.45)
LOW = (P0[h.F][:, :, 1].mean(1) < seam_y) & (P0[h.F][:, :, 1].mean(1) > chin) & (np.abs(P0[h.F][:, :, 0].mean(1) - mx) < hw * 1.1) & ~SPAN & (P0[h.F][:, :, 2].mean(1) > np.percentile(z, 70))
fm = np.zeros((H, W), np.uint8); top = l[:, 1].min() - .1 * np.ptp(l[:, 1]); o = l[:33]; cv2.fillConvexPoly(fm, cv2.convexHull(np.vstack([o, [[o[:, 0].min(), top], [o[:, 0].max(), top]]]).astype(np.int32)), 1); FT = np.zeros(len(h.F), bool); FT[np.unique(idb[(fm > 0) & (idb >= 0)])] = True
def frame(i):
    t = 0.5 - 0.5 * math.cos(2 * math.pi * max(0, i - 12) / 36.0) if not BAR else 0.72 + 0.08 * math.sin(i / 4.0); g = OP * 0.62 * t * (1 if i >= 12 or BAR else 0)                    # opens to 0.62 of eyes-to-mouth, twice a ~2.4 s
    h.P = P0.copy(); h.P[:, 1] -= w * g * fh; h.P[:, 2] -= w * g * fh * 0.28
    yw = YAW + 6 * math.sin(i / 17.0); pt = 3 * math.sin(i / 21.0); rl = 3 * math.sin(i / 25.0); c = (640 + 20 * math.sin(i / 19.0), 400); hp = 700
    r, cv_, idb = h.render(yw, pt, rl, W, H, c, hp, bg); cav = (idb >= 0) & SPAN[np.clip(idb, 0, None)] & (g > 0.02); cav = cv2.morphologyEx(cav.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    if cav.any():
        ys, xs = np.nonzero(cav); y0, y1 = ys.min(), ys.max(); d = np.zeros_like(r); yy = (np.arange(H) - y0) / max(1, y1 - y0); d[:] = (24, 16, 40)
        teeth = yy < 0.20; d[teeth] = (150, 165, 172)
        if TG:
            cx = xs.mean(); tw = 0.36 * (xs.max() - xs.min()); XX, YY = np.meshgrid(np.arange(W), yy); tm = ((XX - cx) / max(1, tw)) ** 2 + ((YY - 1.02) / 0.48) ** 2 < 1; d[tm] = (88, 84, 158)
        d = cv2.GaussianBlur(d, (0, 0), 1.6); a = cv2.GaussianBlur(cav.astype(np.float32), (3, 3), .8)[..., None]; r = (r * (1 - a) + d * a).astype(np.uint8)
    barm = np.zeros((H, W), np.uint8)
    if BAR and cav.any():
        col = np.float32([float(v) for v in BAR.split(",")]); ys, xs = np.nonzero(cav); c0 = np.float32([xs.mean(), ys.min() + 0.55 * (ys.max() - ys.min())]); th = math.radians(BANG); u_ = np.float32([math.cos(th), math.sin(th)]); half = 0.36 * (ys.max() - ys.min()); L = 210 + 6 * math.sin(i / 3.0)
        XX, YY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); al_ = (XX - c0[0]) * u_[0] + (YY - c0[1]) * u_[1]; ac = -(XX - c0[0]) * u_[1] + (YY - c0[1]) * u_[0]
        d_ = np.where(al_ < 0, np.hypot(al_, ac), np.where(al_ > L, np.hypot(al_ - L, ac), np.abs(ac))); barm = (d_ < half).astype(np.uint8); sh = 0.62 + 0.45 * np.clip(1 - ((ac + 0.35 * half) / half) ** 2, 0, 1); a = cv2.GaussianBlur(barm.astype(np.float32), (3, 3), .8)[..., None]
        r = (r * (1 - a) + np.clip(col * sh[..., None], 0, 255) * a).astype(np.uint8)
    im = np.clip(r.astype(np.float32) * LT + np.random.default_rng(i).normal(0, 2.5 if LT == 1 else 4.0, r.shape), 0, 255).astype(np.uint8); hf = lambda m: cv2.resize(m.astype(np.uint8) * 255, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    k = K3.copy(); k[3:, 1] -= 0.25 * g * fh; q = h.project(k, yw, pt, rl, W, H, c, hp); u = lambda T: (idb >= 0) & T[np.clip(idb, 0, None)]
    return im, g, q, hf(u(FT) | u(LOW) | cav), hf(u(LOW) & ~cav & (barm == 0)), hf(cav & (barm == 0)), hf(barm)
del fa
if __name__ == "__main__":
    import multiprocessing as mp; cv2.setNumThreads(1); tmp = OUT + ".avi"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H)); G = []
    with mp.get_context("fork").Pool(4) as pool:
        for r in pool.imap(frame, range(N), chunksize=2): vw.write(r[0]); G.append(r[1:])
    vw.release(); subprocess.run(["/tmp/claude-0/bin/ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-vf", "gblur=sigma=0.8", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", OUT], check=True); os.remove(tmp)
    np.savez_compressed(OUT[:-4] + "_gt.npz", gap=np.array([g[0] for g in G]), kps=np.array([g[1] for g in G])[:, None], a=np.array([g[2] for g in G])[:, None], lip=np.array([g[3] for g in G]), cav=np.array([g[4] for g in G]), bar=np.array([g[5] for g in G]), yaw=np.zeros((N, 1))); print("done", OUT)
