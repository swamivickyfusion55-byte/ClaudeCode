"""make_room.py OUT.mp4 PHOTO PACK: a synthetic room (ray cast: checker floor, ceiling, two side walls, a back wall with two
pictures, two boxes at different distances) seen by a camera drifting slowly sideways, with two people cut out of PHOTO (the
3D effect's own person mask, PACK's depth3d.py) walking across at a known distance. Writes OUT.mp4 and OUT_gt.npz: per frame
the true depth z (1/4 resolution) and the people's mask. For testing the 3D effect's scene depth; synthetic, no user footage."""
import sys, os, math, numpy as np, cv2
OUT, PHOTO, PACK = sys.argv[1], sys.argv[2], sys.argv[3]
STATIC = len(sys.argv) > 4 and sys.argv[4] in ("static", "still")
STILL = len(sys.argv) > 4 and sys.argv[4] == "still"       # a still camera too (only the 3D effect moves things)      # the people stand still (the common case: what is behind them is never seen)
sys.path.insert(0, PACK)
import depth3d as D3
W, H, FPS, N = 1280, 720, 30, 120
f = 0.9 * W
rng = np.random.default_rng(7)
noise = cv2.GaussianBlur(rng.integers(0, 18, (512, 512)).astype(np.float32), (0, 0), 1.2)


def tex(u, v, base, scale=40.0):
    u = np.clip(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    v = np.clip(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    n = noise[(np.floor(v * scale).astype(np.int64) % 512), (np.floor(u * scale).astype(np.int64) % 512)]
    return np.clip(np.asarray(base, np.float32) + (n[..., None] - 9.0), 0, 255)


BOXES = [((-1.6, -1.0, 3.2), (-0.6, -0.2, 4.0), (170, 90, 60)),      # near left
         ((1.0, -1.0, 5.5), (2.0, 0.4, 6.5), (60, 140, 40))]          # farther right
PICS = [(-1.2, 0.2, -0.3, 1.0, (40, 40, 200)), (0.4, 0.1, 1.5, 0.9, (200, 160, 40))]


def render(cx):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy, dz = (xx - W / 2) / f, -(yy - H / 2) / f, np.ones_like(xx)
    ox, oy, oz = cx, 0.0, 0.0
    T = np.full((H, W), np.inf, np.float32); C = np.zeros((H, W, 3), np.float32)

    def hit(t, col):
        m = np.isfinite(t) & (t > 1e-3) & (t < T)
        T[m] = t[m]; C[m] = col[m]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-1.0 - oy) / dy; px, pz = ox + t * dx, oz + t * dz                                  # floor
        chk = (np.floor(np.nan_to_num(px)) + np.floor(np.nan_to_num(pz))) % 2
        hit(t, np.where(chk[..., None] > 0, tex(px, pz, (185, 175, 170)), tex(px, pz, (70, 80, 90))))
        t = (1.6 - oy) / dy; hit(t, tex(ox + t * dx, oz + t * dz, (205, 210, 210)))             # ceiling
        for wx, base in ((-2.4, (190, 150, 120)), (2.4, (120, 160, 190))):                     # side walls
            t = (wx - ox) / dx; hit(t, tex(oz + t * dz, oy + t * dy, base))
        t = (9.0 - oz) / dz; bx, by = ox + t * dx, oy + t * dy                                  # back wall
        col = tex(bx, by, (160, 185, 180))
        for x0, y0, x1, y1, c in PICS:
            m = (bx > x0) & (bx < x1) & (by > y0) & (by < y1)
            col[m] = tex(bx[m] * 3, by[m] * 3, c, 20.0)
        hit(t, col)
        for (x0, y0, z0), (x1, y1, z1), c in BOXES:                                             # boxes (slab test)
            tx0, tx1 = (x0 - ox) / dx, (x1 - ox) / dx; ty0, ty1 = (y0 - oy) / dy, (y1 - oy) / dy; tz0, tz1 = (z0 - oz) / dz, (z1 - oz) / dz
            tn = np.maximum.reduce([np.minimum(tx0, tx1), np.minimum(ty0, ty1), np.minimum(tz0, tz1)])
            tf = np.minimum.reduce([np.maximum(tx0, tx1), np.maximum(ty0, ty1), np.maximum(tz0, tz1)])
            tt = np.where((tn < tf) & (tn > 0), tn, np.inf)
            sh = np.where(np.isclose(tn, np.minimum(tz0, tz1)), 1.0, np.where(np.isclose(tn, np.minimum(ty0, ty1)), 1.25, 0.75))
            hit(tt, tex(ox + tt * dx + oz + tt * dz, oy + tt * dy, c) * sh[..., None])
    return np.clip(C, 0, 255).astype(np.uint8), T * dz


src = cv2.imread(PHOTO)
crop = src[215:640, 330:930].copy()                     # two of the photo's people (chest up)
eff = D3.Effect3D("look", crop.shape[1], crop.shape[0], FPS)
a = eff.person_alpha(crop)
a = cv2.GaussianBlur(np.clip((a - 0.3) / 0.4, 0.0, 1.0), (0, 0), 1.0)
hh0, ww0 = a.shape
yy0, xx0 = np.mgrid[0:hh0, 0:ww0].astype(np.float32)
a *= np.clip(np.minimum.reduce([xx0 / 60.0, (ww0 - 1 - xx0) / 60.0, yy0 / 40.0]), 0.0, 1.0)   # (no hard crop edges at the sides / top)
s = 0.62 * H / crop.shape[0]
ph, pa = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.resize(a, None, fx=s, fy=s)
hh, ww = ph.shape[:2]
zp = 2.6
vw = cv2.VideoWriter(OUT[:-4] + "_raw.avi", cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
vc = cv2.VideoWriter(OUT[:-4] + "_clean_raw.avi", cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))      # the same room without the people
vf = cv2.VideoWriter(OUT[:-4] + "_fg.avi", cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))            # the people's own colours (the true foreground)
va = cv2.VideoWriter(OUT[:-4] + "_alpha.avi", cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))         # and their true alpha
Z, M = [], []
for i in range(N):
    cx = 0.0 if STILL else 0.25 * math.sin(2 * math.pi * i / N)          # the camera drifts sideways (real parallax in the clip)
    img, z = render(cx)
    vc.write(img)
    x_world = 0.15 if STATIC else -1.0 + 2.0 * i / (N - 1)                  # the people walk from left to right (or stand still)
    u0 = int(W / 2 + f * (x_world - cx) / zp - ww / 2); v0 = H - hh
    x0, x1 = max(0, u0), min(W, u0 + ww)
    m = np.zeros((H, W), np.uint8)
    fgi = np.zeros((H, W, 3), np.uint8); ali = np.zeros((H, W, 3), np.uint8)
    if x1 > x0:
        fgi[v0:v0 + hh, x0:x1] = ph[:, x0 - u0:x1 - u0]; ali[v0:v0 + hh, x0:x1] = (pa[:, x0 - u0:x1 - u0][..., None] * 255).astype(np.uint8)
        sub = pa[:, x0 - u0:x1 - u0][..., None]
        img[v0:v0 + hh, x0:x1] = (img[v0:v0 + hh, x0:x1] * (1 - sub) + ph[:, x0 - u0:x1 - u0] * sub).astype(np.uint8)
        zz = z[v0:v0 + hh, x0:x1]; zz[sub[..., 0] > 0.5] = zp
        m[v0:v0 + hh, x0:x1] = sub[..., 0] > 0.5
    vw.write(img); vf.write(fgi); va.write(ali)
    Z.append(cv2.resize(z, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST))
    M.append(cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST))
vw.release(); vc.release(); vf.release(); va.release()
os.system("ffmpeg -v error -y -i %s -c:v libx264 -crf 12 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 %s" % (OUT[:-4] + "_clean_raw.avi", OUT[:-4] + "_clean.mp4"))
os.remove(OUT[:-4] + "_clean_raw.avi")
os.system("ffmpeg -v error -y -i %s -c:v libx264 -crf 16 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 %s" % (OUT[:-4] + "_raw.avi", OUT))
os.remove(OUT[:-4] + "_raw.avi")
np.savez_compressed(OUT[:-4] + "_gt.npz", z=np.array(Z, np.float32), people=np.array(M, np.uint8))
print("wrote", OUT, N, "frames")
