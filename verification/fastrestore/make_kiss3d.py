"""v11.2.215 (SDOS-215): two heads kissing in profile, as test footage with a known pose for each face on every frame (head3d.py: the
public "Lee Perry-Smith" head scan, CC BY 3.0; no user media). Head A (left, facing right) and head B (right, facing left, nearer the
camera and drawn over A where they meet) come together, kiss - pressing, the heads tilted opposite ways, turning a little on and
off the camera - and part. The second head is shaded warmer and darker so the two can be told apart in the picture.
usage: make_kiss3d.py OUT.mp4 [yaw=74] [yawamp=7] [tilt=14] [offa=0] [frames=150] [deg=1] [only=i,j: a look at these frames]
Ground truth OUT_gt.npz: per frame and face (0 = A, 1 = B): yaw (deg, as turned from the camera), roll, the true 5 points, 'vis'
the share of that face visible (against its frontal view), 'a' its visible face mask (half resolution)."""
import sys, os, math, subprocess
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head3d import Head, rot
from insightface.app import FaceAnalysis

OUT = sys.argv[1]
KW = dict(a.split("=", 1) for a in sys.argv[2:])
YAW = float(KW.get("yaw", 74)); YAMP = float(KW.get("yawamp", 7)); TILT = float(KW.get("tilt", 14)); N = int(KW.get("frames", 150))
OFFA = float(KW.get("offa", 0))           # added to head A's turn (the scan is not symmetric: the same turn shows more of the back one way)
ONLY = [int(x) for x in KW["only"].split(",")] if "only" in KW else None   # render only these frames (a look)
W, H = 1280, 720
h = Head("/tmp/claude-0/head3d/LeePerrySmith.glb", "/tmp/claude-0/head3d/Map-COL.jpg")
t1 = cv2.imread("/usr/local/lib/python3.11/dist-packages/insightface/data/images/t1.jpg")
bg = cv2.GaussianBlur(cv2.resize(t1, (W, H)), (0, 0), 18)
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_2d_106"], providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640))

C0, HP = (640, 420), 760
im0, cov0, id0 = h.render(0, 0, 0, W, H, C0, HP, bg)
f0 = max(fa.get(im0), key=lambda q: q.det_score)
P0 = h.P @ rot(0, 0, 0).T
D = 4.0 * h.h; fo = HP * D / h.h


def backproject(pt):
    x, y = int(round(pt[0])), int(round(pt[1]))
    a, b, c = h.F[int(id0[y, x])]
    o = np.array([0, 0, D]); dvec = np.array([(pt[0] - C0[0]) / fo, -(pt[1] - C0[1]) / fo, -1.0])
    A_, B_, C_ = P0[a], P0[b], P0[c]
    n = np.cross(B_ - A_, C_ - A_)
    return o + float(np.dot(A_ - o, n) / np.dot(dvec, n)) * dvec


KP3 = np.array([backproject(p) for p in f0.kps])
outline = cv2.convexHull(f0.landmark_2d_106[:33].astype(np.float32)).reshape(-1, 2)
top = float(f0.landmark_2d_106[:, 1].min()) - 0.10 * float(np.ptp(f0.landmark_2d_106[:, 1]))
hull = cv2.convexHull(np.vstack([outline, [[outline[:, 0].min(), top], [outline[:, 0].max(), top]]]).astype(np.float32))
fm = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(fm, hull.astype(np.int32), 1)
FACE_T = np.zeros(len(h.F), bool); FACE_T[np.unique(id0[(fm > 0) & (id0 >= 0)])] = True
area0 = float(((fm > 0) & (id0 >= 0)).sum())

# which yaw sign turns the nose to the picture's right
kp_t = h.project(KP3, 40, 0, 0, W, H, C0, HP)
RIGHT = 1.0 if kp_t[2, 0] > (kp_t[0, 0] + kp_t[1, 0]) / 2 else -1.0

HPK = 470.0                          # head height (px) in the kiss shot
rng = np.random.default_rng(29)
tmp = OUT + ".avi"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
G = {k: [] for k in ("yaw", "roll", "kps", "vis", "a", "sep")}
n_in = int(N * 0.22); n_out = int(N * 0.20)
warm = np.array([0.80, 0.88, 1.08], np.float32)           # BGR gain: head B warmer and darker
for i in range(N):
    if i < n_in:
        s = 0.5 - 0.5 * math.cos(math.pi * i / n_in)
    elif i >= N - n_out:
        s = 0.5 + 0.5 * math.cos(math.pi * (i - (N - n_out)) / max(1, n_out - 1))
    else:
        s = 1.0
    # separation of the two head centres: apart 0.95 head heights, kissing 0.47 (lips pressed), breathing a little while in contact
    sep = HPK * (0.95 - 0.48 * s + 0.025 * s * math.sin(i / 5.0))
    if ONLY is not None and i not in ONLY:
        continue
    yA = YAW + OFFA + YAMP * math.sin(i / 11.0)
    yB = YAW + YAMP * math.sin(i / 13.0 + 1.9)
    rA = TILT * s + 3.0 * math.sin(i / 19.0)
    rB = -TILT * s + 3.0 * math.sin(i / 17.0 + 0.4)
    pA = 4.0 * math.sin(i / 15.0); pB = -3.0 + 4.0 * math.sin(i / 14.0 + 1.0)
    cx = 640 + 20 * math.sin(i / 31.0); cy = 400 + 8 * math.cos(i / 27.0)
    cA = (cx - sep / 2, cy + 6); cB = (cx + sep / 2, cy)
    hA, hB = HPK, HPK * 1.06
    imA, covA, idA = h.render(RIGHT * yA, pA, rA, W, H, cA, hA, bg)
    imB, covB, idB = h.render(-RIGHT * yB, pB, rB, W, H, cB, hB, bg)
    imB = np.clip(imB.astype(np.float32) * warm, 0, 255).astype(np.uint8)
    aB = cv2.GaussianBlur(covB.astype(np.float32), (3, 3), 0.7)[..., None]
    im = (imA.astype(np.float32) * (1 - aB) + imB.astype(np.float32) * aB)
    im = np.clip(im + rng.integers(-3, 4, im.shape), 0, 255).astype(np.uint8)
    vw.write(im)
    kA = h.project(KP3, RIGHT * yA, pA, rA, W, H, cA, hA); kB = h.project(KP3, -RIGHT * yB, pB, rB, W, H, cB, hB)
    vA = (idA >= 0) & FACE_T[np.clip(idA, 0, None)] & ~covB          # A's face where B does not cover it
    vB = (idB >= 0) & FACE_T[np.clip(idB, 0, None)]
    G["yaw"].append([yA, yB]); G["roll"].append([rA, rB]); G["kps"].append([kA, kB]); G["sep"].append(sep / HPK)
    G["vis"].append([float(vA.sum()) / area0 * (HP / hA) ** 2, float(vB.sum()) / area0 * (HP / hB) ** 2])
    G["a"].append([cv2.resize(v.astype(np.uint8) * 255, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for v in (vA, vB)])
vw.release()
subprocess.run(["/tmp/claude-0/bin/ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", OUT], check=True)
os.remove(tmp)
np.savez_compressed(OUT[:-4] + "_gt.npz", yaw=np.array(G["yaw"]), roll=np.array(G["roll"]), kps=np.array(G["kps"], np.float32),
                    vis=np.array(G["vis"]), a=np.array(G["a"]), sep=np.array(G["sep"]))
if KW.get("deg") == "1":
    d = OUT[:-4] + "deg.mp4"
    subprocess.run(["/tmp/claude-0/bin/ffmpeg", "-y", "-loglevel", "error", "-i", OUT, "-vf", "noise=alls=8:allf=t,gblur=sigma=0.9",
                    "-c:v", "libx264", "-crf", "30", "-pix_fmt", "yuv420p", d], check=True)
    import shutil; shutil.copy(OUT[:-4] + "_gt.npz", d[:-4] + "_gt.npz")
V = np.array(G["vis"])
print("frames %d, yaw %.0f+-%.0f, visible share A %.2f-%.2f, B %.2f-%.2f" % (N, YAW, YAMP, V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max()))
