"""make_scene_pan.py PHOTO OUT.mp4: a 4 s 1280x720 clip of a still photo seen by a slowly drifting, slightly zooming camera
(handheld-like). For the 3D effect on a real scene (insightface's bundled sample photo t1.jpg); not user footage."""
import sys, math, os, numpy as np, cv2
src = cv2.imread(sys.argv[1]); OUT = sys.argv[2]
H0, W0 = src.shape[:2]; W, H, N = 1280, 720, 120
vw = cv2.VideoWriter(OUT[:-4] + ".avi", cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
for i in range(N):
    t = i / (N - 1)
    z = 1.0 + 0.06 * t                                    # a slow push in
    cw, ch = W0 / z, W0 / z * H / W
    cx = W0 / 2 + 40 * math.sin(2 * math.pi * t) ; cy = H0 / 2 + 15 * math.sin(4 * math.pi * t)
    M = np.float32([[W / cw, 0, -(cx - cw / 2) * W / cw], [0, W / cw, -(cy - ch / 2) * W / cw]])
    vw.write(cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT))
vw.release()
os.system("ffmpeg -v error -y -i %s -c:v libx264 -crf 16 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 %s" % (OUT[:-4] + ".avi", OUT))
os.remove(OUT[:-4] + ".avi"); print("wrote", OUT)
