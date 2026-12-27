"""seen.py VIDEO_A VIDEO_B GT LABEL: what a viewer actually sees - how much the FACE's sharpness
and brightness change from frame to frame in the finished video.

The engine's own numbers say how much a setting moved. This reads the delivered picture instead:
inside the face (from the truth's 5 points), the fine detail and the mean brightness, frame by
frame.  A face whose detail level jumps about is what people call shimmer or pulsing."""
import sys, numpy as np, cv2
GT = np.load(sys.argv[3])["kps"][:, 0]

def read(path):
    cap = cv2.VideoCapture(path); det, bri, i = [], [], 0
    while True:
        ok, fr = cap.read()
        if not ok or i >= len(GT): break
        k = np.asarray(GT[i], np.float32)
        c = k.mean(axis=0); r = float(np.linalg.norm(k[:2].mean(axis=0) - k[3:5].mean(axis=0))) * 1.1 + 1
        x0, y0 = int(max(0, c[0] - r)), int(max(0, c[1] - r))
        x1, y1 = int(min(fr.shape[1], c[0] + r)), int(min(fr.shape[0], c[1] + r))
        if x1 - x0 > 8 and y1 - y0 > 8:
            g = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            g = cv2.resize(g, (96, 96))
            det.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
            bri.append(float(g.mean()))
        i += 1
    cap.release()
    return np.array(det), np.array(bri)

rows = []
for p in (sys.argv[1], sys.argv[2]):
    d, b = read(p)
    if len(d) < 4:
        rows.append(None); continue
    # how much the face's fine detail changes from one frame to the next, as a share of its own level
    rows.append((100.0 * np.abs(np.diff(d)).mean() / max(1e-6, d.mean()),
                 100.0 * np.abs(np.diff(d)).max() / max(1e-6, d.mean()),
                 float(np.abs(np.diff(b)).mean()), len(d)))
a, b = rows
if a and b:
    print("%s\n   11.2.246: detail changes %.1f%% a frame (worst %.0f%%), brightness %.2f | %d frames"
          "\n   11.2.247: detail changes %.1f%% a frame (worst %.0f%%), brightness %.2f | %d frames"
          % (sys.argv[4], a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]))
