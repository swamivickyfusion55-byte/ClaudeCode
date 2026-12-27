"""diff.py DIR247 DIR248 GT LABEL: where 248 paints more (+) or less (-) than 247, over the whole face including its rim."""
import sys, json, numpy as np, cv2
a, b = (np.load(d + "/trace.npz") for d in sys.argv[1:3]); z = np.load(sys.argv[3]); A = z["a"]; O = z["o"] if "o" in z.files else None
more = less = face_px = rim_more = obj_more = out_more = 0; worst = 0.0; fm = []
for key in sorted(set(a.files) & set(b.files)):
    k = int(key.split("_")[0])
    if k >= len(A): continue
    d = (b[key].astype(np.float32) - a[key].astype(np.float32)) / 255
    face = (A[k] > 200).any(axis=0); inner = cv2.erode(face.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=8) > 0
    obj = np.zeros(face.shape, bool) if O is None else O[k] > 200
    up = d > 0.2
    face_px += face.sum(); more += (up & face).sum(); less += ((d < -0.2) & face).sum(); rim_more += (up & face & ~inner).sum()
    obj_more += (up & obj).sum(); out_more += (up & ~face & ~obj).sum()
    fm.append(100.0 * (up & face).sum() / max(1, face.sum())); worst = max(worst, float(np.abs(d).max()))
print("%-12s of the face's pixels: 248 paints more on %.2f%%, less on %.2f%% | worst frame %.1f%% | of the extra, on the rim %d%% | extra on object %.2f%%, outside the face %.2f%% of face area"
      % (sys.argv[4], 100 * more / face_px, 100 * less / face_px, max(fm), 100 * rim_more / max(1, more), 100 * obj_more / face_px, 100 * out_more / face_px))
