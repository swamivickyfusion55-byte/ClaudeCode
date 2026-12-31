"""patch.py CLIP WD LABEL a-b [a-b ...]: what the swap ADDS to the picture (result minus footage), and how much that changes from one frame to the next, in grey levels over the painted
area: a patch that comes and goes, or crawls, shows as change; a steady replacement does not."""
import sys, glob, cv2, numpy as np
clip, wd, lab = sys.argv[1:4]; a, b = cv2.VideoCapture(clip), cv2.VideoCapture(sorted(glob.glob(wd + "/out/**/*.mp4", recursive=True))[0]); D = []
while True:
    o1, x = a.read(); o2, y = b.read()
    if not o1 or not o2: break
    f = lambda q: cv2.GaussianBlur(cv2.resize(q, (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 2)
    D.append(f(y) - f(x))
d = np.array([np.abs(D[i] - D[i - 1]).max(2) for i in range(1, len(D))]); base = np.array([np.percentile(q, 99.8) for q in d])
for r in sys.argv[4:]:
    p, q = map(int, r.split("-")); v = base[p:q]; amount = np.mean([np.percentile(np.abs(D[i]).max(2), 99.8) for i in range(p, q)])
    print("%-10s frames %-8s added %.1f grey levels | change per frame mean %.2f, worst %.2f (frame %d)" % (lab, r, amount, v.mean(), v.max(), p + int(v.argmax()) + 1))
