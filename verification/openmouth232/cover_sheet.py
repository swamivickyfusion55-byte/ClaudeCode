"""cover_sheet.py TAG OUT.jpg clip1,clip2.. f1,f2..: footage | paint weight in green over it, for each clip and frame (job trace)."""
import sys, json, numpy as np, cv2
T, OUT, CL, FR = sys.argv[1:5]; S = "/tmp/claude-0/s/646435861116/scratchpad/cv/"; R = []
for c in CL.split(","):
    d = "/tmp/claude-0/bench_work/%s_%s" % (T, c); t = {p["g"]: p for p in json.load(open(d + "/trace.json"))["paint"]}; m = np.load(d + "/trace.npz"); v = cv2.VideoCapture(S + c + ".mp4"); r = []
    for i in (int(x) for x in FR.split(",")):
        v.set(1, i); f = v.read()[1].astype(np.float32); w = cv2.resize(m["%d_%d" % (i, t[i]["slot"])], (1280, 720)).astype(np.float32)[..., None] / 255 if i in t else np.zeros((720, 1280, 1), np.float32); f = np.clip(f * (1.6 if f.mean() < 60 else 1), 0, 255); g = f * (1 - .55 * w) + np.float32([60, 230, 60]) * .55 * w; r.append(cv2.resize(g[110:620, 385:895].clip(0, 255).astype(np.uint8), (260, 260)))
    cv2.putText(r[0], c, (6, 22), 0, .7, (0, 255, 255), 2); R.append(np.hstack(r))
cv2.imwrite(OUT, np.vstack(R))
