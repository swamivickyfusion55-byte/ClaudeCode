"""stereo_check.py PACK CLIP_with_audio GT.npz OUTDIR [ai]: runs the three glasses formats on a clip and checks them.
The disparity between the two views (block matching) is read on the people and on the background, against the clip's own people mask."""
import sys, os, json, subprocess, logging
sys.path.insert(0, sys.argv[1]); logging.basicConfig(level=logging.WARNING)
import cv2, numpy as np, depth3d as D
CLIP, GT, OUT = sys.argv[2], sys.argv[3], sys.argv[4]; AI = "ai" in sys.argv[5:]
os.makedirs(OUT, exist_ok=True); people = np.load(GT)["people"]
fails = 0
def ok(n, v, info=""):
    global fails; fails += (not v); print(("PASS " if v else "FAIL ") + n + ("  [%s]" % str(info) if str(info) else ""))
def probe(p):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-print_format", "json", p], capture_output=True, text=True).stdout)
    v = [s for s in j["streams"] if s["codec_type"] == "video"][0]; a = [s for s in j["streams"] if s["codec_type"] == "audio"]
    info = subprocess.run(["ffmpeg", "-v", "info", "-i", p, "-frames:v", "1", "-vf", "showinfo", "-f", "null", "-"], capture_output=True, text=True).stderr
    sd = " ".join(l.split("side data -")[-1].strip() for l in info.splitlines() if "stereo" in l.lower())
    return int(v["width"]), int(v["height"]), int(v.get("nb_frames", 0)), len(a), sd
def frames(p, want):
    c = cv2.VideoCapture(p); d = {}; i = 0
    while True:
        okk, f = c.read()
        if not okk: break
        if i in want: d[i] = f
        i += 1
    return d, i
W, H = 1280, 720; want = [10, 40, 70, 100]
src, n = frames(CLIP, want)
for mode in ("anaglyph", "sbs", "tb"):
    out = OUT + "/%s%s.mp4" % (mode, "_ai" if AI else "")
    r = D.apply_file(CLIP, out, mode, ai=AI)
    w, h, nf, na, sd = probe(out)
    ok("%s: same size, every frame, audio kept" % mode, (w, h) == (W, H) and frames(out, [])[1] == n and na == 1, "%dx%d %d frames audio %d" % (w, h, frames(out, [])[1], na))
    if mode == "sbs": ok("sbs: the stream says side by side", "side by side" in sd.lower(), sd)
    if mode == "tb": ok("tb: the stream says top and bottom", "top and bottom" in sd.lower(), sd)
    print("   ", r["summary"])
# the disparity, read from the two views of the side-by-side file
fs, _ = frames(OUT + "/sbs%s.mp4" % ("_ai" if AI else ""), want)
st = cv2.StereoSGBM_create(minDisparity=-64, numDisparities=128, blockSize=7, P1=8 * 49, P2=32 * 49, uniquenessRatio=8, speckleWindowSize=80, speckleRange=2)
P_, B_ = [], []
for i, f in fs.items():
    L = cv2.resize(f[:, :W // 2], (W, H)); R = cv2.resize(f[:, W // 2:], (W, H))
    d = st.compute(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 16.0   # x_left - x_right
    m = cv2.resize(people[i].astype(np.float32) / (1.0 if people.max() <= 1 else 255.0), (W, H)) > 0.5
    good = d > -64; core = cv2.erode(m.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0; bg = cv2.dilate(m.astype(np.uint8), np.ones((81, 81), np.uint8)) == 0
    P_.append(np.median(d[core & good])); B_.append(np.median(d[bg & good]))
sep = D.P["stereo_sep"] * W
print("    disparity, px (positive = in front of the screen): people %s | background %s | full range asked %.0f" % (np.round(P_, 1), np.round(B_, 1), sep))
ok("the people stand at or a little in front of the screen", bool(all(-2 <= v <= 0.4 * sep for v in P_)), np.round(P_, 1))
ok("the background lies behind it", bool(all(v < -0.4 * sep for v in B_)), np.round(B_, 1))
ok("people and background are clearly apart", bool(all(a - b > 0.5 * sep for a, b in zip(P_, B_))), np.round(np.array(P_) - np.array(B_), 1))
# anaglyph: red carries the left view, green and blue the right: its two channels sit apart as the views do
fa, _ = frames(OUT + "/anaglyph%s.mp4" % ("_ai" if AI else ""), want)
i = want[1]; a = fa[i].astype(np.float32); s = src[i].astype(np.float32)
ok("anaglyph: brightness kept", abs(a.mean() - s.mean()) < 14, "%.1f against %.1f" % (a.mean(), s.mean()))
# which view is in red: the anaglyph made from the side-by-side file's two views, in either order, against the anaglyph file
Lh = cv2.resize(fs[i][:, :W // 2], (W, H)).astype(np.float32); Rh = cv2.resize(fs[i][:, W // 2:], (W, H)).astype(np.float32)
ml, mr = D._DUBOIS_L[::-1, ::-1].copy(), D._DUBOIS_R[::-1, ::-1].copy()
soft = lambda q: cv2.GaussianBlur(np.clip(q, 0, 255), (0, 0), 1.5)
right_order = float(np.abs(soft(cv2.transform(Lh, ml) + cv2.transform(Rh, mr)) - soft(a)).mean())
swapped = float(np.abs(soft(cv2.transform(Rh, ml) + cv2.transform(Lh, mr)) - soft(a)).mean())
ok("anaglyph: the left eye's view goes through the red lens (not swapped)", right_order < 0.8 * swapped and right_order < 6.0, "off %.2f, swapped %.2f" % (right_order, swapped))
cv2.imwrite(OUT + "/view%s.jpg" % ("_ai" if AI else ""), np.vstack([np.hstack([cv2.resize(src[i], (640, 360)), cv2.resize(fa[i], (640, 360))]), np.hstack([cv2.resize(fs[i], (640, 360)), cv2.resize(frames(OUT + "/tb%s.mp4" % ("_ai" if AI else ""), want)[0][i], (640, 360))])]), [1, 88])
print("%d failed" % fails); sys.exit(bool(fails))
