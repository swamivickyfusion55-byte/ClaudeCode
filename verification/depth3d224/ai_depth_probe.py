"""ai_depth_probe.py MODEL.onnx ROOM.mp4: Depth Anything V2 Small on the synthetic room (make_room.py) against its true depth.
Per frame: the rank correlation of the model's disparity with the true 1/z (all pixels; background only), whether the people
come out nearer than the background behind them, and the frame-to-frame change of the normalised depth (flicker) next to the
true change. Also the time per frame (2 threads)."""
import sys, time, numpy as np, cv2, onnxruntime as ort
MODEL, CLIP = sys.argv[1:3]
g = np.load(CLIP[:-4] + "_gt.npz"); Z, PE = g["z"], g["people"]
so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
s = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"]); inp = s.get_inputs()[0].name


def rank(x):
    o = np.argsort(x); r = np.empty_like(o, dtype=np.float64); r[o] = np.arange(len(x)); return r


def spear(a, b):
    a, b = rank(a), rank(b); return float(np.corrcoef(a, b)[0, 1])


cap = cv2.VideoCapture(CLIP); i = 0; rows = []; prev = None; prevt = None; ms = []
while True:
    ok, f = cap.read()
    if not ok: break
    h = 252; w = int(round(h * f.shape[1] / f.shape[0] / 14)) * 14
    x = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    t0 = time.time(); d = s.run(None, {inp: x})[0][0]; ms.append((time.time() - t0) * 1000)
    zt = Z[i]; pm = PE[i] > 0
    d = cv2.resize(d, (zt.shape[1], zt.shape[0]), interpolation=cv2.INTER_LINEAR)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98); dn = np.clip((d - lo) / max(1e-6, hi - lo), 0, 1)
    disp = 1.0 / np.maximum(zt, 0.1); dt = (disp - disp.min()) / max(1e-6, disp.max() - disp.min())
    sub = np.random.default_rng(i).choice(dn.size, 4000, replace=False)
    c_all = spear(dn.ravel()[sub], disp.ravel()[sub])
    bg = ~pm.ravel(); sb = sub[bg[sub]]
    c_bg = spear(dn.ravel()[sb], disp.ravel()[sb])
    near = float(np.median(dn[pm]) - np.median(dn[(~pm) & (zt > 3.0)])) if pm.sum() > 50 else np.nan
    fl = float(np.abs(dn - prev).mean()) if prev is not None else np.nan
    flt = float(np.abs(dt - prevt).mean()) if prevt is not None else np.nan
    rows.append((c_all, c_bg, near, fl, flt)); prev, prevt = dn, dt; i += 1
R = np.array(rows, float)
print("frames %d | time per frame %.0f ms (448x252, 2 threads)" % (len(R), np.median(ms)))
print("rank correlation with the true 1/z: all pixels median %.3f (min %.3f) | background only median %.3f (min %.3f)" % (
    np.nanmedian(R[:, 0]), np.nanmin(R[:, 0]), np.nanmedian(R[:, 1]), np.nanmin(R[:, 1])))
print("people nearer than the background behind them (normalised depth difference, median over frames): %.2f; frames where not: %d" % (
    np.nanmedian(R[:, 2]), int(np.nansum(R[:, 2] <= 0))))
print("frame-to-frame change of the normalised depth: mean %.4f, max %.4f | the true change: mean %.4f, max %.4f" % (
    np.nanmean(R[:, 3]), np.nanmax(R[:, 3]), np.nanmean(R[:, 4]), np.nanmax(R[:, 4])))
