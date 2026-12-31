"""follow.py PACK CLIP GT START-END [slots]: _HeadFollow alone against the truth. The detector is taken to be perfect outside START-END and to find nothing
inside. Prints how far (in face widths) the followed five points are from the truth, against simply holding the last position."""
import sys, os, types
g = types.ModuleType("gradio"); g.Request = type("Request", (), {}); g.update = lambda **k: k; g.Error = Exception; sys.modules["gradio"] = g
h = types.ModuleType("huggingface_hub"); h.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = h
os.environ.setdefault("PHOENIX_PERSISTENT_OUTPUT_DIR", "/tmp/claude-0/hf_o"); os.environ.setdefault("PHOENIX_PERSISTENT_JOB_STATE_DIR", "/tmp/claude-0/hf_j")
sys.path.insert(0, sys.argv[1])
import cv2, numpy as np, json
import core_pipeline as cp
CLIP, GT = sys.argv[2:4]; a, b = map(int, sys.argv[4].split("-")); z = np.load(GT); K = z["kps"].astype(np.float32); Y = z["yaw"]
TR = json.load(open(sys.argv[5])) if len(sys.argv) > 5 and sys.argv[5] != 'one' else None
cap = cv2.VideoCapture(CLIP); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
A = z["a"]; sc = F[0].shape[1] / float(cp and 1280)
def lmk(i, h):                                      # an outline of the visible face from the truth's own mask: 106 points round it
    m = (A[i][h] > 128).astype(np.uint8); m = cv2.resize(m, (F[0].shape[1], F[0].shape[0]), interpolation=cv2.INTER_NEAREST)
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not c: return None
    q = max(c, key=cv2.contourArea).reshape(-1, 2); 
    return q[np.linspace(0, len(q) - 1, 106).astype(int)].astype(np.float32) if len(q) > 30 else None
def rec(i, h):
    l = lmk(i, h); k = K[i, h] * sc
    if l is None: return None
    x0, y0 = l.min(0); x1, y1 = l.max(0)
    return dict(kps=k, lmk=l, bbox=np.float32([x0, y0, x1, y1]), alpha=1.0, guard=0.0, src=None, track=None, det=True, turn_w=1.0, turn_yaw=float(Y[i, h]))
HF = cp._HeadFollow(); n = len(F); H = K.shape[1]; res = {h: [] for h in range(H)}; got = {h: 0 for h in range(H)}
import time; t0 = time.time(); last = {}; ALL = []
for i in range(max(0, a - 6), min(n, b + 8)):
    R = {} if a <= i <= b else {h: r for h in range(H) for r in [rec(i, h)] if r is not None}
    if i == a - 1: last = {h: r["kps"] for h, r in R.items()}
    HF.step(i, F[i], R, set(range(H)) if H > 1 else set(), 30.0); ALL.append((i, R))
gi = [i for i, _ in ALL]; RR = dict(ALL)
if "one" not in sys.argv: HF.close(gi, [F[i] for i in gi], lambda g: RR[g], lambda g: set(range(H)) if H > 1 else set(), 30.0, set(), len(gi) - 1)
for i in gi:
    if a <= i <= b:
        o = HF.apply({}, i)
        for h in range(H):
            if h in o:
                got[h] += 1; fw = 2.6 * np.linalg.norm(K[i, h, 1] - K[i, h, 0]) * sc; fw = max(fw, 2.2 * np.linalg.norm(K[i, h, 3:].mean(0) - K[i, h, :2].mean(0)) * sc)
                res[h].append((np.linalg.norm(o[h]["kps"] - K[i, h] * sc, axis=1).mean() / fw, np.linalg.norm(last[h] - K[i, h] * sc, axis=1).mean() / fw if h in last else np.nan))
for h in range(H):
    e = np.array(res[h]) if res[h] else np.zeros((1, 2))
    print("head %s: held on %d of %d lost frames; error in face widths: followed mean %.3f worst %.3f | last position held mean %.3f worst %.3f"
          % ("AB"[h], got[h], b - a + 1, e[:, 0].mean(), e[:, 0].max(), e[:, 1].mean(), e[:, 1].max()))
print(HF.stats, "%.0f ms/frame" % (1000 * (time.time() - t0) / (b - a + 15)))
