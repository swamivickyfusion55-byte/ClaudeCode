"""unit231.py PACK: the rules of 11.2.231 on made-up numbers: continuity (who may keep a face that cannot be recognised), the turned-away vote, the correction's
gradual strength. The wrong cases matter most: another person in the same place, a cut nobody noticed, a face that reads as the other person."""
import sys, types, numpy as np, cv2, logging
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, sys.argv[1]); logging.disable(logging.CRITICAL)
import swap_engine as E, re
fails = 0
def check(n, ok, info=None):
    global fails; print(("PASS " if ok else "FAIL ") + n + ("  [%s]" % (info,) if info is not None else "")); fails += (not ok)
rng = np.random.default_rng(3); unit = lambda v: v / np.linalg.norm(v)
IA, IB = unit(rng.normal(size=512)), unit(rng.normal(size=512))
def like(base, c): n = rng.normal(size=512); n -= n.dot(base) * base; return (c * base + np.sqrt(1 - c * c) * unit(n)).astype(np.float32)
sm = lambda: cv2.GaussianBlur(rng.normal(size=(32, 32)).astype(np.float32), (0, 0), 3) * 400 + 120
PA, PB = sm(), sm()
class F:
    def __init__(s, box, emb, patch): s.bbox = np.float32(box); s.normed_embedding = emb; s._patch = patch; s.det_score = 0.7; s.landmark_2d_106 = None; b = s.bbox; w, h = b[2]-b[0], b[3]-b[1]; s.kps = np.float32([[b[0]+.3*w, b[1]+.4*h], [b[0]+.7*w, b[1]+.4*h], [b[0]+.5*w, b[1]+.6*h], [b[0]+.35*w, b[1]+.8*h], [b[0]+.65*w, b[1]+.8*h]])
noisy = lambda p: p + rng.normal(size=p.shape).astype(np.float32) * 6
def start(n=8, two=True):
    t = E.MultiFaceTracker([0, 1]); refs = {0: IA.astype(np.float32), 1: IB.astype(np.float32)}
    for i in range(n): t.assign([F([200, 200, 300, 330], like(IA, .8), noisy(PA))] + ([F([700, 200, 800, 330], like(IB, .8), noisy(PB))] if two else []), refs)
    return t, refs
def walk(k=60):                                  # the person alone on screen, turning to the side while moving on (nobody else there to conclude from)
    t, refs = start(); got = 0
    for i in range(k): x = 200 + 2 * i; r = t.assign([F([x, 200, x + 95, 330], like(IA, .10), noisy(PA))], refs); got += (0 in r and r[0].bbox[0] == x)
    return got
g1 = walk(); check("a side view that reads 0.10 as the person, moving on from their last place: kept on every look", g1 == 60, g1)
E._P["cont_admit"] = 0; g0 = walk(); E._P["cont_admit"] = 1; check("the same with the rule off (11.2.230): dropped - the original showed", g0 == 0, g0)
t, refs = start(); r = [t.assign([F([200, 200, 300, 330], like(IA, .10), sm())], refs) for _ in range(6)]
check("another picture in the same box (a cut nobody noticed, a stranger): not given to the person", not any(0 in q for q in r))
def other(c, pic):
    t, refs = start(); return any(0 in t.assign([F([200, 200, 300, 330], like(IB, c), noisy(pic))], refs) for _ in range(6))
check("in the person's place, reads 0.5 as the OTHER person, another picture: not theirs", not other(.5, PB)); check("... reads 0.7 as the other person, even with the same picture: not theirs", not other(.7, PA))
check("... reads 0.5 as the other person with the SAME picture (a kiss: measured up to 0.51): stays theirs", other(.5, PA))
half = lambda: 0.62 * PA + 0.78 * sm()              # a picture that fits the last one only loosely
t, refs = start(); [t.assign([], refs) for _ in range(12)]; r = t.assign([F([200, 200, 300, 330], like(IA, .10), half())], refs); r2 = t.assign([F([200, 200, 300, 330], like(IA, .10), noisy(PA))], refs)
check("not seen for 12 looks: a loosely fitting picture is not enough, the very same one is", 0 not in r and 0 in r2)
t, refs = start(); [t.assign([], refs) for _ in range(60)]; check("not seen for 60 looks: not taken on continuity", 0 not in t.assign([F([200, 200, 300, 330], like(IA, .10), noisy(PA))], refs))
t, refs = start(); r = [t.assign([F([520, 200, 620, 330], like(IA, .05), noisy(PA))], refs) for _ in range(4)]
check("the right picture but somewhere else (no overlap): not taken", not any(0 in q for q in r))
t, refs = start(); t.mark_cut(); r = t.assign([F([200, 200, 300, 330], like(IA, .10), noisy(PA))], refs); check("after a cut nothing continues", 0 not in r)
t, refs = start(); ok = 0
for i in range(75):
    d = 3 * min(i, 66); r = t.assign([F([200 + d, 200, 295 + d, 330], like(unit(IA + IB), .40), noisy(PA)), F([700 - d, 200, 795 - d, 330], like(unit(IA + IB), .40), noisy(PB))], refs)
    ok += (r.get(0) is not None and r[0].bbox[0] == 200 + d) and (r.get(1) is not None and r[1].bbox[0] == 700 - d)
0 and print('   ', [(q, t.why_counts.get(q)) for q in (0, 1)] if getattr(t, 'why_counts', None) else '', 'cont', t.cont_n, {k: r[k].bbox.tolist() for k in r})
check("two side views that read alike (0.28 on both people) coming together and staying: each keeps its own person", ok == 75, ok)
t, refs = start(); r = {}
for i in range(20): r = t.assign([F([200, 200, 300, 330], like(IB, .75), noisy(PB)), F([700, 200, 800, 330], like(IA, .75), noisy(PA))], refs)
check("two people who really changed places and can be recognised: traded", r.get(0) is not None and r[0].bbox[0] == 700 and r[1].bbox[0] == 200, {k: float(v.bbox[0]) for k, v in r.items()})
# --- the turned-away vote (taken out of core_pipeline: importing the whole job needs the models)
src = open(sys.argv[1] + "/core_pipeline.py").read(); a = src.index("_TURN_GATE = {} "); b = src.index('_TURN_STATS = {"read": 0,'); ns = {"_E": E, "np": np, "logging": logging}; exec(src[a:b], ns)
def rec(y, off, box, det=True, tilt=0.0):
    k = np.float32([[0, 0], [10, 0], [5 + 10 * off, 12], [1, 30], [9, 30]]); c, s_ = np.cos(np.radians(tilt)), np.sin(np.radians(tilt)); return {"turn_yaw": y, "kps": k @ np.float32([[c, s_], [-s_, c]]), "bbox": np.float32([0, 0, 100 * box, 100]), "det": det}
T = ns["_turned_away"]
check("profile (reads 84, nose offset 1.8, box 0.56): in view", T(rec(84, 1.8, .56)) is False); check("past profile (85, 4.2, 0.48): turned away", T(rec(85, 4.2, .48)) is True)
check("one sign missing (84, 4.0, 0.57): in view", T(rec(84, 4.0, .57)) is False); check("far past profile the model reads 53 again (offset 3.9, box 0.47): turned away", T(rec(53, 3.9, .47)) is True); check("a narrow face at a true 60 deg (62, 1.2, 0.48): in view", T(rec(62, 1.2, .48)) is False)
check("a face only carried, not seen: no vote", T(rec(85, 4.2, .48, det=False)) is None)
def run(seq, stay=lambda g: False):
    ns["_TURN_GATE"].clear(); tl = [(i, r) for i, r in enumerate(seq)]; return np.array([ns["_turn_gate"](0, g, tl, 30.0, stay=stay(g)) for g in range(len(seq))])
w = run([rec(84.5, 4 if i % 6 == 0 else 1.5, .51 if i % 6 == 0 else .56) for i in range(150)])
check("a moving profile with a stray reading every 6th frame: the replacement never gives way", w.min() == 1.0, w.min())
w = run([rec(70, 1, .6)] * 40 + [rec(85, 4.5, .47)] * 40 + [rec(70, 1, .6)] * 40); ch = np.abs(np.diff(w))
check("a real turn away and back: one fade out, one fade in, no step over 0.2", w[55:65].max() == 0 and w[0] == 1 and w[-1] == 1 and ch.max() < 0.2 and abs(ch.sum() - 2) < 1e-6, (round(ch.max(), 2), round(ch.sum(), 2)))
w = run([rec(85, 4.5, .47)] * 80, stay=lambda g: g >= 40); check("touching another face: the replacement comes back by the fade and stays", w[30] == 0 and w[-1] == 1 and np.abs(np.diff(w)).max() < 0.2)
# --- the line between two side-view faces
prof = lambda x, y, dr, h=60.0: np.float32([[x - dr * 14, y - 22], [x - dr * 4, y - 22], [x + dr * 8, y], [x - dr * 8, y + 22], [x - dr * 2, y + 22]])      # dr +1 looks to the right
outl = lambda x, y, dr: np.float32([[x + dr * (4 if abs(t) < 24 else 0) - dr * u, y + t] for t in range(-30, 41, 5) for u in (0, 20, 45)])
I = np.float32([[1, 0, 0], [0, 1, 0]])
for dy in (-14, 0, 14):
    ka, la, kb, lb = prof(60, 60, 1), outl(60, 60, 1), prof(66, 60 + dy, -1), outl(66, 60 + dy, -1)
    wf = E._own_side_edge(kb, lb, ka, la, I, 128, False); wb = E._own_side_edge(ka, la, kb, lb, I, 128, True)
    col = lambda w, x: w[35:90, x]; tilt = [int(np.argmax(wf[r] > .5)) for r in range(35, 91, 5)]
    check("heads %+d px in height: the line runs along the faces (not tilted), the front face whole, the one behind up to it" % dy, wf is not None and wb is not None and max(tilt) - min(tilt) <= 1 and wf[40:90, 72:105].min() > .95 and wb[45:80, 20:45].min() > .95 and wb[45:80, 85:].max() < .05, (min(tilt), max(tilt)))
check("the side-profile correction of 11.2.230 is off", int(E._P["turn_warp"]) == 0)
# --- the correction's strength (kept in the engine, off)
E._P["turn_warp"] = 1
S = 128; cx, R = .4375 * S, .40 * S; f = np.full((S, S, 3), (120, 150, 200), np.uint8); f[95:105, int(cx + .25 * R):int(cx + .55 * R)] = (60, 40, 190); wide = np.ones((S, S), np.float32); cut = wide.copy(); cut[:, int(cx + .62 * R):] = 0
class Tr: turn_yaw = 72.0
class Fc: kps = np.float32([[38.3, 51.7], [73.5, 51.5], [70.0, 72.0], [41.5, 92.4], [70.7, 92.2]]); _turn_yaw = None; _turn_yaw_now = 72.0; _partners = None
M = np.float32([[1, 0, 0], [0, 1, 0]]); comp = E.AlignedCompositor.__new__(E.AlignedCompositor); t = Tr(); used = []
for i in range(90): m = cut if (i % 7 == 0 or 40 < i < 50) else wide; fc = Fc(); fc._partners = [1] if i >= 75 else None; comp._turn_apply(f, m, fc, M, t); used.append(E._TURN_SC.get(id(t), 0.0))
d = np.abs(np.diff(used)); check("the strength moves by at most 0.20 a frame whatever the frames ask for", d.max() <= 0.2001 and max(used) > 0.3, (round(d.max(), 2), round(max(used), 2)))
check("in contact it goes to none, and the picture is then the very same", used[-1] == 0.0 and comp._turn_apply(f, wide, fc, M, t) is f)
print("%d failed" % fails); sys.exit(1 if fails else 0)
