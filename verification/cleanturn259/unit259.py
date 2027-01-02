"""unit259.py PACK: the turn rule of 11.2.259 on made-up detections (no models needed but the detector for the last part)."""
import sys, types
g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.Error = Exception; sys.modules["gradio"] = g_
h_ = types.ModuleType("huggingface_hub"); h_.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = h_
sys.path.insert(0, sys.argv[1]); import numpy as np, core_pipeline as cp; P = cp._E._P; bad = 0
def ok(n, v, info=""):
    global bad; bad += (not v); print(("ok    " if v else "FAIL  ") + n + ("   [%s]" % (info,) if info != "" else ""))
K = np.float32([[100, 100], [104, 100], [130, 130], [102, 160], [105, 160]]); B = np.float32([60, 60, 140, 190])
def rec(gap, det=True, yaw=85.0): return {"turn_yaw": yaw, "kps": K, "bbox": B, "det": det, "eye_gap": gap}
def gap(t): return float(np.interp(t, [50, 65, 75, 85, 90, 98, 102, 109, 120], [.52, .30, .17, .08, .02, -.10, -.12, -.11, -.09]))        # as measured (gapprobe.py)
def run(seq, stay=False, fps=30):
    cp._TURN_GATE.clear(); tl = [(i, rec(g, det=(g != "lost")) if g != "lost" else rec(None, det=False)) for i, g in enumerate(seq)]; return [cp._turn_gate(0, i, tl, fps, stay=stay) for i in range(len(seq))]
T = [50 + 70 * (0.5 - 0.5 * np.cos(2 * np.pi * i / 150)) for i in range(150)]; a = run([gap(t) for t in T]); A = np.array(a); t = np.array(T)
ok("a slow turn to 120 deg: fully painted up to 90", (A[:75][t[:75] <= 90] > .999).all()); ok("...gone past 110", (A[t >= 110] < .02).all(), "most %.2f" % A[t >= 110].max())
ok("...one fade out and one back, no flicker", int((np.diff(np.sign(np.diff(A)[np.abs(np.diff(A)) > 1e-6])) != 0).sum()) == 1); ok("...evenly: no frame changes it by more than a third", np.abs(np.diff(A)).max() <= .34, "%.2f" % np.abs(np.diff(A)).max())
ok("back at full strength by 75 deg", A[75:][t[75:] <= 75].min() > .999)
r = np.random.default_rng(1); ok("a head resting in profile (84-91 deg, noisy readings): never fades", min(run([gap(x) + n for x, n in zip(r.uniform(84, 91, 300), r.normal(0, .015, 300))])) > .999)
x = np.array(run([gap(x) + n for x, n in zip(r.uniform(93, 97, 300), r.normal(0, .015, 300))])); ok("a head resting at the limit (93-97 deg): decides at most once", int((np.abs(np.diff((x > .5).astype(int)))).sum()) <= 1, int((np.abs(np.diff((x > .5).astype(int)))).sum()))
ok("one wrong reading does nothing", min(run([.2] * 30 + [-.1] + [.2] * 30)) > .999); ok("a kiss (gaps 0.03-0.3): painted throughout", min(run([.3, .1, .03, .05, .04, .15] * 20, stay=True)) > .999)
ok("beside another person, truly turned away: fades", run([.2] * 20 + [-.10] * 40, stay=True)[-1] < .02); ok("...and back again", run([.2] * 20 + [-.10] * 40 + [.1] * 30, stay=True)[-1] > .999)
ok("lost by the detector while away: stays away", run([.2] * 20 + [-.10] * 30 + ["lost"] * 30)[-1] < .02); ok("lost in profile (behind something): stays painted", min(run([.08] * 30 + ["lost"] * 40)) > .999)
for c in (False, True): ok("turned away%s: one stray reading does not bring it back" % (" beside another person" if c else ""), max(run([.2] * 20 + [-.10] * 30 + [.06] + [-.10] * 30, stay=c)[45:]) < .02)
r9 = rec(None, yaw=20.0); r9["eye_none"] = True; ok("looked for and not found: no vote", cp._turned_away(r9) is None)
P["turn_gap"] = 0; ok("turn_gap 0: the old rule is asked", cp._turned_away(rec(-.1)) == cp._turned_away(rec(None))); P["turn_gap"] = 1
print("%d check(s) failed" % bad if bad else "all checks passed"); sys.exit(bool(bad))
