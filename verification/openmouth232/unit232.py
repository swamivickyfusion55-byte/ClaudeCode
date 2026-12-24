"""unit232.py PACK: the open-mouth rule on made-up face maps (what the occlusion net gives): what is a mouth, what is an object. The objects matter most."""
import sys, types, numpy as np, cv2, logging
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, sys.argv[1]); logging.disable(logging.CRITICAL); import swap_engine as E
fails = 0
def check(n, ok, info=None):
    global fails; print(("PASS " if ok else "FAIL ") + n + ("  [%s]" % (info,) if info is not None else "")); fails += (not ok)
W = 256; cx = 128
ang = np.linspace(0, np.pi, 33); out = np.stack([cx + 78 * np.cos(ang), 120 + 118 * np.sin(ang)], 1); lp = np.linspace(0, 2 * np.pi, 20, endpoint=False); lips = np.stack([cx + 27 * np.cos(lp), 184 + 13 * np.sin(lp)], 1)
pts = np.float32(np.vstack([out, np.tile([[cx, 80]], (19, 1)), lips, np.tile([[cx, 100]], (34, 1))])) / 2.0
def face():
    m = np.zeros((W, W), np.uint8); cv2.ellipse(m, (cx, 120), (80, 120), 0, 0, 360, 1, -1); return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
core = np.zeros((W, W), np.uint8); cv2.ellipse(core, (cx, 186), (14, 12), 0, 0, 360, 1, -1); core = core > 0
def spot(v, ax=(20, 17), y=187):
    m = face(); a = np.zeros((W, W), np.uint8); cv2.ellipse(a, (cx, y), ax, 0, 0, 360, 1, -1); m[a > 0] = v; return m
f = lambda m: E._mouth_is_face(m, pts, 128)
m = face(); check("a shut mouth: the map is handed back untouched", f(m) is m)
for v in (0.05, 0.3, 0.6): r = f(spot(v)); check("an open mouth the net gives %.2f: face again" % v, r[core].min() > .98, round(float(r[core].min()), 2))
r = f(spot(0.2, (24, 24), 192)); check("wide open, lower than the lips' outline: face again", r[core].min() > .98)
for n, a, b, t in (("a bar to the side", (cx, 186), (255, 235), 20), ("a finger from below", (cx, 186), (cx + 8, 255), 16), ("a thin spoon", (cx, 186), (255, 200), 9), ("a cup from below", (cx, 215), (cx, 255), 80)):
    m = face(); cv2.line(m, a, b, 0.0, t); r = f(m); check(n + " at the mouth: still an object", np.abs(r - m).max() < 1e-6, round(float(np.abs(r - m).max()), 2))
m = spot(0.3); cv2.line(m, (cx, 186), (255, 235), 0.0, 18); bar = m < 0.01; r = f(m); check("an open mouth WITH a bar in it: the bar stays an object", r[bar].max() < 0.02)
m = face(); cv2.circle(m, (80, 110), 22, 0.0, -1); r = f(m); check("a hand on the cheek, away from the mouth: untouched", r is m)
m = face(); m[:, cx + 34:] = 0.0; m = cv2.GaussianBlur(m, (0, 0), 1.5); pfull = pts.copy(); sel = pts[:33, 0] > (cx + 36) / 2; pts[:33][sel, 0] = (cx + 36) / 2      # a side view: the face ends just past the lips
hol = m < 0.3; r = f(m); check("side view, the hollow under the lip, open to the outside: not filled (no lump)", float((r - m)[hol].max()) < 0.05, round(float((r - m)[hol].max()), 2)); pts[:] = pfull
m = face(); cv2.fillConvexPoly(m, np.int32([[cx + 24, 178], [cx + 66, 110], [cx + 60, 176]]), 0.3); r = f(m); check("a gap beside the cheek that only touches the corner of the lips: left as it was", np.abs(r - m).max() < 1e-6, round(float(np.abs(r - m).max()), 2))
E._P["own_mouth"] = 0; m = spot(.3); check("switched off: the map of 11.2.231", f(m) is m)
# --- a side view is a side view on every frame (_side_offset): 5 points recorded from one kiss in profile, the eyes 8 px apart
base = np.float32([[625, 252], [632, 256], [588, 277], [605, 324], [606, 328]])
rng = np.random.default_rng(1); old, new, pw = [], [], []
for i in range(200):
    k = base.copy(); k[:2] += rng.normal(0, 3.0, (2, 2)); old.append(E._yaw_offset(k)); new.append(E._side_offset(k)); pw.append(E.profile_weight(k))
check("a full profile whose eye points shake by 3 px: read as a side view on every frame", min(new) >= 0.45 and min(pw) == 1.0, (round(min(old), 2), round(min(new), 2)))
check("... which the old reading was not", min(old) < 0.45)
arc = np.float32([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7], [41.5, 92.4], [70.7, 92.2]])
for n, k in (("a front view", arc), ("turned 45 deg", np.float32([[45, 51], [68, 51], [68, 72], [47, 92], [66, 92]])), ("a front view, small in the picture", arc * .2), ("a bowed head, eyes and mouth close", np.float32([[38, 60], [73, 60], [56, 75], [42, 78], [70, 78]]))):
    check(n + ": the reading is the old one", E._side_offset(k) == E._yaw_offset(k), round(E._side_offset(k), 2))
# --- two side views that part: the kiss rule stays for as long as the other head is in the crop
import ast; src = open(sys.argv[1] + "/core_pipeline.py").read(); L = src.splitlines(True); ns = {"_E": E, "np": np, "cv2": cv2, "logging": logging, "FRONT_TREND": False, "_FRONT_NOW": {}}
for q in ast.parse(src).body:
    if isinstance(q, (ast.FunctionDef, ast.ClassDef)):
        try: exec("".join(L[(q.decorator_list[0].lineno if getattr(q, "decorator_list", None) else q.lineno) - 1:q.end_lineno]), ns)
        except Exception: pass
lm = lambda x: np.float32(np.random.default_rng(2).uniform([x, 200], [x + 100, 340], (106, 2)))
rec = lambda x, **k: dict(bbox=np.float32([x, 200, x + 100, 340]), kps=base, lmk=lm(x), det=True, **k)
pi = ns["_partner_info"]; H = ns["_SideHold"](); H.near[7] = {0, 1}
r = H.apply({0: rec(100), 1: rec(220)}, 7); check("just parted, 0.2 of a face between them: still partners", len(pi(r, 0)) == 1 and len(pi(r, 1)) == 1)
r = H.apply({0: rec(100), 1: rec(245)}, 7); check("0.45 of a face apart: no longer", not pi(r, 0))
check("two faces near each other that never touched: no partners", not pi({0: rec(100), 1: rec(220)}, 0))
print("%d failed" % fails); sys.exit(1 if fails else 0)
