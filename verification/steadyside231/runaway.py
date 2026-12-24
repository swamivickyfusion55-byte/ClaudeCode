"""runaway.py PACK STEPS.pkl CLIP.mp4: what the side-view carry does when the detector's reading of the FRONT or BEHIND person really goes elsewhere (the person walks off, a cut nobody
noticed, the track moves to another face): the recorded kiss with everything of one person shifted from frame 80 on. How long does the carried face stay in the old place?"""
import sys, pickle, ast, types, numpy as np, cv2, logging; logging.disable(50)
PACK, PK, CLIP = sys.argv[1:4]
g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, PACK); import swap_engine as E
src = open(PACK + "/core_pipeline.py").read(); L = src.splitlines(True); want = {"_hh_head", "_hh_cover", "_hh_apply", "_hh_flow", "_hh_sim_fit", "_hh_compose", "_side_flow", "_SideHold", "_front_relations", "_bbox_iou"}
ns = {"_E": E, "np": np, "cv2": cv2, "logging": logging, "FRONT_TREND": False, "_FRONT_MEM": {}, "_FRONT_STATS": {}}
for n in ast.parse(src).body:
    if getattr(n, "name", None) in want: exec("".join(L[n.lineno - 1:n.end_lineno]), ns)
S = pickle.load(open(PK, "rb")); cap = cv2.VideoCapture(CLIP); fr = []
while True:
    ok, f = cap.read()
    if not ok: break
    fr.append(f)
def shift(r, d):
    r = dict(r)
    for k in ("kps", "lmk"): r[k] = r[k] + np.float32(d)
    r["bbox"] = r["bbox"] + np.float32([d[0], d[1], d[0], d[1]]); return r
for name, who, d in (("person behind jumps 400 px away", 0, (-400, 0)), ("person in front jumps 400 px away", 1, (400, 0)), ("both jump 300 px (an unnoticed cut)", 2, (300, 60)), ("person behind 120 px off (0.8 of a face)", 0, (-120, 0))):
    H = ns["_SideHold"](); bad = 0; worst = 0
    for g, recs, cut in S:
        if g >= len(fr): break
        r = {q: (shift(x, d) if g >= 80 and who in (q, 2) else x) for q, x in recs.items()}; H.step(g, fr[g], r); ov = H.over.get(g) or {}
        if g >= 80:
            o = max([np.linalg.norm(ov[q][0].mean(0) - r[q]["kps"].mean(0)) / (r[q]["bbox"][2] - r[q]["bbox"][0]) for q in ov if q in r] or [0]); bad += o > 0.6; worst = max(worst, o)
    print("%-45s painted more than 0.6 face widths from the reading on %d frames, worst %.1f" % (name, bad, worst))
