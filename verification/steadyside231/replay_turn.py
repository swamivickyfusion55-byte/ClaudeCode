"""replay_turn.py PACK JOB:SLOT:CLIP_gt.npz ...: the turned-away decision on what jobs recorded (trace.json): the frames on which the own face is given back, at which true turn."""
import json, sys, types, numpy as np, logging
g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
P = sys.argv[1]; sys.path.insert(0, P); import swap_engine as E
src = open(P + "/core_pipeline.py").read(); a = src.index("_TURN_GATE = {} "); b = src.index('_TURN_STATS = {"read": 0,'); ns = {"_E": E, "np": np, "logging": logging}; exec(src[a:b], ns)
for spec in sys.argv[2:]:
    job, slot, gt = spec.split(":"); slot = int(slot); t = [p for p in json.load(open("/tmp/claude-0/bench_work/%s/trace.json" % job))["paint"] if p["slot"] == slot]; Y = np.abs(np.load(gt)["yaw"])
    tl = [(p["g"], {"turn_yaw": p["yaw"], "kps": np.float32(p["kps"]), "bbox": np.float32(p["bbox"]), "det": p["det"]}) for p in t]; ns["_TURN_GATE"].clear()
    w = np.array([ns["_turn_gate"](slot, g, tl, 30.0) for g, _ in tl]); G = [g for g, _ in tl]; off = [g for g, v in zip(G, w) if v < .02]; h = min(slot, Y.shape[1] - 1)
    print(job, "person", slot, "(true turn up to %.0f)" % Y[:, h].max(), "| own face back on", len(off), "frames", ("%d-%d, true turn %.0f / %.0f" % (off[0], off[-1], Y[off[0]][h], Y[off[-1]][h])) if off else "", "| sum of changes %.1f, largest %.2f" % (np.abs(np.diff(w)).sum(), np.abs(np.diff(w)).max()))
