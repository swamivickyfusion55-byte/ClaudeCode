"""slots_check.py PACK: the face object the paste step uses accepts the attributes the pipeline sets on it (a missing slot crashed a job once)."""
import sys, types, numpy as np
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, sys.argv[1]); import logging; logging.disable(logging.CRITICAL)
import swap_engine as E
f = E.PredictedFace(np.zeros(4), np.zeros((5, 2)), None, None, 0.5); bad = []
for a in ("_track", "_partners", "_hid", "_erase_on", "_turn_yaw_now"):
    try: setattr(f, a, 1)
    except AttributeError: bad.append(a)
print("PASS every attribute settable" if not bad else "FAIL cannot set: %s" % bad); sys.exit(1 if bad else 0)
