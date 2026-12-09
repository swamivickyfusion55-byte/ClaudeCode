import sys, types, json, os, time
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception
g_.Blocks = g_.Interface = g_.Row = g_.Column = object; sys.modules["gradio"] = g_
FAILS = int(os.environ.get("DL_FAILS", "0")); calls = {"n": 0}
def _dl(*a, **k):
    calls["n"] += 1
    if calls["n"] <= FAILS: raise OSError("429 Too Many Requests (stub)")
    return "/tmp/claude-0/swapmodel/inswapper_128.onnx"
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = _dl; sys.modules["huggingface_hub"] = hf
os.environ["PHOENIX_PERSISTENT_ROOT"] = sys.argv[3]; os.environ["PHOENIX_PERSISTENT_OUTPUT_DIR"] = sys.argv[3] + "/out"
sys.path.insert(0, sys.argv[1])
import logging; logging.disable(logging.CRITICAL)
import phoenix_api_adapter as ad
# what app 1.2.73 sends (optionsJson with Ultra + the 3D settings), as the Space's submit endpoint receives it
settings = {"quality": "Ultra", "res": "720p (HD)", "fps": 30, "secs": 60, "face_mode": "1 face", "effect_3d": "look_depth", "effect_3d_strength": "extra strong",
            "effect_3d_blur": "light", "effect_3d_ai": "on", "effect_3d_motion": "orbit", "client_token": "abcdef0123456789abcdef"}
r = ad.api_submit_video(sys.argv[2] + "/tiny.mp4", sys.argv[2] + "/face.jpg", None, None, None, json.dumps(settings))
print("submit reply:", json.dumps(r)[:400]); print("download attempts:", calls["n"])
cfg_keys = ad._job_config if hasattr(ad, "_job_config") else None
time.sleep(1)
