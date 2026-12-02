import sys, types
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception
g_.Blocks = g_.Interface = g_.Row = g_.Column = object; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: "/tmp/claude-0/swapmodel/inswapper_128.onnx"; sys.modules["huggingface_hub"] = hf
P, IMG = sys.argv[1:3]
sys.path.insert(0, P)
import logging; logging.disable(logging.CRITICAL)
import phoenix_api_adapter as ad
out = ad.api_detect_video_frame(IMG, 0)
print("message:", out[1]); print("crops:", sum(1 for x in out[2:] if x is not None))
