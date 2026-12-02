import sys, json, time
sys.path.insert(0, "/home/user/ClaudeCode/v11.2.217_Depth3D")
import logging; logging.basicConfig(level=logging.WARNING)
import depth3d as D
src, dst, mode = sys.argv[1:4]
print(json.dumps(D.apply_file(src, dst, mode)))
