"""try_fast.py PACK [mem]: prepare() on the real network: speed, memory, and whether real face crops come out as the very same 8-bit picture."""
import sys, os, time, logging, resource, numpy as np, gc; logging.basicConfig(level=20, format="%(message)s"); sys.path.insert(0, sys.argv[1]); import fast_swap as FS, onnxruntime as o, insightface, cv2, space_health as SH
def so():
    q = o.SessionOptions(); q.intra_op_num_threads = 2; q.inter_op_num_threads = 1; q.add_session_config_entry("session.intra_op.allow_spinning", "0"); return q
rss = lambda: int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9
sw = insightface.model_zoo.get_model("/tmp/claude-0/swapmodel/inswapper_128.onnx", providers=["CPUExecutionProvider"], sess_options=so()); old = sw.session; print("before: %.1f GB" % rss())
from insightface.app import FaceAnalysis; fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640)); S = "/tmp/claude-0/s/646435861116/scratchpad/"
src = fa.get(cv2.imread("/home/user/ClaudeCode/verification/fastrestore/src_a.jpg"))[0]; C = []
for c, i in (("mv/mouth.mp4", 30), ("om/prof.mp4", 30), ("om/dark.mp4", 5), ("mv/smooch.mp4", 40), ("om/bar_choc.mp4", 5)):
    v = cv2.VideoCapture(S + c); v.set(1, i); f = v.read()[1]
    for q in fa.get(f): C.append((f, q, sw.get(f, q, src, paste_back=False)[0]))
print("used:", FS.prepare(sw, so, SH.memory), "| asked again:", FS.prepare(sw, so, SH.memory)); del old; gc.collect(); d = [np.abs(sw.get(f, q, src, paste_back=False)[0].astype(int) - r) for f, q, r in C]
print("%d real faces: %d of %d values differ, by at most %d grey step" % (len(C), sum(int((x > 0).sum()) for x in d), sum(x.size for x in d), max(int(x.max()) for x in d))); print("after: %.1f GB, peak %.1f GB" % (rss(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
