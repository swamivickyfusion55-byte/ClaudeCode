"""unit233.py PACK: the fast swap network must never harm a job: every way it can go wrong leaves the original in place. A small stand-in network (one 512-channel layer) for speed."""
import sys, os, tempfile, logging, numpy as np; sys.path.insert(0, sys.argv[1]); logging.disable(50); import fast_swap as FS, onnx, onnxruntime as o; from onnx import helper as H, numpy_helper as N
fails = 0
def check(n, ok, info=None):
    global fails; print(("PASS " if ok else "FAIL ") + n + ("  [%s]" % (info,) if info is not None else "")); fails += (not ok)
D = tempfile.mkdtemp(); os.environ["PHOENIX_MODEL_DIR"] = D + "/m"; rng = np.random.default_rng(0); C = 512
def net(path, n=32, pads=1, bias=True):
    T = onnx.TensorProto.FLOAT; I = [N.from_array(rng.normal(0, .05, (C, 3, 1, 1)).astype(np.float32), "a"), N.from_array(rng.normal(0, .02, (C, C, 3, 3)).astype(np.float32), "w"), N.from_array(rng.normal(0, 1, C).astype(np.float32), "b"), N.from_array(rng.normal(0, .02, (3, C, 1, 1)).astype(np.float32), "c")]
    g = H.make_graph([H.make_node("Conv", ["target", "a"], ["x"], kernel_shape=[1, 1]), H.make_node("Conv", ["x", "w"] + (["b"] if bias else []), ["y"], kernel_shape=[3, 3], pads=[pads] * 4), H.make_node("Conv", ["y", "c"], ["out"], kernel_shape=[1, 1])], "g", [H.make_tensor_value_info("target", T, [1, 3, n, n])], [H.make_tensor_value_info("out", T, None)], I)
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 11)]); m.ir_version = 8; onnx.save(m, path)
def so(): q = o.SessionOptions(); q.intra_op_num_threads = 2; return q
class Sw:
    def __init__(s, p): s.model_file = p; s.session = o.InferenceSession(p, so(), providers=["CPUExecutionProvider"])
run = lambda s, x: s.session.run(None, {"target": x})[0]
for n, pads, bias in ((32, 1, True), (34, 0, False), (64, 1, False)):
    p = D + "/n%d_%d.onnx" % (n, pads); net(p, n, pads, bias); q = D + "/r%d.onnx" % n; k = FS._rewrite(p, q, {"target": [1, 3, n, n]}); x = rng.normal(size=(1, 3, n, n)).astype(np.float32); a = run(Sw(p), x); b = o.InferenceSession(q, so(), providers=["CPUExecutionProvider"]).run(None, {"target": x})[0]
    check("%d px, padding %d, bias %s: rewritten, the same numbers" % (n, pads, bias), k == 1 and a.shape == b.shape and np.abs(a - b).max() < 2e-4 * a.std(), "%.1e" % (np.abs(a - b).max() / a.std()))
net(D + "/n30.onnx", 30); check("a map size that does not divide by 4: left alone", FS._rewrite(D + "/n30.onnx", D + "/r30.onnx", {"target": [1, 3, 30, 30]}) == 0)
p = D + "/n32_1.onnx"; ms0 = FS._ms; fast = lambda sess, f, n=3: ((1.0 if "wg" in str(sess._model_path) or "swap_fast" in str(sess._model_path) else 2.0), sess.run(None, f)[0]); FS._ms = fast
def case(name, want, before=lambda: None, after=lambda: None, mem=None):
    before(); s = Sw(p); old = s.session; r = FS.prepare(s, so, mem); x = rng.uniform(size=(1, 3, 32, 32)).astype(np.float32); check(name, r is want and (s.session is not old) is want and np.isfinite(run(s, x)).all()); after(); return s
FS.NEED_DISK_GB = 0.1
s = case("all well: used", True); check("asked again: answered at once, still used", FS.prepare(s, so) is True); files = os.listdir(D + "/m"); check("no half-built folder left", len(files) == 2 and not any(f.startswith("build") for f in files), files)
case("switched off", False, lambda: os.environ.update(PHOENIX_FAST_SWAP="0"), lambda: os.environ.pop("PHOENIX_FAST_SWAP"))
case("too little memory", False, mem=lambda: (12000.0, 15000.0))
FS._ms = lambda sess, f, n=3: (2.0, sess.run(None, f)[0]); case("not quicker here", False); check("... its file is kept", len(os.listdir(D + "/m")) == 2); FS._ms = fast
b = [f for f in os.listdir(D + "/m") if f.endswith(".bin")][0]
def spoil(): w = np.fromfile(D + "/m/" + b, "<f4"); w[::97] *= 1.5; w.tofile(D + "/m/" + b)
case("a damaged weights file (wrong result)", False, spoil); check("... it is removed", len(os.listdir(D + "/m")) == 0); case("... and built anew the next time", True)
case("a cut-off weights file", False, lambda: open(D + "/m/" + b, "r+b").truncate(1000)); check("... it is removed too", len(os.listdir(D + "/m")) == 0)
FS.NEED_DISK_GB = 1e9; case("no disk", False); FS.NEED_DISK_GB = 0.1
class Bad: pass
check("an unknown swapper object: refused, no error", FS.prepare(Bad(), so) is False)
print("%d failed" % fails); sys.exit(fails > 0)
