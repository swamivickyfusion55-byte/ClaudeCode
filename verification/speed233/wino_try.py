"""wino_try.py: one 3x3 convolution (1024 -> 1024 channels, 32x32: the swap network's main layer) as it is, and as Winograd F(4,3) / F(2,3) written with standard ONNX operations, three ways to do the products."""
import numpy as np, onnx, onnxruntime as o, time, sys
from onnx import helper as H, numpy_helper as N, TensorProto as TP
def mats(m):
    if m == 4:
        G = np.array([[1/4,0,0],[-1/6,-1/6,-1/6],[-1/6,1/6,-1/6],[1/24,1/12,1/6],[1/24,-1/12,1/6],[0,0,1]]); B = np.array([[4,0,-5,0,1,0],[0,-4,-4,1,1,0],[0,4,-4,-1,1,0],[0,-2,-1,2,1,0],[0,2,-1,-2,1,0],[0,4,0,-5,0,1]], float); A = np.array([[1,1,1,1,1,0],[0,1,-1,2,-2,0],[0,1,1,4,4,0],[0,1,-1,8,-8,1]], float)
    else: G = np.array([[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]]); B = np.array([[1,0,-1,0],[0,1,1,0],[0,-1,1,0],[0,-1,0,1]], float); A = np.array([[1,1,1,0],[0,1,-1,1]], float)
    return G, B, A
def build(W, n, mode, m):
    co, ci = W.shape[:2]; X = H.make_tensor_value_info("x", TP.FLOAT, [1, ci, n, n]); Y = H.make_tensor_value_info("y", TP.FLOAT, [1, co, n, n]); I = []; L = []
    c = lambda name, a: (I.append(N.from_array(np.asarray(a), name)), name)[1]
    if mode == "conv": L.append(H.make_node("Conv", ["x", c("W", W)], ["y"], kernel_shape=[3, 3], pads=[1] * 4))
    else:
        G, B, A = mats(m); a = m + 2; K = a * a; t = n // m; F = np.einsum("ik,ockl,jl->ijoc", G, W.astype(np.float64), G).reshape(K, co, ci).astype(np.float32)
        T = np.einsum("ik,jl->ijkl", B, B).reshape(K, 1, a, a).astype(np.float32); V = np.einsum("ki,lj->ijkl", A, A).reshape(K, 1, m, m).astype(np.float32)
        L.append(H.make_node("Reshape", ["x", c("s0", np.int64([ci, 1, n, n]))], ["x1"])); L.append(H.make_node("Conv", ["x1", c("T", T)], ["u"], kernel_shape=[a, a], strides=[m, m], pads=[1] * 4))      # ci,K,t,t
        if mode == "matmul":
            L += [H.make_node("Reshape", ["u", c("s1", np.int64([ci, K, t * t]))], ["u1"]), H.make_node("Transpose", ["u1"], ["u2"], perm=[1, 2, 0]), H.make_node("Split", ["u2"], ["p%d" % k for k in range(K)], axis=0)]
            for k in range(K): L += [H.make_node("MatMul", ["p%d" % k, c("F%d" % k, F[k].T.copy())], ["q%d" % k])]
            L += [H.make_node("Concat", ["q%d" % k for k in range(K)], ["v"], axis=0), H.make_node("Transpose", ["v"], ["v1"], perm=[2, 0, 1]), H.make_node("Reshape", ["v1", c("s2", np.int64([co, K, t, t]))], ["v2"])]
        elif mode == "group":
            L += [H.make_node("Transpose", ["u"], ["u1"], perm=[1, 0, 2, 3]), H.make_node("Reshape", ["u1", c("s1", np.int64([1, K * ci, t, t]))], ["u2"]), H.make_node("Conv", ["u2", c("F", F.reshape(K * co, ci, 1, 1))], ["v"], kernel_shape=[1, 1], group=K), H.make_node("Reshape", ["v", c("s2", np.int64([K, co, t, t]))], ["v1"]), H.make_node("Transpose", ["v1"], ["v2"], perm=[1, 0, 2, 3])]
        L += [H.make_node("ConvTranspose", ["v2", c("V", V)], ["w"], kernel_shape=[m, m], strides=[m, m]), H.make_node("Reshape", ["w", c("s3", np.int64([1, co, n, n]))], ["y"])]
    g = H.make_graph(L, "g", [X], [Y], I); M = H.make_model(g, opset_imports=[H.make_opsetid("", 11)]); M.ir_version = 8; return M
if __name__ == "__main__":
    rng = np.random.default_rng(0); ref = None
    for ci, co, n in ((1024, 1024, 32), (512, 256, 128)):
        W = rng.normal(0, .02, (co, ci, 3, 3)).astype(np.float32); x = rng.normal(size=(1, ci, n, n)).astype(np.float32)
        for mode, m in (("conv", 0), ("matmul", 4), ("group", 4), ("matmul", 2)):
            M = build(W, n, mode, m); so = o.SessionOptions(); so.intra_op_num_threads = 2; so.add_session_config_entry("session.intra_op.allow_spinning", "0"); p = "/tmp/claude-0/s/646435861116/scratchpad/_w.onnx"; onnx.save(M, p); s = o.InferenceSession(p, so, providers=["CPUExecutionProvider"]); s.run(None, {"x": x}); T = []
            for _ in range(8): t = time.perf_counter(); y = s.run(None, {"x": x})[0]; T.append(time.perf_counter() - t)
            if mode == "conv": ref = y
            print("%4d->%4d %3d  %-7s F(%d,3)  %6.1f ms   error %.1e of the values' size" % (ci, co, n, mode, m, np.median(T) * 1000, np.abs(y - ref).max() / ref.std()), flush=True)
