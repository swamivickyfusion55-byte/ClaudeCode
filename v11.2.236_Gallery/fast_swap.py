"""v11.2.233 (SDOS-233): the swap network, the same result in about two thirds of the time.

94 % of the swap network's time is spent in 3x3 convolutions with up to 1024 channels, and those already run at the processor's limit: another runtime does not help. The
Winograd form F(4,3) of such a convolution gives the same numbers with a quarter of the multiplications. ONNX Runtime does not use it here, so the network file is rewritten
once, in standard ONNX operations and with the same trained weights: 13 of its 20 convolutions (many channels, a small map: where it was measured to be quicker).

Nothing is taken on trust: before it is used the rewritten network is run against the original on the spot. It is used only when every value agrees within MAX_DIFF (a tenth of
one grey step) and it is at least 10 % quicker on this machine; else, or on any error, or with too little memory or disk, the original stays. PHOENIX_FAST_SWAP=0 switches it off."""
import logging
import os
import time

import numpy as np

MAX_DIFF = 0.0004             # of a picture value 0..1
MIN_CH, MAX_SIDE, MIN_SIDE = 512, 64, 8
NEED_MEM_MB, NEED_DISK_GB = 6000.0, 8.0
VERSION = "w1"

_G = np.array([[1 / 4, 0, 0], [-1 / 6, -1 / 6, -1 / 6], [-1 / 6, 1 / 6, -1 / 6], [1 / 24, 1 / 12, 1 / 6], [1 / 24, -1 / 12, 1 / 6], [0, 0, 1]])
_B = np.array([[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0], [0, 4, -4, -1, 1, 0], [0, -2, -1, 2, 1, 0], [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1]], float)
_A = np.array([[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0], [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1]], float)


def _rewrite(src, dst, shapes):
    """Write dst (.onnx, its large weights beside it in dst + '.bin'); returns the number of layers rewritten. One layer's weights in memory at a time."""
    import onnx
    from onnx import helper as H, numpy_helper as N, shape_inference as SI
    m = onnx.load(src)
    g = m.graph
    for i in g.input:
        if i.name in shapes:
            for d, v in zip(i.type.tensor_type.shape.dim, shapes[i.name]):
                d.ClearField("dim_param")
                d.dim_value = int(v)
    dims = {}
    for q in list(SI.infer_shapes(m).graph.value_info) + list(g.input):
        dims[q.name] = [d.dim_value for d in q.type.tensor_type.shape.dim]
    ini, use = {i.name: i for i in g.initializer}, {}
    for nd in g.node:
        for i in nd.input:
            use[i] = use.get(i, 0) + 1
    new, out, drop, k = [], [], set(), 0

    def const(name, a):
        new.append(N.from_array(np.asarray(a), name))
        return name
    const("wg_T", np.einsum("ik,jl->ijkl", _B, _B).reshape(36, 1, 6, 6).astype(np.float32))
    const("wg_V", np.einsum("ki,lj->ijkl", _A, _A).reshape(36, 1, 4, 4).astype(np.float32))
    with open(dst + ".bin", "wb") as fb:
        for nd in g.node:
            at = {a.name: H.get_attribute_value(a) for a in nd.attribute}
            x = dims.get(nd.input[0]) if nd.input else None
            pads = list(at.get("pads", [0] * 4))
            ok = (nd.op_type == "Conv" and nd.input[1] in ini and list(ini[nd.input[1]].dims)[2:] == [3, 3] and list(at.get("strides", [1, 1])) == [1, 1]
                  and at.get("group", 1) == 1 and list(at.get("dilations", [1, 1])) == [1, 1] and pads in ([1] * 4, [0] * 4) and at.get("auto_pad", b"NOTSET") == b"NOTSET"
                  and x is not None and len(x) == 4 and x[0] == 1 and all(v > 0 for v in x))
            if ok:
                p = pads[0]
                h, w = x[2] + 2 * p - 2, x[3] + 2 * p - 2
                co, ci = list(ini[nd.input[1]].dims)[:2]
                ok = h % 4 == 0 and w % 4 == 0 and min(h, w) >= MIN_SIDE and max(h, w) <= MAX_SIDE and min(ci, co) >= MIN_CH
            if not ok:
                out.append(nd)
                continue
            t = "wg%d_" % k
            k += 1
            W = N.to_array(ini[nd.input[1]]).astype(np.float64)
            F = np.einsum("ik,ockl,jl->ijoc", _G, W, _G, optimize=True).reshape(36 * co, ci, 1, 1).astype("<f4")
            fb.write(b"\0" * (-fb.tell() % 65536))                       # (mapped by page)
            ref = onnx.TensorProto()
            ref.name, ref.data_type, ref.data_location = t + "F", 1, onnx.TensorProto.EXTERNAL
            ref.dims.extend(F.shape)
            for a, b in (("location", os.path.basename(dst) + ".bin"), ("offset", str(fb.tell())), ("length", str(F.nbytes))):
                e = ref.external_data.add()
                e.key, e.value = a, b
            F.tofile(fb)
            del W, F
            new.append(ref)
            th, tw = h // 4, w // 4
            bias = len(nd.input) > 2 and nd.input[2]
            out += [H.make_node("Reshape", [nd.input[0], const(t + "a", np.int64([ci, 1, x[2], x[3]]))], [t + "1"]),
                    H.make_node("Conv", [t + "1", "wg_T"], [t + "2"], kernel_shape=[6, 6], strides=[4, 4], pads=[p] * 4),
                    H.make_node("Transpose", [t + "2"], [t + "3"], perm=[1, 0, 2, 3]),
                    H.make_node("Reshape", [t + "3", const(t + "b", np.int64([1, 36 * ci, th, tw]))], [t + "4"]),
                    H.make_node("Conv", [t + "4", t + "F"], [t + "5"], kernel_shape=[1, 1], group=36),
                    H.make_node("Reshape", [t + "5", const(t + "c", np.int64([36, co, th, tw]))], [t + "6"]),
                    H.make_node("Transpose", [t + "6"], [t + "7"], perm=[1, 0, 2, 3]),
                    H.make_node("ConvTranspose", [t + "7", "wg_V"], [t + "8"], kernel_shape=[4, 4], strides=[4, 4]),
                    H.make_node("Reshape", [t + "8", const(t + "d", np.int64([1, co, h, w]))], [t + "9" if bias else nd.output[0]])]
            if bias:
                out.append(H.make_node("Add", [t + "9", const(t + "e", N.to_array(ini[nd.input[2]]).reshape(1, -1, 1, 1))], [nd.output[0]]))
            for q in nd.input[1:]:
                if q and use[q] == 1:
                    drop.add(q)
    keep = [i for i in g.initializer if i.name not in drop] + new
    del g.node[:]
    g.node.extend(out)
    del g.initializer[:]
    g.initializer.extend(keep)
    kv = [i for i in g.input if i.name not in drop]
    del g.input[:]
    g.input.extend(kv)
    with open(dst, "wb") as f:
        f.write(m.SerializeToString())
    return k


def _files(src):
    """The rewritten network's place: beside the other downloaded models, named after the original's size and this version."""
    name = "swap_fast_%s_%d.onnx" % (VERSION, os.path.getsize(src))
    for d in (os.environ.get("PHOENIX_MODEL_DIR", ""), "/data/phoenix_models", os.path.expanduser("~/.phoenix_models"), "/tmp/phoenix_models"):
        if not d:
            continue
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK):
                return os.path.join(d, name)
        except Exception:
            continue
    return None


def _ms(sess, feeds, n=3):
    sess.run(None, feeds)
    t = []
    for _ in range(n):
        a = time.perf_counter()
        y = sess.run(None, feeds)[0]
        t.append(time.perf_counter() - a)
    return min(t) * 1000.0, y


def cpu_line():
    """The processor, for the log: AMX would allow a much quicker form of the networks (SDOS-233)."""
    try:
        txt = open("/proc/cpuinfo").read()
        nm = next((l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith("model name")), "unknown")
        fl = next((l for l in txt.splitlines() if l.startswith("flags")), "").split()
        return "%s · AVX2 %s · AVX512 %s · AMX %s" % (nm, *("yes" if f in fl else "no" for f in ("avx2", "avx512f", "amx_bf16")))
    except Exception:
        return "not readable"


def prepare(swapper, make_options, mem=None):
    """Give `swapper` (insightface INSwapper) the rewritten network if it proves itself here. Never raises; asked once per loaded network. Returns True when it is in use."""
    if hasattr(swapper, "_fast_swap"):
        return bool(swapper._fast_swap)
    swapper._fast_swap = False
    if os.environ.get("PHOENIX_FAST_SWAP", "1").strip().lower() in ("0", "false", "no", "off"):
        logging.info("FAST-SWAP: off (PHOENIX_FAST_SWAP=0)")
        return False
    tmp, dst, bad = None, None, False
    t0 = time.perf_counter()
    try:
        import shutil
        import onnxruntime as ort
        logging.info("CPU: %s", cpu_line())
        src = getattr(swapper, "model_file", None)
        old = swapper.session
        if not src or not os.path.isfile(str(src)):
            raise RuntimeError("the network's file is not known")
        if mem is not None:
            u, l = mem()
            if u is not None and l is not None and l - u < NEED_MEM_MB:
                raise RuntimeError("only %.1f GB of memory free" % ((l - u) / 1024.0))
        dst = _files(src)
        if dst is None:
            raise RuntimeError("no writable model folder")
        shapes = {i.name: [int(v) if isinstance(v, int) else 1 for v in i.shape] for i in old.get_inputs()}
        if not (os.path.isfile(dst) and os.path.isfile(dst + ".bin")):
            if shutil.disk_usage(os.path.dirname(dst)).free / 1e9 < NEED_DISK_GB:
                raise RuntimeError("too little free disk")
            tmp = os.path.join(os.path.dirname(dst), "build_%d" % os.getpid())
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            q = os.path.join(tmp, os.path.basename(dst))
            if _rewrite(src, q, shapes) < 1:
                raise RuntimeError("no layer to rewrite")
            os.replace(q + ".bin", dst + ".bin")
            os.replace(q, dst)
        so = make_options()
        if so is None:
            so = ort.SessionOptions()
        so.log_severity_level = 3
        bad = True                                                       # from here a failure may be the file's: it is written anew next time
        new = ort.InferenceSession(dst, sess_options=so, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(7)
        worst = 0.0
        for n in range(2):                                               # a smooth picture and a rough one
            feeds = {}
            for name, s in shapes.items():
                if len(s) == 4:
                    yy, xx = np.mgrid[0:s[2], 0:s[3]] / float(s[2])
                    a = np.stack([0.5 + 0.35 * np.sin(5 * xx + c + n) * np.cos(4 * yy - c) for c in range(s[1])])[None]
                    feeds[name] = np.clip(a + rng.normal(0, 0.02 + 0.2 * n, s), 0, 1).astype(np.float32)
                else:
                    v = rng.normal(size=s)
                    feeds[name] = (v / np.linalg.norm(v)).astype(np.float32)
            a_ms, a = _ms(old, feeds)
            b_ms, b = _ms(new, feeds)
            worst = max(worst, float(np.abs(a - b).max())) if a.shape == b.shape and np.isfinite(b).all() else 9.0
        if worst > MAX_DIFF:
            raise RuntimeError("its result differs by %.5f" % worst)
        bad = False
        if b_ms > 0.9 * a_ms:
            raise RuntimeError("not quicker on this machine (%.0f against %.0f ms)" % (b_ms, a_ms))
        swapper.session = new
        swapper._fast_swap = True
        logging.info("FAST-SWAP: on - the same network in %.0f ms instead of %.0f ms a face; largest difference %.6f of 1 (a grey step is 0.0039) · ready in %.1fs (SDOS-233)",
                     b_ms, a_ms, worst, time.perf_counter() - t0)
        return True
    except Exception as e:
        logging.info("FAST-SWAP: not used, the original network stays (%s: %s) · %.1fs", type(e).__name__, str(e)[:200], time.perf_counter() - t0)
        if bad:
            for f in (dst, dst + ".bin"):
                try:
                    os.remove(f)
                except Exception:
                    pass
        return False
    finally:
        if tmp:
            try:
                import shutil
                shutil.rmtree(tmp, ignore_errors=True)
            except Exception:
                pass
