"""fastconv.py - the 3x3 convolutions of an ONNX network rewritten as Winograd F(4,3), in standard ONNX operations (SDOS-233). The same trained weights, the same result up to
float rounding (about 0.00005 of a value's size), a quarter of the multiplications. Used where it was measured to be quicker: many channels on a small map."""
import numpy as np

_G = np.array([[1/4, 0, 0], [-1/6, -1/6, -1/6], [-1/6, 1/6, -1/6], [1/24, 1/12, 1/6], [1/24, -1/12, 1/6], [0, 0, 1]])
_B = np.array([[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0], [0, 4, -4, -1, 1, 0], [0, -2, -1, 2, 1, 0], [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1]], float)
_A = np.array([[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0], [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1]], float)


def rewrite(path, shapes, min_ch=512, max_side=64, min_side=8):
    """(model bytes without the new weights, {name: weights}, layers rewritten). `shapes`: the fixed input shapes {name: dims}."""
    import onnx
    from onnx import helper as H, numpy_helper as N, shape_inference as SI
    m = onnx.load(path); g = m.graph
    for i in g.input:
        if i.name in shapes:
            for d, v in zip(i.type.tensor_type.shape.dim, shapes[i.name]):
                d.ClearField("dim_param"); d.dim_value = int(v)
    light = onnx.ModelProto(); light.CopyFrom(m)
    dims = {}
    for q in list(SI.infer_shapes(light).graph.value_info) + list(g.input):
        dims[q.name] = [d.dim_value for d in q.type.tensor_type.shape.dim]
    del light
    ini = {i.name: i for i in g.initializer}; use = {}
    for nd in g.node:
        for i in nd.input: use[i] = use.get(i, 0) + 1
    ext, out, done, drop, k = {}, [], [], set(), 0
    T = np.einsum("ik,jl->ijkl", _B, _B).reshape(36, 1, 6, 6).astype(np.float32); V = np.einsum("ki,lj->ijkl", _A, _A).reshape(36, 1, 4, 4).astype(np.float32)
    def const(name, a):
        g.initializer.append(N.from_array(np.asarray(a), name)); return name
    for nd in g.node:
        at = {a.name: H.get_attribute_value(a) for a in nd.attribute}; x = dims.get(nd.input[0]) if nd.input else None
        ok = nd.op_type == "Conv" and nd.input[1] in ini and list(at.get("kernel_shape", [])) == [3, 3] and list(at.get("strides", [1, 1])) == [1, 1] and at.get("group", 1) == 1 \
            and list(at.get("dilations", [1, 1])) == [1, 1] and list(at.get("pads", [0] * 4)) in ([1] * 4, [0] * 4) and x and len(x) == 4 and all(v > 0 for v in x) and x[0] == 1
        if ok:
            p = at["pads"][0] if "pads" in at else 0; h, w = x[2] + 2 * p - 2, x[3] + 2 * p - 2; co, ci = ini[nd.input[1]].dims[:2]
            ok = h % 4 == 0 and w % 4 == 0 and min_side <= min(h, w) and max(h, w) <= max_side and min(ci, co) >= min_ch
        if not ok:
            out.append(nd); continue
        W = N.to_array(ini[nd.input[1]]).astype(np.float64); F = np.einsum("ik,ockl,jl->ijoc", _G, W, _G, optimize=True).reshape(36 * co, ci, 1, 1).astype(np.float32); t = "wg%d_" % k; k += 1; th, tw = h // 4, w // 4
        ext[t + "F"] = F; ref = onnx.TensorProto(); ref.name = t + "F"; ref.data_type = 1; ref.dims.extend(F.shape); ref.data_location = onnx.TensorProto.EXTERNAL
        e = ref.external_data.add(); e.key = "location"; e.value = "in_memory"; g.initializer.append(ref)
        if k == 1: const("wg_T", T); const("wg_V", V)
        y = nd.output[0]
        out += [H.make_node("Reshape", [nd.input[0], const(t + "a", np.int64([ci, 1, x[2], x[3]]))], [t + "1"]),
                H.make_node("Conv", [t + "1", "wg_T"], [t + "2"], kernel_shape=[6, 6], strides=[4, 4], pads=[p] * 4),
                H.make_node("Transpose", [t + "2"], [t + "3"], perm=[1, 0, 2, 3]),
                H.make_node("Reshape", [t + "3", const(t + "b", np.int64([1, 36 * ci, th, tw]))], [t + "4"]),
                H.make_node("Conv", [t + "4", t + "F"], [t + "5"], kernel_shape=[1, 1], group=36),
                H.make_node("Reshape", [t + "5", const(t + "c", np.int64([36, co, th, tw]))], [t + "6"]),
                H.make_node("Transpose", [t + "6"], [t + "7"], perm=[1, 0, 2, 3]),
                H.make_node("ConvTranspose", [t + "7", "wg_V"], [t + "8"], kernel_shape=[4, 4], strides=[4, 4]),
                H.make_node("Reshape", [t + "8", const(t + "d", np.int64([1, co, h, w]))], [y if len(nd.input) < 3 else t + "9"])]
        if len(nd.input) > 2:
            out.append(H.make_node("Add", [t + "9", const(t + "e", N.to_array(ini[nd.input[2]]).reshape(1, -1, 1, 1))], [y]))
            if use[nd.input[2]] == 1: drop.add(nd.input[2])
        if use[nd.input[1]] == 1: drop.add(nd.input[1])
        done.append((nd.input[1], ci, co, h))
    del g.node[:]; g.node.extend(out)
    keep = [i for i in g.initializer if i.name not in drop]; del g.initializer[:]; g.initializer.extend(keep)
    kv = [i for i in g.input if i.name not in drop]; del g.input[:]; g.input.extend(kv)
    return m, ext, done


def session(path, shapes, so, **kw):
    """An onnxruntime session of the rewritten network (CPU)."""
    import onnxruntime as ort
    m, ext, done = rewrite(path, shapes, **kw)
    b = m.SerializeToString(); del m
    names = list(ext); vals = [ort.OrtValue.ortvalue_from_numpy(ext[n]) for n in names]
    if names: so.add_external_initializers(names, vals)
    return ort.InferenceSession(b, so, providers=["CPUExecutionProvider"]), done
