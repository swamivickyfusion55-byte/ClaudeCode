"""rt_bench.py ENGINE REFDIR [k=v]: ms per call of each model on 2 CPUs, and how far its answer is from the reference engine's (saved in REFDIR by `ort save`). ENGINE: ort | ov."""
import sys, os, time, glob, json, numpy as np
ENG, REF = sys.argv[1:3]; KW = dict(a.split("=", 1) for a in sys.argv[3:]); os.makedirs(REF, exist_ok=True); S = "/tmp/claude-0/s/646435861116/scratchpad"
B = "/root/.insightface/models/buffalo_l/"; M = {"swap": "/tmp/claude-0/swapmodel/inswapper_128.onnx", "detect": B + "det_10g.onnx", "identity": B + "w600k_r50.onnx", "occlusion": S + "/models/xseg_2.onnx", "outline": B + "2d106det.onnx", "turn": B + "1k3d68.onnx"}
rng = np.random.default_rng(0); img = lambda n, c, lo, hi: (rng.uniform(lo, hi, (1, c, n, n))).astype(np.float32)
I = np.load(S + "/speed_inputs.npz") if os.path.exists(S + "/speed_inputs.npz") else {}
only = KW.get("only", "").split(",") if KW.get("only") else M; res = {}
for n in only:
    p = M[n]; feeds = {k.split("|")[1]: I[k] for k in I.files if k.startswith(n + "|")}
    if ENG == "ort":
        import onnxruntime as o; so = o.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1; so.graph_optimization_level = o.GraphOptimizationLevel.ORT_ENABLE_ALL; so.add_session_config_entry("session.intra_op.allow_spinning", "0"); t = time.time(); s = o.InferenceSession(p, so, providers=["CPUExecutionProvider"]); tl = time.time() - t
        run = lambda: s.run(None, feeds); ver = "onnxruntime " + o.__version__
    else:
        sys.modules['openvino_telemetry'] = None      # it calls google-analytics.com
        import openvino as ov; c = ov.Core(); t = time.time(); m = c.read_model(p); m.reshape({k: list(v.shape) for k, v in feeds.items()}); cfg = {"INFERENCE_NUM_THREADS": 2, "NUM_STREAMS": 1, "PERFORMANCE_HINT": "LATENCY", "ENABLE_HYPER_THREADING": True, "ENABLE_CPU_PINNING": False, "INFERENCE_PRECISION_HINT": KW.get("prec", "f32")}
        cm = c.compile_model(m, "CPU", cfg); tl = time.time() - t; rq = cm.create_infer_request(); outs = [x for x in cm.outputs]
        run = lambda: [np.array(rq.infer(feeds)[x]) for x in outs]; ver = "openvino " + ov.__version__[:12]
    run(); T = []; t0 = time.time()
    while len(T) < 4 or (time.time() - t0 < 4 and len(T) < 40): t = time.perf_counter(); y = run(); T.append(time.perf_counter() - t)
    f = REF + "/" + n + ".npz"
    if KW.get("save"): np.savez(f, *y); d = 0.0
    else:
        r = np.load(f); d = max(float(np.abs(a - r["arr_%d" % i]).max()) for i, a in enumerate(y)) if len(r.files) == len(y) and all(a.shape == r["arr_%d" % i].shape for i, a in enumerate(y)) else -1
    res[n] = np.median(T) * 1000; print("%-32s %-10s %7.0f ms  (load %.1f s)  largest difference %.6f" % (ver + " " + " ".join(sys.argv[3:]), n, res[n], tl, d), flush=True)
