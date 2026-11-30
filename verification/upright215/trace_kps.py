"""trace_kps.py PACK ARGS...: runs bench_pipeline.py with swap_engine.estimate_norm traced (frame, kps centre, eye distance)"""
import sys, runpy, os
PACK = sys.argv[1]
sys.path.insert(0, PACK)
import swap_engine as se, numpy as np
_o = se.estimate_norm
LOG = open(os.environ["TRACE_OUT"], "w")
def tr(kps, image_size=128):
    try:
        import core_pipeline as cp
        g = int(getattr(cp, "_ORDER_NOW", [-1])[0])
        k = np.asarray(kps, np.float32).reshape(-1, 2)[:5]
        LOG.write("%d %d ctr %.0f %.0f eyes %.0f %.0f %.0f %.0f nose %.0f %.0f\n" % (g, image_size, *k.mean(0), *k[0], *k[1], *k[2])); LOG.flush()
    except Exception as e:
        LOG.write("err %s\n" % e)
    return _o(kps, image_size)
se.estimate_norm = tr
sys.argv = ["bench_pipeline.py"] + sys.argv[1:]
runpy.run_path("/home/user/ClaudeCode/verification/fastrestore/bench_pipeline.py", run_name="__main__")
