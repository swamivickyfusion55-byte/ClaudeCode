# bench plugin: trace.py, with the swap network left out (the face's own crop comes back). For the MASK and the PLACEMENT only: neither depends on the swap.
exec(compile(open("/home/user/ClaudeCode/verification/steadyside231/trace.py").read(), "trace.py", "exec"), globals())
import insightface.model_zoo.inswapper as _ISW
from insightface.utils import face_align as _FAL
_g0 = _ISW.INSwapper.get
def _fake_get(self, img, target_face, source_face, paste_back=True):
    if paste_back: return _g0(self, img, target_face, source_face, paste_back=True)
    return _FAL.norm_crop2(img, target_face.kps, self.input_size[0])
_ISW.INSwapper.get = _fake_get

# BLIND=55-105 (with drop=..., which tells the frame number): the detector itself finds nothing at all on those frames, in any pass, zoomed or not
if os.environ.get("BLIND"):
    _ba, _bb = map(int, os.environ["BLIND"].split("-")); _ld0 = cp._load
    def _ld1(*a, **k):
        r = _ld0(*a, **k); m = cp._fa.det_model
        if not getattr(m, "_blind", False):
            d0 = m.detect
            def d1(img, *aa, **kk):
                if _ba <= _CUR["idx"] <= _bb:
                    DROP_STATS[_CUR["idx"]] = DROP_STATS.get(_CUR["idx"], 0) + 1
                    return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
                return d0(img, *aa, **kk)
            m.detect = d1; m._blind = True
        return r
    cp._load = _ld1
