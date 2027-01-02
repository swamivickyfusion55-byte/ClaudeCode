exec(compile(open("/home/user/ClaudeCode/verification/holdfast254/fakeswap.py").read(), "fakeswap.py", "exec"), globals())
import pickle as _pk, atexit as _axx
_DS = []; _ose = swap_engine._own_side_edge; _pm0 = swap_engine.profile_mask
def _ose1(kps, lmk, pkps, plmk, M, size, front, **kw):
    w = _ose(kps, lmk, pkps, plmk, M, size, front, **kw); _DS.append(dict(g=_gn[0], kps=np.array(kps), lmk=np.array(lmk), pkps=np.array(pkps), plmk=np.array(plmk), M=np.array(M), size=size, front=front, w=None if w is None else cv2.resize(w, (64, 64)))); return w
swap_engine._own_side_edge = _ose1
def _pm1(al, pts, size, side=None, track=None, behind=False):
    r = _pm0(al, pts, size, side=side, track=track, behind=behind)
    if side is not None and _DS: _DS[-1].update(al=al.copy(), pts=np.array(pts), behind=behind, pm=None if r is None else cv2.resize(r, (64, 64)))
    return r
swap_engine.profile_mask = _pm1
_axx.register(lambda: _pk.dump(_DS, open(WORK + "/side.pkl", "wb")))
