# bench plugin: fakeswap.py + every call of build_mask with what it was given -> WORK/mask_in.pkl (replayed by replay.py)
exec(compile(open("/home/user/ClaudeCode/verification/holdfast254/fakeswap.py").read(), "fakeswap.py", "exec"), globals())
import pickle as _pkl, atexit as _axm
_MI = []; _bmO = swap_engine.AlignedCompositor.build_mask
def _bmD(self, face, M, size, **k):
    a = k.get("aligned_target"); _MI.append(dict(g=_gn[0], slot=int(getattr(k.get("track"), "slot", -1)), bbox=np.array(face.bbox), kps=np.array(face.kps), lmk=None if getattr(face, "landmark_2d_106", None) is None else np.array(face.landmark_2d_106), M=np.array(M), size=size,
        partners=getattr(face, "_partners", None), scene=getattr(face, "_scene_faces", None), hid=getattr(face, "_hid", False), pred=getattr(face, "predicted", False), yaw=getattr(face, "_turn_yaw_now", None), al=None if a is None else cv2.imencode(".png", a)[1], kw={q: v for q, v in k.items() if q not in ("aligned_target", "track")}))
    return _bmO(self, face, M, size, **k)
swap_engine.AlignedCompositor.build_mask = _bmD
_axm.register(lambda: _pkl.dump(_MI, open(WORK + "/mask_in.pkl", "wb")))
