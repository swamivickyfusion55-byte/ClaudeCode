# BENCH_PLUGIN: trace.py, plus the detector finding nothing on the frames in MISS=a-b,c-d (single-face clips only).
# The bench's own drop= hooks _sort_faces_left, which a single-face job does not pass through: it removed nothing.
exec(compile(open("/home/user/ClaudeCode/verification/steadyside231/trace.py").read(), "trace.py", "exec"), globals())
import atexit as _dax
_MISS = set()
for _s in os.environ["MISS"].split(","):
    _a, _b = (int(v) for v in _s.split("-")); _MISS |= set(range(_a, _b + 1))
_c = cv2.VideoCapture(KW["clip"]); _SIG = []
while True:
    _ok, _f = _c.read()
    if not _ok: break
    _SIG.append(cv2.resize(cv2.cvtColor(_f, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32))
_SIG = np.array(_SIG); _ST = {"on": False, "frames": set(), "faces": 0}
_fg0 = cp._fa_get
def _fg1(img, *a, **k):
    r = _fg0(img, *a, **k)
    h, w = img.shape[:2]
    if w >= 600 and abs(w / h - 16 / 9) < 0.05:            # a whole frame (crops keep the answer of the frame they came from)
        s = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        d = np.abs(_SIG - s[None]).mean(axis=(1, 2)); i = int(d.argmin())
        _ST["on"] = i in _MISS
        if _ST["on"]: _ST["frames"].add(i)
    if _ST["on"] and r:
        _ST["faces"] += len(r)
        return []
    return r
cp._fa_get = _fg1
_dax.register(lambda: print("MISSED: %d faces hidden on %d frames" % (_ST["faces"], len(_ST["frames"]))))
