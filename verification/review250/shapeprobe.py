# BENCH_PLUGIN: count how often ShapeHold judges a reading collapsed and replaces it
import atexit as _ax
_ST = {"calls": 0, "collapsed": 0, "replaced": 0, "runs": [], "cur": 0}
_h0 = cp._hold_collapsed_shape
_c0 = cp._shape_collapsed
def _c1(prev, new):
    r = _c0(prev, new); _ST["collapsed"] += int(bool(r)); return r
cp._shape_collapsed = _c1
def _h1(face, tr):
    _ST["calls"] += 1
    before = None if getattr(face, "kps", None) is None else np.asarray(face.kps, float).copy()
    _h0(face, tr)
    ch = before is not None and face.kps is not None and not np.allclose(before, np.asarray(face.kps, float))
    if ch:
        _ST["replaced"] += 1; _ST["cur"] += 1
    else:
        if _ST["cur"]: _ST["runs"].append(_ST["cur"])
        _ST["cur"] = 0
cp._hold_collapsed_shape = _h1
_ax.register(lambda: print("SHAPEHOLD: called %d, judged collapsed %d, keypoints replaced %d, longest unbroken run %d, runs %s"
                           % (_ST["calls"], _ST["collapsed"], _ST["replaced"], max(_ST["runs"] + [_ST["cur"]] or [0]), (_ST["runs"] + ([_ST["cur"]] if _ST["cur"] else []))[:12])))
