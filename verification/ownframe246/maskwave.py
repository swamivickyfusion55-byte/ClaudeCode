"""maskwave.py WORKDIR LABEL: which part of the mask moves from frame to frame?

The user sees a "moving patch" / "wave" at the edge of the painted face.  The geometry is faithful
(0.02% from the standard alignment), so what moves must be the MASK.  Each paint record carries the
share of the crop each mask term keeps; this ranks them by how much that share changes per frame."""
import sys, os, json, numpy as np
recs = json.load(open(os.path.join(sys.argv[1], "trace.json")))["paint"]
keys, series = set(), {}
for r in recs:
    for k, v in (r.get("st") or {}).items():
        if isinstance(v, list) and len(v) == 1 and isinstance(v[0], (int, float)):
            series.setdefault(k, []).append(float(v[0])); keys.add(k)
    for k in ("alpha", "tw", "mask", "warp", "guard", "front"):
        v = r.get(k)
        if isinstance(v, (int, float)):
            series.setdefault(k, []).append(float(v))
rows = []
for k, v in series.items():
    a = np.array(v)
    if len(a) < 3 or a.std() == 0:
        continue
    rows.append((float(np.mean(np.abs(np.diff(a)))), float(a.mean()), float(a.min()), float(a.max()), k, len(a)))
rows.sort(reverse=True)
print("== %s: how much each part of the mask moves, per frame (biggest first)" % sys.argv[2])
for d, m, lo, hi, k, n in rows[:12]:
    print("   %-16s changes %.4f a frame | holds %.3f (from %.3f to %.3f) | %d frames" % (k, d, m, lo, hi, n))
