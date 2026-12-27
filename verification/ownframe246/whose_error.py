"""whose_error.py WORKDIR GT LABEL: is the 42% error the PASTE's, or the detector's own reading?

kps  = what the tracker holds (the filtered reading the paste is built from)
mkps = where the paste actually put the face (recovered from the paste matrix)
If both sit the same distance from the truth, the paste is faithful to the reading and the error is
in the reading (or in what the truth file calls a landmark on a profile) - smoothing cannot touch it.
"""
import sys, json, glob, os, numpy as np
D, G, L = sys.argv[1], sys.argv[2], sys.argv[3]
K = np.load(G)["kps"][:, 0]
j = json.load(open(os.path.join(D, "trace.json")))
recs = j["paint"] if isinstance(j, dict) else j
if not recs:
    print(L, "| no trace"); sys.exit(0)
rows = {"reading": [], "paste": []}
for r in recs:
    g = r.get("g", r.get("frame"))
    if g is None or g >= len(K):
        continue
    t = np.asarray(K[g], np.float64)
    scale = float(np.linalg.norm(t[:2].mean(axis=0) - t[3:5].mean(axis=0))) + 1e-6
    for key, name in (("kps", "reading"), ("mkps", "paste")):
        v = r.get(key)
        if v is None:
            continue
        v = np.asarray(v, np.float64)
        if v.shape != t.shape:
            continue
        rows[name].append(100.0 * float(np.mean(np.linalg.norm(v - t, axis=1))) / scale)
out = []
for name in ("reading", "paste"):
    a = np.array(rows[name])
    out.append("%s %s" % (name, ("%.2f%% (%d frames)" % (a.mean(), len(a))) if len(a) else "none"))
print("%-28s | %s" % (L, " | ".join(out)))
