"""who.py WORKDIR GT: which person each replacement was painted on, frame by frame, from the painted PIXELS (the visible face more of the paint lies on).
(The first version went by the nearest box centre: in a profile kiss a head's own box centre lies nearer to the partner's points, and it named the wrong one.)"""
import sys, json, numpy as np
d = json.load(open(sys.argv[1] + "/trace.json")); m = np.load(sys.argv[1] + "/trace.npz"); A = np.load(sys.argv[2])["a"]; r = {}; c = {}
for k in m.files:
    g, s = map(int, k.split("_"))
    if g >= len(A) or m[k].max() < 100: continue
    v = [float(m[k][A[g][q] > 200].sum()) for q in range(A.shape[1])]; q = int(np.argmax(v)); r.setdefault(s, {})[g] = "AB"[q] if v[q] > 0 else "-"
    c.setdefault(s, {})[g] = (m[k][A[g][q] > 200] / 255.0).mean()
for s, v in sorted(r.items()): print("replacement %d:" % (s + 1), "".join(v.get(i, ".") for i in range(len(A))), "| mean cover of that face %.2f" % np.mean(list(c[s].values())))
