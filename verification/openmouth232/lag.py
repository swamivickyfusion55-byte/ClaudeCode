"""lag.py WORKDIR GT LABEL TAG: how far the paste sits from where the face really is, and how much that wanders.

ERROR is the lag a hold costs (absolute distance from the true 5 points, in % of the eye-mouth distance).
JITTER is what a hold buys (how much that distance changes from frame to frame). A hold is worth having only if it
buys more jitter than it costs error."""
import sys, json, numpy as np
D, G, L, T = sys.argv[1], sys.argv[2], sys.argv[3], (sys.argv[4] if len(sys.argv) > 4 else "")
g = np.load(G); K = g["kps"][:, 0]
t = {p["g"]: p for p in json.load(open(D + "/trace.json"))["paint"]}
E, J, prev = [], [], None
for i in sorted(t):
    if i >= len(K):
        continue
    q = np.asarray(t[i].get("mkps") or t[i]["kps"], np.float32)      # the placement the paste used
    if q.shape != K[i].shape:
        continue
    v = float(np.linalg.norm(K[i][:2].mean(0) - K[i][3:].mean(0))) or 1.0
    d = float(np.mean(np.linalg.norm(q - K[i], axis=1))) / v * 100.0
    E.append(d)
    if prev is not None:
        J.append(abs(d - prev))
    prev = d
print("%-10s %-10s | ERROR %.2f%% of the eye-mouth distance (worst %.2f) | JITTER %.3f%% a frame | %d frames"
      % (L, T, float(np.mean(E)), float(np.max(E)), float(np.mean(J)), len(E)))
