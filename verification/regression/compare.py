"""compare.py OLD_PREFIX NEW_PREFIX: what changed between two packs, across the whole panel.

One row per clip per measure. A measure that got WORSE beyond the noise is marked. Nothing is packaged until this is
clean or every mark is explained, because every regression in this series was a measure nobody looked at."""
import sys, os, re, json, glob, numpy as np

S = "/tmp/claude-0/s/646435861116/scratchpad"
OLD, NEW = sys.argv[1], sys.argv[2]
CLIPS = ["turn", "mouth", "bar", "soft", "cover", "kiss", "smooch", "away"]
GT = {"turn": S + "/cv/turn_gt.npz", "bar": S + "/cv/bar_gt.npz", "soft": S + "/cv/barsoft_gt.npz",
      "cover": S + "/cv/armP_gt.npz"}

def stat(pfx, clip):
    f = "%s/cv/%s_%s.out" % (S, pfx, clip)
    if not os.path.exists(f):
        return None
    t = open(f, errors="replace").read()
    if "Traceback" in t:
        return {"crashed": 1.0}
    if "FACE PAINTED ON" not in t:
        return None            # still running: a half-written log is not a result, and reading it as zero marks a
                               # finished clip WORSE for no reason. The gate must not produce false alarms of its own.
    d = {}
    m = re.search(r"FACE PAINTED ON (\d+)/(\d+)", t)
    if m:
        d["painted %"] = 100.0 * int(m.group(1)) / max(1, int(m.group(2)))
    m = re.search(r"MOUTH_STATS \{([^}]*)\}", t)
    if m:
        g = dict(re.findall(r"'(\w+)': ([\d.]+)", m.group(1)))
        looks = float(g.get("looks", 0)) or 1.0
        d["mouth put back /1000 looks"] = 1000.0 * float(g.get("own", 0)) / looks
    m = re.search(r"GENDER_STATS \{([^}]*)\}", t)
    if m:
        g = dict(re.findall(r"'(\w+)': ([\d.]+)", m.group(1)))
        d["gender readings dropped"] = float(g.get("soft", 0))
    # placement, from what the paste really used
    w = "/tmp/claude-0/bench_work/%s_%s" % (pfx, clip)
    if clip in GT and os.path.exists(w + "/trace.json") and os.path.exists(GT[clip]):
        try:
            K = np.load(GT[clip])["kps"][:, 0]
            tr = {p["g"]: p for p in json.load(open(w + "/trace.json"))["paint"]}
            E, J, prev = [], [], None
            for i in sorted(tr):
                q = tr[i].get("mkps")
                if q is None or i >= len(K):
                    continue
                q = np.asarray(q, np.float32)
                if q.shape != K[i].shape:
                    continue
                v = float(np.linalg.norm(K[i][:2].mean(0) - K[i][3:].mean(0))) or 1.0
                e = float(np.mean(np.linalg.norm(q - K[i], axis=1))) / v * 100.0
                E.append(e)
                if prev is not None:
                    J.append(abs(e - prev))
                prev = e
            if E:
                d["placement error %"] = float(np.mean(E))
                d["placement jitter %"] = float(np.mean(J)) if J else 0.0
        except Exception as ex:
            d["placement error %"] = float("nan")
    return d

# a measure, whether MORE is better, and how much movement is noise
MEASURES = [("painted %", +1, 0.5), ("mouth put back /1000 looks", +1, 3.0),
            ("gender readings dropped", 0, 1e9), ("placement error %", -1, 0.10),
            ("placement jitter %", -1, 0.010), ("crashed", -1, 0.0)]
print("%-8s %-28s %10s %10s %9s" % ("clip", "measure", OLD, NEW, "change"))
bad, pend = [], []
for c in CLIPS:
    a, b = stat(OLD, c), stat(NEW, c)
    if a is None or b is None:
        print("%-8s %-28s %10s %10s" % (c, "(not finished)", "yes" if a else "no", "yes" if b else "no"))
        pend.append(c)
        continue
    for name, better, noise in MEASURES:
        if name not in a and name not in b:
            continue
        x, y = a.get(name, 0.0), b.get(name, 0.0)
        mark = ""
        if better and (y - x) * better < -noise:
            mark = "  <-- WORSE"
            bad.append((c, name))
        print("%-8s %-28s %10.2f %10.2f %+9.2f%s" % (c, name, x, y, y - x, mark))
print()
if pend:
    print("%d clip(s) have not finished: %s - the panel is NOT complete" % (len(pend), ", ".join(pend)))
if bad:
    print("%d measure(s) got worse: %s" % (len(bad), ", ".join("%s/%s" % t for t in bad)))
elif not pend:
    print("nothing got worse across the panel")
sys.exit(1 if (bad or pend) else 0)
