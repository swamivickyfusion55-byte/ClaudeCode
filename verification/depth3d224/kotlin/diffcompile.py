"""diffcompile.py OLD_DIR NEW_DIR: compile each version's .kt files with the same kotlinc (no Android / Compose classes, so
both have many errors); print the errors only the NEW version has (matched by file, message and the line's own text)."""
import sys, os, re, subprocess, collections, glob
KC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kotlinc", "bin", "kotlinc")
def errors(d, tag):
    fs = sorted(glob.glob(os.path.join(d, "*.kt")))
    out = subprocess.run([KC, "-nowarn", "-d", "/tmp/claude-0/s/646435861116/scratchpad/kc/out_" + tag] + fs,
                         capture_output=True, text=True).stderr
    lines = {os.path.basename(f): open(f).read().split("\n") for f in fs}
    c = collections.Counter(); ex = {}
    for m in re.finditer(r"^(\S+\.kt):(\d+):(\d+): error: (.*)$", out, re.M):
        f, ln, msg = m.group(1), int(m.group(2)), m.group(4)
        b = os.path.basename(f)
        txt = lines[b][ln - 1].strip() if b in lines and ln - 1 < len(lines[b]) else ""
        k = (os.path.basename(f), msg, txt); c[k] += 1; ex[k] = ln
    return c, ex
old, _ = errors(sys.argv[1], "old"); new, nex = errors(sys.argv[2], "new")
diff = new - old
print("old errors %d, new errors %d; only in new: %d" % (sum(old.values()), sum(new.values()), sum(diff.values())))
for (f, msg, txt), n in sorted(diff.items(), key=lambda kv: (kv[0][0], nex[kv[0]])):
    print("NEW x%d %s:%d: %s\n        | %s" % (n, f, nex[(f, msg, txt)], msg, txt[:150]))
