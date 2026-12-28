"""unit244.py PACK: the gender gate counts CONSECUTIVE objections, so an unstable reading never refuses a person.

11.2.243 only counted up and never reset, so "twice running" was "twice ever" - and together with its own rule that a
face too soft to read is not read at all, dark footage alternates between objecting and not, which paints the face on
one frame and drops it on the next. That alternation is the flicker this is here to stop."""
import sys, os, numpy as np
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E

ok = [0, 0]
def check(name, cond, info=""):
    ok[1] += 1; ok[0] += bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + (" | " + info if info else ""))

NEED = int(E._P.get("id_gender_agree_n", 2))

def run(objects):
    """objects[i] = did a clean reading object on frame i. Returns, per frame, whether the person was REFUSED."""
    tr = E.TrackState(0)
    out = []
    for ob in objects:
        if not ob:
            tr.g_veto_n = 0                                  # any frame that does not object resets the count
            out.append(False)
            continue
        n = int(getattr(tr, "g_veto_n", 0) or 0) + 1
        tr.g_veto_n = n
        out.append(n >= NEED)
    return out

alt = run([True, False] * 8)
check("an objection every other frame never refuses (this is the 11.2.243 flicker)",
      not any(alt), "refused on: %s" % [i for i, v in enumerate(alt) if v])

sust = run([True] * 6)
check("a face that objects on every clean frame IS still refused",
      sust[NEED - 1] and sust[-1], "per frame: %s" % sust)

late = run([True, False, True, True, True])
check("the count starts again after a frame that does not object",
      (not late[0]) and (not late[2]) and late[3], "per frame: %s" % late)

check("a fresh track starts with no objections counted", int(E.TrackState(0).g_veto_n) == 0)

# the real thing, not a re-implementation: the engine must reset it too
src = open(sys.argv[1] + "/swap_engine.py").read()
check("the engine itself resets the count on a frame that does not object",
      "_tr0.g_veto_n = 0" in src)
check("...and still counts up on one that does", "_tr.g_veto_n = _n" in src)
check("the engine says 11.2.244 or later",
      int(E.ENGINE_VERSION.split("-")[1].split(".")[2]) >= 244, E.ENGINE_VERSION)

print("\n%d of %d checks pass" % (ok[0], ok[1]))
sys.exit(0 if ok[0] == ok[1] else 1)
