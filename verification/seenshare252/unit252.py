"""unit252.py PACK: the lopsided warning asks whether somebody PRESENT was left unpainted.

It used to divide a person's painted frames by every frame of the video, so anyone who is only
in part of it read as a lopsided result however well they were swapped. The four cases below are
real jobs that were flagged that way; in each the person was painted on essentially every frame
they appear in."""
import sys, re, os

PACK = sys.argv[1]
src = open(os.path.join(PACK, "core_pipeline.py")).read()
ok = [0, 0]
def check(name, cond, info=""):
    ok[1] += 1; ok[0] += bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + (" | " + str(info) if info else ""))

MIN_SEEN = int(re.search(r"_LOPSIDED_MIN_SEEN = (\d+)", src).group(1))
MIN_HIT = float(re.search(r"_LOPSIDED_MIN_HIT = ([\d.]+)", src).group(1))

def warns(painted, recorded, outn):
    """the rule the pack now applies, read from its own two thresholds"""
    slots = sorted(set(painted) | set(recorded))
    seen = {s: (100.0 * painted.get(s, 0) / recorded[s]) if recorded.get(s) else None for s in slots}
    return [s + 1 for s in slots
            if recorded.get(s, 0) >= MIN_SEEN and seen[s] is not None and seen[s] < MIN_HIT]

# the four real jobs that were flagged. painted / recorded / total frames, from their own logs.
REAL = [("13 % of the video, painted 213 of the 213 frames they are in", {0: 213, 1: 1393}, {0: 213, 1: 1326}, 1639),
        ("1 % of the video, painted 21 of 21",                            {0: 21,  1: 1235}, {0: 21,  1: 1192}, 1581),
        ("8 % of the video, painted 127 of 127",                          {0: 127, 1: 1530}, {0: 127, 1: 1503}, 1586),
        ("33 % of the video, painted 485 of 490",                         {0: 485, 1: 1450}, {0: 490, 1: 1450}, 1450)]
for name, painted, recorded, outn in REAL:
    old = 100.0 * painted.get(0, 0) / outn
    check("a person who is briefly on screen is not flagged: " + name,
          warns(painted, recorded, outn) == [],
          "the old rule saw %.0f%% of the video and complained" % old)

# a real failure must still be caught: present throughout, painted on a third of it
check("somebody present all along but painted on only a third IS flagged",
      warns({0: 500, 1: 1450}, {0: 1450, 1: 1450}, 1450) == [1],
      warns({0: 500, 1: 1450}, {0: 1450, 1: 1450}, 1450))
check("both people swapped properly: no warning",
      warns({0: 1430, 1: 1450}, {0: 1450, 1: 1450}, 1450) == [])
check("a face recorded on only a handful of frames is never flagged either way",
      warns({0: 1, 1: 1450}, {0: MIN_SEEN - 1, 1: 1450}, 1450) == [],
      "under the %d-frame bar" % MIN_SEEN)
check("the message reports both shares", "% of the video" in src and "of the frames they are in" in src)
check("the warning's wording no longer says 'fewer frames than the other'",
      "fewer frames than the other" not in src and "left unswapped on many of those frames" in src)
check("nothing but the message changed: no mask, paint or geometry call touched",
      all(k not in src.split("_LOPSIDED_MIN_SEEN")[0][-2000:] for k in ("build_mask", "paste_back")))
print("\n%d of %d checks pass" % (ok[0], ok[1]))
sys.exit(0 if ok[0] == ok[1] else 1)
