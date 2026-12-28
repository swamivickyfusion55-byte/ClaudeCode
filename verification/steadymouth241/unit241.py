"""unit241.py PACK: the held mouth-or-object verdict of 11.2.241, on made-up maps, no video and no model."""
import sys, os, numpy as np, cv2
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E

ok = [0, 0]
def check(name, cond, info=""):
    ok[1] += 1; ok[0] += bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + (" | " + info if info else ""))

W = 256
cx = 128
# the same synthetic face map unit232 uses: a face oval, with a lip ring in the lower half
def face():
    m = np.zeros((W, W), np.float32)
    cv2.ellipse(m, (cx, 120), (78, 118), 0, 0, 360, 1.0, -1)
    return m
ang = np.linspace(0, 2 * np.pi, 20, endpoint=False)
lips = np.stack([cx + 26 * np.cos(ang), 186 + 14 * np.sin(ang)], 1).astype(np.float32)
oang = np.linspace(0, np.pi, 33)
outline = np.stack([cx + 78 * np.cos(oang), 120 + 118 * np.sin(oang)], 1).astype(np.float32)
pts = np.vstack([outline, np.zeros((52 - len(outline), 2), np.float32) + [cx, 120], lips]).astype(np.float32)
assert pts.shape[0] >= 72

def mouth(v=0.3):
    """an empty open mouth: an uncertain island between the lips"""
    m = face(); cv2.ellipse(m, (cx, 186), (22, 12), 0, 0, 360, float(v), -1); return m

def cup(v=0.0):
    """a cup held to the lips: solid, and running out of the face"""
    m = face(); cv2.line(m, (cx, 186), (255, 235), float(v), 20); return m

def run(maps, track):
    return [E._mouth_is_face(m, pts, W, track=track, vote=True) for m in maps]

# ---- 1. a verdict that merely alternates is ignored -------------------------
E.configure(mouth_hold=1, mouth_hold_frames=2)
t = E.TrackState(0)
seq = [mouth(), face(), mouth(), face(), mouth(), face()]      # open / shut every other frame
r = run(seq, t)
put = [float((a > m).sum()) > 0 for a, m in zip(r, seq)]
# v11.2.245: the assertion 11.2.241 made here was that NOTHING is put back while the answer alternates. That was the
# mistaken design - it is what stopped the mouth being put back at all. What must hold is that every frame on which a
# mouth IS found gets it back. (The frames in between are a plain face map, whose mouth already reads as face, so
# there is nothing to put back on them and the measurement reads False whatever the rule did.)
check("every frame on which a mouth is found gets it back, even while the answer alternates",
      all(put[k] for k in range(0, len(put), 2)), "frames where the mouth was put back: %s" % put)

# ---- 2. a mouth is put back AT ONCE (v11.2.245) ------------------------------
t2 = E.TrackState(0)
seq2 = [face()] * 2 + [mouth()] * 6
r2 = run(seq2, t2)
on = [bool(float((a > m).sum()) > 0) for a, m in zip(r2, seq2)]
check("a mouth that opens is put back on the VERY FIRST frame of it (11.2.241 made it wait, and an alternating "
      "answer then never reached two in a row, so it was never put back at all)",
      (not any(on[:2])) and on[2] and on[-1], "per frame: %s" % on)

# An answer that alternates must now still put the mouth back, not withhold it for ever. The mouth is there on every
# frame; the rule misjudges it as an object on every other one. (A plain face map cannot be used here: its mouth already
# reads as face, so there is nothing to put back and the measurement reads False whatever the rule did.)
def mis():
    m = mouth(); cv2.line(m, (cx + 10, 186), (255, 215), 0.0, 14); return m
t2b = E.TrackState(0)
seq2b = [mouth(), mis(), mouth(), mis(), mouth(), mis(), mouth(), mis()]
r2b = run(seq2b, t2b)
put2b = [bool(float((a > m).sum()) > 0) for a, m in zip(r2b, seq2b)]
check("an alternating answer keeps the mouth painted on every frame, instead of never painting it (11.2.244 painted "
      "it on 43 of 6986 looks against 649 of 9367 before)",
      all(put2b), "painted on: %s" % put2b)

# ---- 3. the case that broke 11.2.240: a cup is never painted over -----------
t3 = E.TrackState(0)
cm = [cup() for _ in range(8)]
r3 = run(cm, t3)
worst = max(float(np.abs(a - m).max()) for a, m in zip(r3, cm))
check("a cup held to the lips is never put back as face, on any frame (11.2.240's defect)",
      worst < 1e-6, "largest change to the map %.3f" % worst)
check("...and the verdict never turned on for it", not bool(getattr(t3, "mouth_on", False)))

# ---- 4. a cup ARRIVING at an open mouth takes the mouth's place -------------
t4 = E.TrackState(0)
seq4 = [mouth()] * 4 + [cup()] * 6
r4 = run(seq4, t4)
late = [float(np.abs(a - m).max()) for a, m in zip(r4[-3:], seq4[-3:])]
check("a cup arriving at an open mouth: the mouth stops being put back",
      max(late) < 1e-6, "largest change on the last 3 frames %.3f" % max(late))

# ---- 5. a verdict that flips for ONE frame does not reach the paint ---------
# The mouth is there the whole time, but on one frame the test misjudges it - a sliver reaches outside, so 11.2.232
# calls it an object. That single-frame change of mind is exactly what shows on screen as the footage's own mouth
# flashing beside the drawn lip. The held verdict keeps the last region instead.
def mouth_misjudged():
    m = mouth(); cv2.line(m, (cx + 10, 186), (255, 215), 0.0, 14); return m
t5 = E.TrackState(0)
seq5 = [mouth()] * 4 + [mouth_misjudged()] + [mouth()] * 3
r5 = run(seq5, t5)
held = float((r5[4] > seq5[4]).sum())
t5b = E.TrackState(0)
E.configure(mouth_hold=0)
r5b = run(seq5, t5b)
E.configure(mouth_hold=1)
bare = float((r5b[4] > seq5[4]).sum())
check("a verdict that flips for a single frame does not reach the paint (11.2.240 let it through)",
      held > 0 and bare == 0, "pixels put back on that frame: held %d, 11.2.240 %d" % (int(held), int(bare)))

# ---- 6. it is not reused for ever -------------------------------------------
E.configure(mouth_hold_max=3)
t6 = E.TrackState(0)
seq6 = [mouth()] * 4 + [face()] * 10
r6 = run(seq6, t6)
check("a mouth not found again for a while stops being reused",
      float((r6[-1] > seq6[-1]).sum()) == 0)
E.configure(mouth_hold_max=12)

# ---- 7. switched off, it is exactly 11.2.240 --------------------------------
E.configure(mouth_hold=0)
t7 = E.TrackState(0)
a = E._mouth_is_face(mouth(), pts, W, track=t7, vote=True)
b = E._mouth_is_face(mouth(), pts, W, track=None)
check("mouth_hold=0 restores 11.2.240 exactly", float(np.abs(a - b).max()) < 1e-6)
E.configure(mouth_hold=1)

# ---- 8. without a track nothing is held (the threaded object-erase path) ----
c = E._mouth_is_face(mouth(), pts, W)
check("no track, no holding: the rule answers for itself (the erase path runs out of frame order)",
      float((c > mouth()).sum()) > 0)

check("the settings are all there", all(k in E._P for k in ("mouth_hold", "mouth_hold_frames", "mouth_hold_max")))
check("the engine names 11.2.241 or later",
      int(E.ENGINE_VERSION.split("-")[1].split(".")[2]) >= 241, E.ENGINE_VERSION)

print("\n%d of %d checks pass" % (ok[0], ok[1]))
sys.exit(0 if ok[0] == ok[1] else 1)
