"""unit236.py PACK: the identity gallery on made-up identities. What it must do (the stale picture) and must never do (give a person's replacement to a bystander)."""
import sys, types, numpy as np, logging
sys.path.insert(0, sys.argv[1]); logging.disable(50); import identity_gallery as G
fails = 0
def check(n, ok, info=None):
    global fails; print(("PASS " if ok else "FAIL ") + n + ("  [%s]" % (info,) if info is not None else "")); fails += (not ok)
rng = np.random.default_rng(11); unit = lambda v: v / np.linalg.norm(v)
A, B, C, D = (unit(rng.normal(size=512)) for _ in range(4))
def like(b, c): n = rng.normal(size=512); n -= n.dot(b) * b; return (c * b + np.sqrt(1 - c * c) * unit(n)).astype(np.float32)
def face(who, c, x, p_male=None, det=0.8): return dict(emb=like(who, c), det=det, box=[x, 100, x + 100, 220], p_male=p_male)
refA, refB = like(A, 0.95), like(B, 0.95)
# a video: A and B together, A always in an odd view (reads about 0.15 against the picture, 0.6 among themselves)
odd = unit(0.15 * A + 0.988 * unit(rng.normal(size=512)))
def odd_view(): return like(odd, 0.8)
def pair(a_vec, x=300): return [dict(emb=a_vec, det=0.8, box=[100, 100, 200, 220], p_male=None), face(B, 0.8, x)]
V = [pair(odd_view()) for _ in range(12)] + [[face(B, 0.8, 300)] for _ in range(4)]
gal, aside, best, paired = G.build(V, {0: refA, 1: refB}, {0: None, 1: None})
check("a person seen only in an odd view: views of them collected, proven by the other person", 0 in gal and len(gal[0]) >= 3, {k: len(v) for k, v in gal.items()})
check("... the picture that reads so low is set aside", aside == [0], (aside, round(best[0], 2)))
check("... and the gallery reads them clearly on a new odd view", float((gal[0] @ odd_view()).max()) >= G.GAL_MIN, round(float((gal[0] @ odd_view()).max()), 2))
check("... and does not read the other person", float((gal[0] @ like(B, 0.8)).max()) < G.GAL_MIN)
S = like(D, 0.95)
gal, aside, _, _pz = G.build([pair(like(A, 0.75)) for _ in range(16)], {0: S, 1: refB}, {0: None, 1: None})
check("a stale picture (somebody not in the video): set aside, the person's own views collected", aside == [0] and float((gal[0] @ like(A, 0.75)).max()) >= 0.4, aside)
gal, aside, _, _pz = G.build([pair(like(A, 0.8)) for _ in range(16)], {0: refA, 1: refB}, {0: None, 1: None})
check("good pictures: kept, nothing set aside, their own views", aside == [] and 0 in gal and float((gal[0] @ like(A, 0.8)).max()) > 0.4)
W = [pair(like(A, 0.75)) for _ in range(10)] + [[face(B, 0.8, 300), face(C, 0.8, 100)]]
gal, aside, _, _pz = G.build(W, {0: refA, 1: refB}, {0: None, 1: None})
check("a stranger who appears once next to the other person: not in the gallery", float((gal[0] @ like(C, 0.8)).max()) < 0.4)
W = [[face(B, 0.8, 300)] for _ in range(14)] + [[face(B, 0.8, 300), face(C, 0.8, 100)] for _ in range(2)]
gal, aside, _, _pz = G.build(W, {0: refA, 1: refB}, {0: None, 1: None})
# v11.2.238: a person who is NOT in the video, and one other face nobody's picture explains, cannot be told apart from a person who IS there with a
# stale picture (the user's case). The picture is set aside, so that other face may be given this person's replacement where the job's own evidence
# allows it. Keeping it instead left a real person unswapped for a whole video, which is the worse of the two.
check("a person not in the video, one unexplained face: the picture is set aside (the trade-off of 11.2.238)", 0 not in gal and aside == [0], (aside, {k: len(v) for k, v in gal.items()}))
T = [[face(B, 0.8, 300), face(C, 0.8, 100), face(D, 0.8, 500)] for _ in range(16)]
gal, aside, _, _pz = G.build(T, {0: refA, 1: refB}, {0: None, 1: None})
check("three faces on screen: nothing is learnt about who is who", 0 not in gal and aside == [])
gal, aside, _, _pz = G.build([[face(B, 0.8, 300), face(C, 0.8, 100, p_male=0.02)] for _ in range(16)], {0: refA, 1: refB}, {0: 1, 1: None})
check("the other face is clearly a woman and person 1 is marked a man: not collected", 0 not in gal and aside == [])
gal, aside, _, _pz = G.build([pair(like(A, 0.75)) for _ in range(16)], {0: S, 1: like(D, 0.9)}, {0: None, 1: None})
check("both pictures stale: no gallery (nothing to prove from) and both set aside (v11.2.237)", gal == {} and sorted(aside) == [0, 1], aside)
gal, aside, _, _pz = G.build([pair(like(A, 0.75)) for _ in range(16)], {0: None, 1: refB}, {0: None, 1: None})
check("no picture for person 1: views collected, nothing set aside", 0 in gal and aside == [])
gal, aside, _, _pz = G.build([[face(A, 0.8, 100)] for _ in range(16)], {0: refA}, {0: None})
check("a one-person video: untouched", gal == {} and aside == [])
gal, aside, _, _pz = G.build([pair(like(A, 0.75), x=130) for _ in range(16)], {0: S, 1: refB}, {0: None, 1: None})
check("faces lying over each other (a kiss) are not used as views (their picture is mixed)", 0 not in gal, {k: len(v) for k, v in gal.items()})
# --- v11.2.237: every picture from another video
V2 = [[face(A, 0.8, 100), face(B, 0.8, 300)] for _ in range(16)]
gal, aside, _, _pz = G.build(V2, {0: S, 1: like(D, 0.9)}, {0: None, 1: None})
check("both pictures from another video: both set aside (the people are found without pictures)", sorted(aside) == [0, 1], aside)
gal, aside, _, _pz = G.build(V2, {0: refA, 1: refB}, {0: None, 1: None})
check("both pictures good: neither set aside", aside == [])
gal, aside, _, _pz = G.build(V2, {0: refA, 1: like(D, 0.9)}, {0: None, 1: None})
check("one good, one stale: only the stale one", aside == [1], aside)
gal, aside, _, _pz = G.build([[] for _ in range(14)] + [[face(A, 0.8, 100), face(B, 0.8, 300)] for _ in range(2)], {0: S, 1: like(D, 0.9)}, {0: None, 1: None})
check("a video the sample hardly saw a face in: the pictures are kept", aside == [], aside)
gal, aside, _, _pz = G.build([[face(A, 0.8, 100, det=0.2), face(B, 0.8, 300, det=0.2)] for _ in range(16)], {0: S, 1: like(D, 0.9)}, {0: None, 1: None})
check("only faint detections: the pictures are kept", aside == [], aside)
gal, aside, _, _pz = G.build([[face(A, 0.8, 100)] for _ in range(16)], {0: S}, {0: None})
check("one person, a stale picture: untouched (there is nobody to confuse them with)", aside == [])
# --- v11.2.238: a person rarely on screen, never with the other one, so no gallery can be built
V3 = [[face(B, 0.8, 300)] for _ in range(13)] + [[face(A, 0.8, 100)] for _ in range(3)]
gal, aside, best, paired = G.build(V3, {0: S, 1: refB}, {0: None, 1: None})
check("rarely on screen, never with the other person, stale picture: set aside even with no gallery", aside == [0] and 0 not in gal, (aside, round(best[0], 2)))
gal, aside, _, _pz = G.build(V3, {0: refA, 1: refB}, {0: None, 1: None})
check("the same with a good picture: kept", aside == [], aside)
gal, aside, _, _pz = G.build([[] for _ in range(14)] + [[face(B, 0.8, 300)] for _ in range(2)], {0: S, 1: refB}, {0: None, 1: None})
check("hardly a face in the sample: the picture is kept", aside == [], aside)
print("%d failed" % fails); sys.exit(fails > 0)
