# SDOS-229 — TurnWarp: the replacement's lips drawn nearer the head's own angle on a side profile, only where that does no harm

**Pack:** v11.2.229 was withdrawn (it spoiled kisses, SDOS-230); this correction ships as v11.2.230, built on v11.2.228. `swap_engine.py` (the correction and its guard, at the paste), `core_pipeline.py` (the per-frame turn is handed to the paste step; one log line), version strings. No app change (the latest app stays 1.2.75).

**Asked:** "correct the incorrect pasting on side profile where the replacement is pasted at incorrect angle", then "option 3 but with a safe approach of not spoiling what's already good".

## The problem, measured
On a rendered head (public Lee Perry-Smith scan, no user media) turned 60-76 deg, the swap network draws the replacement's lips as for a less turned head: 1.3-2.8x too wide and 3-12 px too far toward the middle than the head's own lips. The eyes are placed right (the network takes them from the head).

## What was tried first, and why it was not shipped
Re-projecting the swapped face (a cylinder about the face's axis, rows weighted so the eyes stay) at the swap step. The lips' centre and width came closer, but the lips' red area fell to 2-62 % of 11.2.228's at 65-78 deg (9-34 % even at a third of the strength): moved toward the head's outline, the lips land outside the area that is painted and are cut off. A centroid probe had hidden this; a lip-area probe and the frames showed it (`verification/angle229/RESULT.md`).

## What is shipped
- The correction is made in `_composite`, after the paste mask is built, where it is known what is painted.
- Extra turn = (head's turn - 55 deg) x 0.75, at most 30 deg, smoothed over frames per track (0.5); from the mouth rows down only (none at the eyes' height).
- **Guard:** the strongest of 1, .75, .5, .3 of that turn that does not leave more of the lips outside the paint than the unwarped picture does (share of the lips' Lab a* redness inside the mask, at least 85 % of the unwarped share). None qualifies, or no distinct lips to judge by: the picture is exactly the 11.2.228 picture.
- Not applied below ~55 deg (frontal pictures are untouched), and `turn_warp = 0` switches it off.
- Per job log line: "TURN-WARP: ... N paintings (mean, most deg; X cut back, Y left as they were because the lips would be cut off, Z with no distinct lips)".

## Tests (verification/angle229)
- `unit229.py`: 19 of 19 (geometry, eyes' rows not moved, the side from the nose, off below the cap / when switched off, the guard cutting back or dropping when the lips would leave the paint, no lips: left alone).
- `slots_check.py`: every attribute the pipeline sets on the face object is settable (the first guarded run crashed on a missing slot; fixed).
- Ultra jobs on two rendered-head clips (150 frames, turned to 110 deg), gain 0.75 and 1.0: both finish; lips' area in the mouth window 0.90-1.0 of 228's in most turn bands (one band, 72-78 deg of one clip, reads 0.58-0.66, where the footage is mostly the person's own face given back); eyes unchanged.
  - Clip turnLdeg (228 lips -3.3 px / 1.35x at 60-70 deg): now -0.9 px / 1.38x - about two thirds of the offset removed; at 70-76 deg -4.5 px with gain 1.0, as 228.
  - Clip turn110deg (228 -11.9 px / 2.84x): the guard leaves 22 of 30 paintings as they were (the lips would be cut off), so it stays as 11.2.228 there.
- By eye (frames 110-118 of both clips): lips present and no worse than 228 in every frame looked at.
- With the correction off, or below the cap, output = 11.2.228 (the one clip that differed in 46 trailing frames in two runs was encoder variation: the differences are thin and over the whole frame; later runs of the same pack matched 228 exactly).

## Limits
- The gain is modest, and on a head whose lips are at the paste mask's edge (turn110deg) it is nil: the guard only keeps the correction from doing harm. Widening the painted area at the head's outline, so the lips can move further, is not built (it would paint over the background there).
- Calibrated on one synthetic head and two clips, never on the user's footage. The eyes' shape (not their position) is still drawn as for the network's angle.
- Kisses: the correction is not made on a face touching another (SDOS-230); the kiss and frontal results are in SDOS-230.
