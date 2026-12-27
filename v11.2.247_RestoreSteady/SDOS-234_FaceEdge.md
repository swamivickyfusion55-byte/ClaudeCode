# SDOS-234 — FaceEdge: no moving wave of the pasted face on what covers a face

**Pack:** v11.2.234, built on v11.2.233 (FastSwap, included). `swap_engine.py`, one log line in `core_pipeline.py`, version strings. No app change (latest app 1.2.75).

## Reported
Almost solved in 11.2.232; where something covers a face, a moving wave of a seemingly pasted face.

## Cause
The paint of a front or three-quarter face was a soft oval wider than the head. Beside the face the swap network redraws whatever is there. A plain background comes out alike;
hair, an arm or another person's head in front does not: a smeared strip of the pasted picture lay on it and changed with every frame. The rule that cuts out what covers the
face also went on and off (deep enough on one frame, "a thin strip at the edge" on the next). Side views were not affected: they follow the face's own outline since 11.2.93.

## Change
`_face_limit`: the paint of front and three-quarter faces ends where the visible face ends (the occlusion net's map, already computed; no extra time). It only takes paint away. If the
map cannot be read, the last good shape is kept for 8 frames, then the landmark outline is blended in over 6; the wide oval never comes back. Side views and side-view kisses
are exactly as before. Switch: `face_limit` in `_P` (0 = 11.2.233). Log: `FACE-EDGE: ...`.

## Results
Rendered head with something in front of it, whole jobs (stand-in for the swap network, real tracking and masks):
| in front of the face | paint on it, share of the visible face: 11.2.233 | 11.2.234 | movement of the paint's error per frame: 233 | 234 |
|---|---|---|---|---|
| arm | 0.079 | 0.001 | 0.028 | 0.025 |
| arm, dark | 0.199 | 0.002 | 0.027 | 0.020 |
| hair | 0.374 | 0.006 | 0.037 | 0.015 |
| another head | 0.501 | 0.006 | 0.033 | 0.015 |

Real swap network and GPEN: hair in front stays as in the footage (233: smudges that change from frame to frame). Uncovered face, band along its edge: 1.12 grey steps of movement a
frame against 1.34. Side-view kiss: the original on 0 of 150 frames, as before; open mouth as before. `unit234.py`, `unit233.py`, `unit232.py`, `unit231.py`: all pass.

Tried and dropped: keeping a poor face map longer in a side-view kiss (the original came back on 6 of 150 frames).

## Limits
- Rendered heads and a public photo clip, not the user's footage.
- While a SIDE VIEW is covered, its place is still read a little unsteadily: 1 % of the eye-to-mouth distance a frame (uncovered 0.3 %), and up to 11 % too large. Not changed here.
