# SDOS-235 — FaceEdge2: comparison of the whole against 11.2.233, one deterioration found and corrected

**Pack:** v11.2.235, built on v11.2.234. One rule in `swap_engine.py`, version strings. No app change (latest app 1.2.75).

## Asked
Has it been integration tested that 11.2.234 is not worse than the version before?

## Found
Yes, in one place: two faces touching in front view, one mostly hidden. On the sliver that is left of the hidden face, 11.2.234 took away part of the paint (0.56 -> 0.38 on such
frames, mean of the clip 0.83 -> 0.73, lowest 0.53 -> 0.35). Corrected: while another face covers this one, the limit of 11.2.234 acts only outside the face's own outline; inside it the rules for
two faces decide, as in 11.2.233. Now 0.80, lowest 0.53; on the hidden frames within 0.04 of 11.2.233 (the rest is the softer edge). Switch: `face_limit_touch` in `_P`.

## Compared with 11.2.233 (whole jobs, real tracking and masks, stand-in for the swap network)
| | 11.2.233 | now |
|---|---|---|
| kiss in side view: frames showing the original / largest one-frame change | 0 of 150 / 0.17 | 0 of 150 / 0.17 |
| the same in Optimized (11.2.234) | 0 / 0.17 | 0 / 0.17 |
| moving side view (11.2.234) | 0 of 150 / 0.02 | 0 of 150 / 0.05 |
| a head turning away and back: own face given back (11.2.234) | 53 frames | 53 frames |
| open mouth | 0 of 84 / 0.03 or less | 0 of 84 / 0.03 |
| a bar at the mouth painted over, front (11.2.234) | 0.10 / 0.09 / 0.02 | 0.00 / 0.00 / 0.01 |
| hair / another head in front: paint on it | 0.374 / 0.501 | 0.006 / 0.006 |
| 3D effect with skin tone | done, 70 of 70 frames | done, 70 of 70 frames |
| time of the same job (11.2.234) | 204 / 91 / 165 / 138 s | 203 / 90 / 165 / 138 s |

Rows marked 11.2.234 were run on that version; the rule changed since acts only where another face lies over this one.

## The real Space program, over the network as the app uses it (`verification/integration235/e2e.py`)
Upload in pieces with one piece sent twice, detection, submit, the same submit again (no second job), status, busy, a 40-frame job with the real swap network, GPEN and the 3D look, download in two parts:
9 checks pass; sound kept; 39 of the 40 frames in the file (the end is cut to where sound and picture both still run, as in earlier versions: a user's job of 11.2.231 has 2437 of 2438).

## Not covered
The user's own footage; a video of several minutes; the Android app itself (not changed); splitting a video into parts.
