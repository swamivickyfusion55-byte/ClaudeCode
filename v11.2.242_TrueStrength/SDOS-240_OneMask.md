# SDOS-240 — OneMask: a steady restorer, a steady crop, and two changes that did not survive their own tests

**Reported.** "You have not been able to fix this... I see flicker with open mouth, rapid movements and face contacts."

This version is unusual: as much of it is about what was *measured and rejected* as about what shipped. Five research
notes were written first (`research_notes/Flicker free video face swapping/`, `research_notes/Identity gate and mouth
change risks/`), built from tool source code rather than guides, and then everything was measured in this pipeline.

## What ships

### 1. The restorer's strength no longer steps between frames

GPEN's blend was re-searched on every frame against the footage's sharpness, in geometric steps (0.6, 0.42, 0.294,
0.206 ...). Measured on an open-mouth clip, it **alternated between 0.294 and 0.42 on consecutive frames** (mean jump
0.028, worst 0.126 of a 0.6 scale) — the amount of invented skin detail stepping up and down with no change in the
footage. On a real job the mean was 0.23 with 61 crops skipped entirely, and a skipped crop came back at **128 px
instead of 256**, so the paste's sharpness stepped down and up again on single frames, and the detail carry between
frames was broken on the frame after.

Now: the amount is eased from the frame before (`ENHANCE_GPEN["blend_ema"]`, 0.6), a skipped frame keeps the amount it
would have used so the next frame does not start again from the search's top step, and a skipped crop comes back at 256.
VisoMaster ships a damper for exactly this, which is the best outside evidence that it is a real defect.

### 2. The crop's roll is damped, as its size has been since 11.2.176

Measured through the swap network: a wobble in the crop comes out about as large as it went in for a sideways shift
(gain 0.98–1.06) but **1.38× for a 0.2 % change of size and 1.18× for a quarter of a degree of roll**. Size has been
damped since 11.2.176; roll was not damped at all, so the crop the network was given turned a little one way and the
other from frame to frame and its answer changed by more than the turn did. The eye line's angle is now eased toward a
slow average of itself about the constellation's own centre (`kps_roll_ema`, 0.25); nothing else moves, so a head that
really tilts still follows.

## Built, measured, and NOT turned on

### 3. The masks combined by the strictest instead of multiplied (`mask_least=1` to try)

`build_mask` multiplied seven softly feathered maps together (the face's outline, the side view's shape, the cut for a
face in front, the colour test, the occlusion model's cut, the object taken out of the network's input, the visible-face
limit). A product compounds every one of those edges' own wavering, and FaceFusion combines its masks with a per-pixel
minimum for that reason. The code is in and switchable, **but it measured as nothing**: on the rendered output, deltas
of 0.011–0.020 luma levels against a measurement noise floor of 0.031 (the footage column, which should be identical
between runs of one clip, varies by that much because the painted area weights it). Not shipped on reasoning alone.

### 4. The inside of the mouth never cut (`mouth_keep=1` to try)

The intended headline change, and the one that failed. 11.2.232 decides on **every frame** whether a doubtful patch
between the lips is the person's own open mouth or an object in front of it — taken 7211 times on one real job, going
the mouth's way 556 — and a judgement that flips between neighbouring frames *is* the flicker. Forcing the inner lip
contour to "face" removes the judgement.

It also removes it where an **object** is at the mouth. `unit232` caught it: *"a cup from below at the mouth: still an
object"* failed with a difference of 1.0 — a cup held to the lips would be painted over. Certainty cannot separate the
two either: the net gives an empty mouth 0.05 and a cup 0.00. Only 11.2.232's connectivity test can (an object runs in
one piece out of the face, a mouth is an island), so the judgement has to stay. **What must change is that it is taken
afresh every frame**, and the fix is to make it sticky — hysteresis, which is what VisoMaster ships as its Mouth Action
Detector. That is the next version's work, with tests.

The lip indices were verified rather than assumed, because FaceFusion's published indices are 68-point and a different
topology. On a real photograph: points 52–63 span 48.0 × 27.6 px and 64–71 span 40.8 × 10.6 px, with **all 8 inner
points inside the outer contour's hull**. On a rendered head the same test gives an implausible answer (an outer lip
contour taller than it is wide), so landmark checks must not be done on renders.

## Ruled out by measurement

| Candidate | Why not |
|---|---|
| A better or higher-resolution swap model | `inswapper_128` is **bit-exactly deterministic** on CPU (max difference 0.000000 on identical input twice). It is not a flicker source. A 256 px model costs 4–8× and would make hallucinated teeth bigger |
| Compositing the footage's own mouth interior | Shipped **off by default** in all three tools that offer it, no independent evidence it looks good, reported broken five times in five months with an open unanswered report of a "crooked" mask, and it conflicts with the occluder — an object at the mouth gets composited back as if it were mouth |
| `cv2.seamlessClone` / Laplacian pyramid blending | Measured worse than the alpha paste on stability by a wide margin (Poisson's DC level is fixed by the boundary, which is exactly where the mask edge moves), and 40× slower. Also mutates its mask argument in place |
| Blind temporal-consistency post-processing | 0.25 FPS on CPU — four seconds a frame |
| Rebuilding detection around `det_faces_avg=0.58` | A broken ratio, not a detection failure: its numerator counts only the main pass while its denominator counts every call. Recall tested directly — the face was found in **all 30 cases** across frame-fill 20–80 % and detector input 256–640, at scores 0.56–0.89 |
| Turning the dense optical flow off | Left exactly as it was. The research measured that preset 1.7× worse than no compensation below ~3 px, but the path never fired on any clip here, so there is no evidence either way and changing it would be the same mistake |

## Two corrections to earlier readings of the logs

Both were conclusions drawn from a log field without checking what it counted, and both were wrong:

- **`det_faces_avg=0.58`** was reported as the detector missing faces. It is not (above).
- **`occ_cut=0/70`** was reported as "the occluder never fires on these clips". It counts the colour-novelty occluder,
  not the XSeg network. Measuring what the pipeline actually cuts — inside the eroded face outline — gives: nothing in
  front **0.2 %**, a dark object 7.9 %, an **ice-cream bar 10.2 %**, a hand with fingers apart 33.4 %, the skin-coloured
  smooth bar of the current test clips 43.3 %. The model is behaving correctly, and the ice-cream bar reproduces a real
  job's 9.9 % average almost exactly — which is the calibrated test clip that was missing.

## Settings

| name | default | what it does |
|---|---|---|
| `ENHANCE_GPEN["blend_ema"]` | 0.6 | how far the restorer's strength is eased from the frame before (0 = 11.2.239) |
| `kps_roll_ema` | 0.25 | how fast the eye line's angle follows (0 = 11.2.239, no damping of roll) |
| `mask_least` | 0 | 1 = combine the cut maps by the least of them instead of their product |
| `mask_firm_sigma` | 5.0 | the blur used in that soft threshold, at 256 px |
| `mouth_keep` | 0 | 1 = never cut inside the lips (too blunt: it paints over an object at the mouth) |

## Tests

`unit231`, `unit232`, `unit233`, `unit234`, `unit236` and `unit239` all pass on the final files (16 of 16 on
`unit239`; two of its checks were rewritten, one that asserted the old version string and one that grepped for a line of
code this version renames). Whole jobs on the shipping files: a kiss clip 150/150 frames painted, an open-mouth clip
84/84, no tracebacks. The zip matches the tested copy.
