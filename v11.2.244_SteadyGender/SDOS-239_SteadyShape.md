# SDOS-239 — SteadyShape: a side view with part of it covered no longer ripples

**Reported.** "In one frame, where part of the face was sideways, and lower part occluded, the face became wavy for a second."

## What was happening

Two separate things move the swapped face about while something is in front of it, and on a side view neither was held.

**1. The placement.** The detector's five points are a guess over the half of the face it cannot see. An arm across the
mouth and chin makes them jump from frame to frame. The smoothing those points already go through (One Euro) is built to
*relax* as speed rises, so a fast-moving head is not lagged — and it reads that jumping as speed, opens itself, and lets
the noise through. The crop the swap network is given is cut with the same points, so the drawn face itself changes as
well as where it lands. Measured on a rendered head turned 70 degrees with an arm crossing the lower face: the paste
moved **2–3 % of the eye-mouth distance from frame to frame** as the arm arrived and left, against **0.3 %** with nothing
in front.

**2. The painted shape.** On a side view the paint is the occlusion model's face map inside the landmark outline. In a
side-view *kiss* that map has been checked and remembered since 11.2.210; a side view with no partner had neither — the
raw per-frame answer went straight through, and round the edge of what covers the face it wavers.

Together: for about a second, while the arm crosses, the face ripples.

## What 11.2.239 does

**How covered is this face?** At the end of every face's mask the share of its own landmark outline (eroded 6 %) that is
left unpainted is recorded on the face — whichever rule took it away: the occlusion model's cut, the side view's face
map, or the colour test. Measured over the test clips: **0.0004 average, 0.002 worst with nothing in front; 0.021
average, 0.055 worst with an arm across the lower face** — far enough apart to switch on from.

This reading is taken at the *paste*, not in the tracker. The tracker runs a whole pass over the video before anything is
painted, so it can never know what is in front of a face; a first attempt that put the hold there measured as literally
no change, which is how the two-pass ordering came to light.

**The placement is held.** From 0.5 % to 3 % of the face left unpainted, this frame's five points are eased toward the
previous frame's by up to 0.55 — before the crop is taken, so the network sees the steadied placement too. A face that
really moves is not held: the easing is taken off by **the eyes' own travel** (0.06 → 0.14 eye distances a frame), which
an arm over the mouth does not disturb, so a head that turns or walks is placed by this frame's reading exactly as before.

**The shape is steadied.** On a plain side view the model's face map is now trusted only while it still finds face over
30 % of the face's own middle; when it does not, the last trusted map is kept for up to 8 frames (the crop is aligned to
the face, so it still fits) — the same rule a side-view kiss has had since 11.2.210. The painted shape is then eased from
the frame before by up to 0.6 while the face is covered. What covers the face is still cut on the very frame it arrives:
that cut is the occlusion model's own, applied after the easing and untouched by it.

Two other forms were built and measured on the same clips and are **not** used. The middle of three frames damped the
wavering less (0.0188–0.0236 against 0.0178–0.0225). Easing the face's RETURN only — holding nothing back as a cover
arrives — gave the lowest wavering of all (0.0144–0.0221) but left **20–50 % more of the face unpainted** behind a
passing arm, which is the original face showing through for a few frames: the wrong trade. Both remain as settings
(`side_shape_fast_cut`).

## Measured

Three rendered clips, one head turned 58–70 degrees, with an arm or another head across the lower face, and the same
clips with nothing in front. Figures are how much of the painted area changes from one frame to the next, as a share of
the visible face.

| clip | covered frames, 11.2.238 | covered frames, 11.2.239 | clear frames, 238 → 239 |
|---|---|---|---|
| arm, 62 deg | 0.0223 | **0.0178** (−20 %) | 0.0146 → 0.0150 |
| arm, 70 deg | 0.0244 | **0.0225** (−8 %) | 0.0163 → 0.0162 |
| another head, 58 deg | 0.0175 | **0.0155** (−11 %) | 0.0126 → 0.0125 |

Against the movement a clear frame has anyway, the *extra* movement caused by the cover falls by 22–64 %. Frames with
nothing in front are unchanged, as they must be: the reading never reaches the floor there.

The two costs, both on covered frames and both about a tenth of a percent of the face: paint landing on the cover
0.007/0.009/0.010 → 0.008/0.010/0.012, and face left unpainted 0.028/0.044/0.021 → 0.028/0.047/0.024.

## Settings (each 0 restores 11.2.238 exactly)

| name | default | what it does |
|---|---|---|
| `occ_steady` | 0.55 | how far the placement is eased toward the frame before while the face is covered |
| `occ_steady_lo` / `occ_steady_hi` | 0.005 / 0.03 | the share of the face left unpainted over which that rises to full |
| `occ_steady_move` / `occ_steady_move_hi` | 0.06 / 0.14 | the eyes' travel (in eye distances a frame) over which it is taken off again |
| `side_free_hold` | 1 | a plain side view keeps the last trusted face map when the model loses the face |
| `side_free_trust` | 0.30 | trusted while it finds face over this share of the face's own middle |
| `side_free_age_max` | 8 | for at most this many frames |
| `side_shape_ema` | 0.6 | how far the painted shape is eased from the frame before while covered |
| `side_shape_fast_cut` | 0 | 1 = ease the face's return only (measured: 20 % more of the face left unpainted behind a passing arm) |

## Cost

No new model and no new pass. One extra convex hull and erode per face per frame (~0.3 ms at 128 px) and three
128×128 float maps carried per face. Measured on the test clips: no change in run time beyond run-to-run scatter.
