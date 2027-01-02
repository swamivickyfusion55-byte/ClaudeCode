# SDOS-246 — SteadyMask

**A face that nobody is touching is painted through a steadier mask.**
Everything else reported as a cause of the flicker was measured and is not one.

## What changed

One setting, `mask_ema_free` (0.20), used in place of `mask_ema` (0.36) **only when no other
face is touching this one and nobody is in front of it**. In contact the mask keeps exactly
what it had. Setting `mask_ema_free` equal to `mask_ema` restores 11.2.245 exactly.

`kps_decompose` is present but **off**: see "What was ruled out".

## Why only when nobody is touching

Steadying every face alike was tried first. It helped where the fault is reported, and it
carried the paint further onto the **partner's** face in a kiss:

| grain + compression | paint moves a frame, now | steadier everywhere | onto the partner, now | steadier everywhere |
|---|---|---|---|---|
| profile behind an object | 0.0503 | **0.0475** | — | — |
| hand over a face | 0.0172 | **0.0157** | — | — |
| kiss, head A | 0.1005 | 0.0977 | 0.13 | **0.25** |
| kiss, head B | — | — | 0.08 | **0.17** |
| smooch, head A | 0.0767 | 0.0770 | 0.07 | **0.12** |

A kiss that paints across the other person is a worse fault than the one being fixed, so the
steadier rate is used only where it measured free.

## Cost

Measured on ten clips, each with grain and 700 kbit/s compression:

* **No delay.** `verification/ownframe246/masklag.py` finds the shift that best lines the
  steadier mask up with the one in use: **0 frames on every clip**.
* **No frame shows the original face** on any clip, and the deepest dip is unchanged.
* Bar, arm, hair, mouth, smooch and away are unchanged within the measurement.

## What was ruled out (and why each was believed)

| Reported as the cause | Measurement | Verdict |
|---|---|---|
| The smoothing of the five placement points | Four whole-job runs: placement jitter 0.735 against 0.729 (clean), 0.681 against 0.678 (grainy) | **No effect.** Off by default |
| The placement being 42.8 % off the truth | The paste matches the engine's **own** ArcFace alignment of the same reading to **0.022 %**; the reading is 7.03 % from truth | **Not a defect.** The 42.8 % is the residual a frontal five-point template must leave on a turned head — which is why it has been identical since 11.2.210 |
| The occlusion guard collapsing to 0.000 | 2 of 70 frames, both at clip start | **Warm-up only** |
| The fade back to the original past 78° of turn | With the fade off the paint is identical (0.0503 both); traced opacity is 1.000 on all 70 frames even where the weight reads 0.341 | **Already inert** since 11.2.231's turn gate |
| `mask_least` (minimum-combine) | On the two clips that finally exercise it, the paint is **less** steady: 0.0390 against 0.0360, and 0.0159 against 0.0155 | **Stays off** |

## About the keypoint decomposition

The frame-to-frame movement of the five points is split into a shift, a turn, a change of size
and a jiggle, each filtered by its own speed (`kps_decompose=1`). Against injected detector
tremble it is a real gain — a still head trembles 0.416 px a frame against 0.477, a turning head
0.197 against 0.211, with travel, a turn and an opening mouth all followed as before
(`verification/ownframe246/unit246.py`, 10 of 10). On footage it changes nothing, and the
detector trembles the same 1.4–1.5 px a frame on real faces as on the test head, so there is no
footage where it has been shown to help. It ships off.

Two of my own errors are recorded here because the tests caught them and the reasoning did not:
the first implementation gave every part a floor of 0.10 when the engine's base is 0.06, making
it **worse** than 11.2.245; and a wider filter for the turn — the whole original premise — made
the placement worse at every value tried, so the turn keeps 11.2.245's filter exactly.

## Measurement notes

* The pipeline is deterministic: the same pack on the same clip gives identical numbers
  (0.0503/0.0503, 42.61/42.61), so any difference between two runs is a real difference.
* `lag.py`'s ERROR is the template residual and is **not** a defect measure. `det_faces_avg` is a
  broken ratio. `occ_cut` counts the colour occluder in the test clip, not the XSeg net.
* `config.py` overrides several engine defaults (`kps_min_cutoff` 0.08, `kps_beta` 0.040 against
  the engine's 0.06 and 0.015). A sweep run against the engine's own defaults does not describe
  what a job does.
* `tremble.py` follows the **same person** between frames. Picking "the largest face" let a
  six-face picture swap people and read 25.70 px a frame of tremble where there was 1.42.
