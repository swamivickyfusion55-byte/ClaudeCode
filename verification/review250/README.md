# Review of Grok's v11.2.250 ShapeHold and the Gemini SDOS (28 Dec 2026)

## The pack (built on my 11.2.248, ~90 changed lines)

| Change | Verdict | Evidence |
|---|---|---|
| `_turn_gate`: a face in contact snaps to full paint instead of slewing up | **Good, take it** | Kiss with gaps in the contact flag: frames under 0.9 paint 30 -> 18, under 0.5 19 -> 12, with no turn-away cost once the turn settings are left at 11.2.248's |
| `turn_away_off` 3.15, `turn_vote_away` 0.82, `turn_xfade` 0.45, `turn_contact_hold` 2.0 | **Harmful** | The four I measured and reverted on 27 Dec. Re-confirmed on the turn-away clip: paint on the side view (60-85 deg) 0.799 -> 0.718, paint past 95 deg 0.143 -> 0.191. A head turned away keeps the swap ~1.6 s longer |
| `_shape_collapsed` / `_hold_collapsed_shape` (the ShapeHold feature) | **Inert, and its cap is broken** | `_shape_hold` is not in `TrackState.__slots__`, so the counter assignment raises and is swallowed: 5 of 5 collapsed frames held where the comment promises at most 2. And it is never called - 0 calls on profbar, turn, handP (two faces) and profbar with one face |

ShapeHold sits in the `else:` of `if multi_face_safe:`, so a two-face job - a kiss, the case it
is written for - can never reach it.

Clips (grain + compression): kiss and profile-behind-a-bar are identical to 11.2.248; the
turn-away clip is worse as above.

## The Gemini SDOS

It states its own limit: "Archive uploads exposed directory structure, file counts, and byte
sizes rather than raw Python source lines." Its risk table is inference from byte counts.

Already in the code: One Euro on the 5 points (`kps_min_cutoff` 0.06, `kps_beta` 0.015);
dual-threshold hysteresis (`_KPS_ACCEPT` 0.50 / `_KPS_KEEP` 0.10); coasting then fade
(`trk_max_missed` 24, `PASTE_FADE_SEC` 0.5); scene-cut reset; Laplacian blur matching
(`sharp_cap`); ORT tuning exactly as recommended (`intra_op` = cores, `inter_op` = 1,
`ORT_ENABLE_ALL`) plus `cv2.setNumThreads`; a downscaled detector proxy (`DET_SIZE` 480).

Wrong about this code: `det_thresh` is 0.28, not ">= 0.6"; the Haar XMLs are not in the swap
path at all (only `patch_manual.py`, and it loads them from OpenCV's own data directory).

Would make the reported fault worse: a yaw taper to zero at 75 deg (today 78 -> 86) fades the
replacement out earlier, which is the "reverts to the original" complaint; `keep_thresh` 0.28 is
stricter than today's 0.10; 8 frames of coasting is less than today's 24.

Genuinely new and worth testing: INT8 for the auxiliary models with the swapper left at FP32,
async decode/encode, and DIS optical-flow warping of the previous mask.
