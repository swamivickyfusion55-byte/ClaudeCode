# SDOS-247 — RestoreSteady

**How much the restorer puts on a face no longer drifts from frame to frame as it did.**

## The change

`ENHANCE_GPEN["blend_ema"]` 0.6 → **0.80**. One number.

11.2.240 found this fault and added this easing for it, then set it too weak. Under grain the
amount restored still moved **0.027 of a 0.6 scale a frame** on a profile behind an object —
the same size 11.2.240 called a fault — with a worst single step of 0.085.

Measured at three values, monotone on both clips:

| | drift a frame, profile | drift a frame, turn | mean amount restored, profile | …turn |
|---|---|---|---|---|
| 0.60 (11.2.246) | 0.027 | 0.016 | 0.441 | 0.370 |
| **0.80 (this)** | **0.016** | **0.011** | 0.436 (−1.1 %) | 0.359 (−3.0 %) |
| 0.90 | 0.010 | 0.007 | 0.422 (−4.3 %) | 0.343 (−7.3 %) |

0.80 takes out a third to two fifths of the drift for 1–3 % less restoration. 0.90 takes out
more, costs 4–7 %, and lags a real change in the footage by about 0.4 s at 25 fps.

## Cost: none measured

Like for like against 11.2.246, both with `enh=GPEN`:

| grainy clip | paint steadiness 246 → 247 | drift 246 → 247 |
|---|---|---|
| profile + cover | 0.0575 → 0.0575 | 0.027 → 0.016 |
| turn 45° | 0.0566 → 0.0566 | 0.016 → 0.011 |
| hand over face | 0.0157 → 0.0157 | 0.020 → 0.011 |
| kiss | 0.1015 → 0.1015 | 0.062 → 0.060 |
| kiss, paint on the other person | 0.22 / 0.07 → 0.22 / 0.07 | |

70/70, 70/70, 70/70 and 150/150 frames painted. Unit suites: 246 13/13, 244 7/7, 243 10/10,
242 5/5, 241 12/12, 239 16/16, and 236, 234, 232, 231, 223 clean; unit229 fails the same 4 as
11.2.246 (one fewer than 11.2.245), all pre-existing.

## The blind spot that hid this through 11.2.240 and 11.2.242

The per-frame record of how much each face was restored held only the frames that **were**
restored: a skipped frame returned early and appended nothing. So a face alternating between
restored and not restored read as perfectly steady, and the harness's count of skipped frames
was always nil. A skipped frame is now recorded as −1.

## What this is NOT

The lead this version started from was "about a third of crops are skipped, so the face pulses
between sharp and soft". On every clip here — including deliberately softened, grain-heavy
footage — **the skip fired on no crop at all**, so that mechanism is untested, not confirmed.
Real jobs do skip about a third. If it is ever chased again, the record now carries the skips.

Two numbers that looked like findings and were artefacts of the measurement:

* An apparent violent pulse (0.2058, 0.1441, 0.1811, 0.1441 …) was **two people's faces
  interleaved in one list**. Per person the same clip gives 0.0145 and 0.0112 a frame. The
  drift figure means nothing on a multi-face clip.
* An apparent paint-steadiness regression (0.0478 → 0.0575) was `enh=GPEN` passed on one side
  of the comparison only. Like for like it is identical.

## Also in this version

* **11.2.246's steadier mask** for a face alone in the frame (`mask_ema_free` 0.20).
* **The head's turn wired to the main swap paths** (`face._turn_yaw_now` at
  `core_pipeline:9008` and `:9414`). It was set only in `_reuse_one`. CORRECTION (28 Dec): I
  first wrote that this left `_turn_amount` with nothing to read. That was wrong - it falls back
  to `track.turn_yaw`, which `_turn_read` does set and which IS declared in `TrackState.__slots__`
  (I had checked the slots with a regex that truncated the list). The wiring is still worth
  having, but it was never the reason nothing happened. This changes nothing today: the
  side-profile re-projection is
  switched **off** (`turn_warp = 0`), as 11.2.231 left it after finding that at 78–86° it moved
  the mouth out of the paint and the mouth vanished. Measured with the flag off: no change.
  If it is ever revisited, prove the mouth survives at 78–86° first — the angle is not the
  hard part.
