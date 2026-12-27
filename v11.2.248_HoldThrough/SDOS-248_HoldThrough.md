# SDOS-248 — HoldThrough

Source: a reviewed outside proposal, applied only in the parts that did not show harm.

## Applied

| Change | From | To |
|---|---|---|
| Occlusion guard on a carried (missed) face | 0.85 ramp | 0 |
| Occlusion guard while two tracks cross | 1.0 (marginal 0.75) | 0 (marginal, not crossing: 0.35) |
| Contact distance (face sizes between centres) | 1.25 | 1.85 |

## Left out

* `turn_away_off` 3.15, `turn_vote_away` 0.82, `turn_xfade` 0.45, `turn_contact_hold` 2.0: on the
  turn-away clip, paint on the side view (60-85 deg) fell 0.799 to 0.718 and paint past 95 deg
  rose 0.143 to 0.191.
* `turn_away_box` 0.47 / `_sure` 0.46 and `turn_away` 90: heads past profile no longer get their
  own face back.
* The 8-frame gap hold: a missed frame already fades from the last paste, and after a cut the hold
  could paste the previous shot's face onto the new one.

## Measured against 11.2.247

Grain-and-compression clips: profile behind a bar, turn, hand, arm, bar, hair, kiss, smooch,
mouth, turn-away, three with forced detector misses, two with a coloured shadow on the face.

* **No visible difference**: no face pixel differs by more than 0.2 opacity on any of them. The
  guard value does change (kiss: 0.94 to 0.31 at most); the skin test passes on these synthetic
  faces either way, so the holes the change targets never open here. Real footage may differ.
* All but the turn-away clip were run with the turn settings still applied; turn-away was re-run
  on the final build and matches 11.2.247 exactly.

Unit tests on the final build: 246, 244, 243, 242, 241, 239, 236, 234, 232, 231, 223, 209, 204,
176 pass.
