# SDOS-248 — HoldThrough (TRIAL: comparison with 11.2.247 still running when packaged)

Aim: stop the person's own face coming back on kisses, fast turns and side views. Source: a
reviewed outside proposal, applied only in the parts that did not show harm.

| Change | From | To |
|---|---|---|
| Occlusion guard on a carried (missed) face | 0.85 ramp | 0 |
| Occlusion guard while two tracks cross | 1.0 (marginal 0.75) | 0 (marginal, not crossing: 0.35) |
| Contact distance (face sizes between centres) | 1.25 | 1.85 |
| turn_away_off | 2.6 | 3.15 |
| turn_vote_away | 0.65 | 0.82 |
| turn_xfade (s) | 0.27 | 0.45 |
| turn_contact_hold (s) | 0.5 | 2.0 |

Left out, because they harm:

* `turn_away` 90: the 3D model tops out at 83-85, so the test would hardly ever pass.
* `turn_away_box` 0.47 and `turn_away_box_sure` 0.46: two calibrated past-profile heads (box
  0.48 and 0.47) no longer got their own face back (unit231). Kept at 0.53 and 0.51.
* The 8-frame gap hold: a missed frame already fades from the last paste, so the hold would do
  nothing mid-shot, and after a cut it could paste the previous shot's face onto the new one.

Known trade: on a head that does turn past profile the swap stays painted about 0.17 s longer
(12 frames over half paint against 7, at 30 fps). unit231's fade-timing check fails on this.

Unit tests: 246, 244, 243, 242, 241, 239, 236, 234, 232, 223, 209, 204, 176 pass. 231 fails the
one timing check above. 229 fails 4 or 5 at random on 11.2.247 and 11.2.248 alike.
