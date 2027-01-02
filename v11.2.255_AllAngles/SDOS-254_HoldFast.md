# SDOS-254 HoldFast: a chosen face keeps its replacement (11.2.254)

Built on 11.2.253. Asked for: a chosen person never goes back to their own face in a kiss, behind something, or in an extreme side view, and the face is
pasted at the right place and angle.

## What was wrong

1. **One replacement photo sent as person 2-4.** The one-person path reads slot 1 in 12 places. For such a job the Detect picture was ignored, and the engine
   never knew where the head had been a moment before, so it had to recognise the face afresh on every frame; a side view fails that. User jobs C2851346
   (14 % painted) and D0E34508 (53 %) were of this kind. Inside the job a lone person is now slot 1, with their own picture, gender and skin tone.
   Also: when no face was at the old place, only the first detected face was kept, whoever it was; all are looked at now.
2. **Both faces lost at once.** The long hold of 11.2.176 needs the partner to be seen. With both lost the face was held still and faded, and the original
   returned (user job 6348F56B, frames 980-1003). `_HeadFollow` now follows the head by its own pixels, forwards from the last sighting and backwards from the
   next one, and joins the two. It lets go when the pixels no longer show the head (left the picture, a cut, turned away). A face first detected late is
   followed back to where its head came into view.
3. **The face behind in a side-view kiss.** Its paint stopped at a straight line at the front face's nose tip, so its eye and brow, which lie in the hollow
   above that nose, always stayed the original. It now goes up to the front face's real profile (`side_profile_line`). Where the face map loses part of the
   cheek although the picture there is unchanged, it stays face (`side_memory`).
4. **A head turned past profile** was given back too early and returned too late: the vote window is 0.15 s (was 0.30) and it returns on half the votes.

## Measured (synthetic heads, 253 -> 254, one run each)

| Clip | 11.2.253 | 11.2.254 |
|---|---|---|
| Kiss, one replacement sent as person 2: frames painted | 107 of 150 | 150 of 150 |
| Kiss, detector blind on frames 55-105: frames with nobody painted | 13 | 0 |
| The same at Optimized | 12 | 0 |
| Kiss, face behind: mean cover of its visible face / frames with a dip over 0.30 | 0.80 / 18 | 0.92 / 0 |
| Kiss 2 (kissD), face behind: the same | 0.71 / 29 | 0.91 / 0 |
| Kiss: paint on the partner's face, most on any frame | 0.20 (kiss), 0.14 (kissD) | 0.22, 0.18 |
| Turning away: paint at 60-85 deg / frames painted | 0.80 / 113 | 0.86 / 115 |
| Arm, hand, open mouth, turning, swinging heads | | the same |

Placement in the finished kiss at 75-90 deg: eyes 1.3 % of a face width off on average (worst 3.3 %), tilt 1.1 deg, turn 4.2 deg; 11.2.253 was as good (1.3 %, 1.1, 3.7).
The frame-to-frame change of the visible result in the kiss is about the same (4.6 grey levels before, 4.9 now). Speed was not measured on a full job.

## Limits

- Past about 100 degrees the face is out of view and the person's own cheek shows. Switching that rule off was tried: a faint eye landed on the temple.
- If the detector never finds a face, there is nothing to follow.
- `turn_warp` stays off (SDOS-231). A rule refusing a face that looks the other way in one-person jobs (`one_partner_out`) is included but off: no gain measured.

## Switches (swap_engine._P)

`head_follow` 0, `side_profile_line` 0, `side_memory` 0, `one_side_keep` 0, `turn_win` 0.30 and `turn_vote_back` 0.35 give 11.2.253's behaviour back.

## Log lines

`HEAD-FOLLOW` (every job), `ONE-PERSON` (jobs with one replacement), `one replacement, sent as person N`.
