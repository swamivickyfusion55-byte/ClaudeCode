# SDOS-255 AllAngles: the original face came and went under occlusion with movement (11.2.255)

Built on 11.2.254. Reported: with movement and something over the face, the face goes back to the original and returns; also looking down or sideways, partly or wholly
covered. The jobs' logs said "painted on 100 % of frames": that counts frames, not how much of the face is covered. Reproduced on new clips (people lying down, a kiss lying
down, an object crossing a moving head, a big arm over a head looking down).

## Causes, each measured, and what was done

1. **The detector does not see faces that lie on their side.** Found, side view: 10 of 10 upright, 3 of 10 at 60 deg, none from 105 deg (roll.py). The person was lost for
   seconds, or a dark spot beside them was taken for the face. The picture is now looked at turned to the other sides too (`_AngleSearch`): the sides that found somebody,
   the one a missing person last lay at, and the others now and then. Also for the app's Detect, the look over the whole video, and the photos.
2. **The turn rule on a lying head.** With the head tilted over 28 deg the 3D model's reading alone decided "turned away", and it says 83-85 deg for every true side view.
   User job A1644119: own face given back on 44 frames, partly on 53. The nose offset must now say so as well (`turn_away_off_tilted`).
3. **What is left of a covered face was taken for the object.** With most of a face covered the face map loses all of it from one frame to the next; the visible cheek and eye
   went back to the original, and the object rule (SDOS-214) left them there (user job 188115FD: 41 % of the face on 207 frames). Every place now remembers how it looked when
   it was surely face; while it still looks so it stays face (`_known_face`). A place that was covered stays covered until the map sees face there again.
4. **A folded outline.** As an object reaches the mouth the outline model folds up for a frame or two (to a sixth of its area), and the original flashed up. It is replaced from
   the frames around it; a reading that jumps off the face for 1-3 frames is dropped (`_clean_readings`).
5. **A kiss switching rules.** One odd reading turned a side-view kiss into a front-view one, or swapped the two sides. Both are now held (`side_hold_n`, `side_dir_n`).

## Measured (rendered heads, 254 -> 255, one run each; "bare" = the share of the visible face that shows the original)

| Clip | 11.2.254 | 11.2.255 |
|---|---|---|
| Head lying down, another head crossing it | 100 % bare (the background was painted) | 0.1 % |
| Lying head, object at the mouth: worst frame | 49 % | 4 % |
| Lying head, big arm: worst frame | 72 % | 3 % |
| Lying, looking down, 60-90 % covered: mean / frames over 25 % | 37 % / 40 of 80 | 10 % / 8 |
| Sitting, looking down and sideways, 60-90 % covered: mean / worst | 13 % / 100 % | 9 % / 47 % |
| Kiss lying down, person A: mean / worst / frames over 25 % | 22 % / 100 % / 35 of 150 | 12 % / 66 % / 24 |
| The same, person B: worst / frames over 25 % | 66 % / 10 | 19 % / 0 |
| The same, eyes over 0.15 face widths off: A / B | 62 / 8 frames | 28 / 1 |
| Upright kiss, hand, turn, open mouth, swinging heads, lone replacement | | the same within 1-2 % |
| Second upright kiss (kissD): A / B mean | 6.4 % / 10.7 % | 7.8 % / 9.6 % |
| Lying head turning away past 100 deg: mean | 22 % | 27 % (it is seen now, so the turn rule applies as for an upright one) |
| Time, kiss lying down / upright (real swap) | 587 s / 507 s | 601 s / 519 s |

Paint on the object in front: at most 0.7 % of the face (its edge).

## Tried and left out

- Placing a covered face by its visible pixels: better on one clip, worse on others.
- A smooth path between the clean frames before and after: the points were nearer the truth on six of six stretches, but more of the original showed (8.5 % -> 16.2 %).

## Switches (swap_engine._P)

`angles` 0, `known_face` 0, `clean_readings` 0, `side_hold_n` 0, `side_dir_n` 0, `turn_away_off_tilted` 0 give 11.2.254 back.
