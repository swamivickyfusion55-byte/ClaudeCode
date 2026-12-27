# SDOS-238 — SetAside: a rarely seen person with a stale Detect picture is swapped again

**Pack:** v11.2.238, built on v11.2.237. `identity_gallery.py`, version strings. Goes with app **1.2.77**.

## Reported (job B0603311, 11.2.237)
Person 1 swapped on 1 % of the frames (`UNPAINTED person 1: 1560 frames 0-1559`), person 2 on 78 %. The log gives the reason:
`person 1: no extra views (not proven by the other person) · Detect picture matches them at best 0.06`.

## Cause
11.2.236/237 set a Detect picture aside only when views of that person had been collected to replace it, and 11.2.237's together-rule needs EVERY picture to
match nobody. Person 1 is rarely on screen and never on screen beside person 2, so no views could be collected; their picture (0.06, from another video)
was kept and went on blocking them for the whole video. Reproduced exactly: a clip where person 1 is visible on 22 of 150 frames and never with person 2 -
**0 of 150 frames painted for them.**

## Change
A picture that matches no face anywhere in the sample is also set aside without a gallery, but only where it is clear who the person must be: the sample
really saw faces, two or more people have pictures, the faces no picture explains are all ONE person, and that person's gender does not contradict this
slot's. Three faces on screen, or a face plainly of the other gender, leave the picture alone - there it is the only thing keeping a stranger out.

## Results (whole jobs, real tracking and masks, stand-in for the swap network)
| | 11.2.237 | 11.2.238 |
|---|---|---|
| rarely seen person, stale picture: frames painted for them | 0 of 150 | 124 of 150 |
| the same with a good picture | 150 | 150 |
| both pictures from another video (kiss) | 0.80 / 0.89 | 0.80 / 0.89 |
| one stale, one good / both good / side view / open mouth / front kiss | unchanged | |

`unit236.py` (25 checks, 3 new), `unit234.py`, `unit232.py`, `unit231.py`, `unit233.py`: all pass. `e2e.py` through the running Space: 9 checks pass.

## The trade-off, stated plainly
A person who is NOT in the video cannot be told from a person who IS there with a stale picture: both read 0. When one unexplained face is on screen, that
face may now be given this person's replacement where the job's own evidence allows it. Keeping the picture instead left a real person unswapped for a
whole video, twice reported, so this is the better of the two. Capturing each person in Detect from the video being processed avoids the question.

## Not covered
Three or more people on screen; the user's own footage; why only the first part of a split finished (no log from the other Spaces).
