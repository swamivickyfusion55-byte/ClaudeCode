# SDOS-236 — Gallery: missed swaps from a Detect picture, and a cleaner side-view kiss

**Pack:** v11.2.236, built on v11.2.235. New `identity_gallery.py`; `swap_engine.py`, `core_pipeline.py`, version strings. No app change (latest app 1.2.75).

## Reported
Missed swaps and a kiss-contact anomaly (two job logs of 11.2.235, same length, 1653 frames).

## Cause of the missed swaps
In the second job person 1 was not swapped on frames 0-1439 and swapped on every frame after. In the first job, with no Detect picture for them, they were swapped from the start. A person with
a Detect picture is bound only if a face reads 0.18 or more like it, or after 45 sightings in a row with proof. A picture that fits nobody (the app keeps pictures per slot across videos) or
one taken from a very different angle is therefore **worse than none**. Reproduced: a stale picture left the person unswapped for the first 45 frames here; in a kiss with a stale picture,
person A was never swapped (150 of 150 frames) and person B's original showed on 102.

## Change 1: the identity gallery
Before the job, 16-48 frames spread over the whole video are looked at. For each person, views are collected that the other person proves (recognised on another face in the same frame, only
two faces on screen, faces not lying over each other, not the wrong gender, several agreeing and seen often). They are compared as well as the Detect picture (from 0.40 up). A picture that
matches nobody anywhere (best under 0.25) is set aside: the person is then found like one without a picture, and the log says so. With one person, three or more faces on screen, or no picture
that matches anyone, nothing changes. Switch: `gallery` in `_P`.

## Change 2: side-view kiss
The face behind was painted as a slab with straight edges; 45 % of its visible skin stayed original (20 % to the straight dividing line, 13 % outside its own badly placed outline, 11 % the
face map). More room round that face's outline (`side_behind_pad` 0.11) and a softer line (`contact_side_soft` 0.10). Replacing the line by the front face's outline was tried and was worse.

## Results (11.2.235 -> 11.2.236; whole jobs, real tracking and masks, stand-in for the swap network)
| | 235 | 236 |
|---|---|---|
| stale picture: frames not swapped, moving side view | 46 | 0 |
| stale picture in a kiss: person A / B showing the original | 150 / 102 of 150 | 0 / 0 |
| side-view kiss, hidden person: painted share | 0.76 | 0.80 |
| ... frames losing more than 30 % | 38 | 0 |
| ... largest one-frame change | 0.17 | 0.09 |
| the same in the dark: frames losing more than 30 % | 29 | 16 |
| moving side view / open mouth / head turning away | unchanged | |
| a third person standing in the shot | 46 frames missed | 46 (nothing learnt, as designed) |

`unit236.py` (14), `unit234.py`, `unit232.py`, `unit231.py`, `unit233.py`: all pass. `e2e.py` through the running Space (real swap network): 9 checks pass.
Time: the look over the video took 8-13 s here.

## Not fixed
- A face lost by the detector for over 10 frames in a kiss jumps back about 30 px on one frame (from 11.2.232). Following it longer was tried and was worse.
- With three or more faces on screen, or two stale pictures, nothing is learnt.
- The app keeps Detect pictures when a new video is picked; an app change would stop stale pictures at the source.
- The user's footage was not looked at; the unswapped stretches of the first job (e.g. frames 936-1319) are not diagnosed.
