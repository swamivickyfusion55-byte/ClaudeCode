# SDOS-237 — FreshStart: Detect pictures from another video no longer stop the swap

**Pack:** v11.2.237, built on v11.2.236. `identity_gallery.py`, version strings. Goes with app **1.2.76** (which clears those pictures at the source); each works without the other.

## Found while answering "what is clearing the old Detect pictures for?"
v11.2.236 sets aside a Detect picture that matches nobody in the video, but only when the OTHER person's picture still works (it needs a recognised person to prove the views from).
**With every picture left over from another video, 11.2.236 painted nothing at all**: measured on a two-person kiss, 0 of 150 frames, both people.

## Change
When every person has a picture and none of them matches any face anywhere in the sample, the pictures are set aside together and the people are found as if none had been captured.
Guarded: at least two people, and the sample must really have seen faces (a confident face in at least a third of the sampled frames, at least 5), so a quiet video keeps its pictures.

## Results (whole jobs, real tracking and masks, stand-in for the swap network)
| | 11.2.236 | 11.2.237 |
|---|---|---|
| both pictures from another video, kiss: painted share person A / B | 0.00 / 0.00 | 0.80 / 0.89 |
| the same, moving side view | 0.00 / 0.99 | 0.91 / 0.99 |
| one picture stale, one good | 0.80 / 0.89 | 0.80 / 0.89 |
| both pictures good | 0.80 / 0.89 | 0.80 / 0.89 |
| moving side view, open mouth, front-view kiss, dark kiss | unchanged | |

`unit236.py` (20 checks, 6 new), `unit234.py`, `unit232.py`, `unit231.py`, `unit233.py`: all pass. `e2e.py` through the running Space (real swap network, upload, detect, job, download): 9 checks pass.

## Limits
- With three or more people on screen nothing is learnt, so a stale picture still holds that person back.
- A video whose sampled frames hold almost no faces keeps its pictures (by design).
- Rendered heads and a public clip, not the user's footage.
