# SDOS-241 — SteadyMouth: the mouth-or-object answer is held across frames

**Reported.** Flicker with an open mouth, with rapid movement and at face contacts.

## The change

11.2.232's test stays exactly as it was. It is the only thing that can tell an empty open mouth from a cup at the lips:
the occlusion model reads the one **0.05** and the other **0.00**, so certainty cannot separate them, and only the shape
of the piece can — an object runs in one piece out of the face, a mouth is an island. 11.2.240 tried removing the test
altogether and had to ship it switched off, because removing it also removed it where an object is (`unit232`'s *"a cup
from below at the mouth: still an object"* failed by 1.0).

What changes is that the answer was **re-reached from scratch on every frame**. On one real job it was taken **7211
times** and went the mouth's way 556 — and an answer that differs between neighbouring frames *is* the flicker: the
footage's own mouth appears beside the drawn lip for a frame and is gone again.

The same answer must now come up **twice running** (`mouth_hold_frames`) before it is acted on:

- a verdict that merely alternates never accumulates two in a row, so it never reaches the picture;
- a real change — a mouth opening, an ice cream arriving — takes **one extra frame**;
- while the verdict says mouth but this frame's test does not find one, the last region that *was* a mouth is used
  again (the crop is aligned to the face, so it still fits), for at most `mouth_hold_max` frames.

Nothing here can paint over an object: an object is what makes the test say "not a mouth", and until the verdict has
actually changed, the model's own cut stands.

**One place votes** — the occlusion cut, once per face per frame, from `build_mask`. The side view's shape, the
visible-face limit and the object erase read the held verdict without advancing it. The erase path is also called from
the threaded key-frame pass, which runs **out of frame order**, so it is given no track at all and answers for itself as
before; this was checked in the code rather than assumed.

## Measured

| | ice-cream bar (calibrated clip) | open mouth |
|---|---|---|
| times the rule looked | 280 | 336 |
| times it put a mouth back | **0** | 196 |
| verdict changed | 0 | 4 |
| **one-off changes ignored** | 0 | **4** |
| last mouth reused | 0 | 4 |
| a new mouth waited a frame | 0 | 4 |

On the calibrated clip — which cuts 9.5 % of the face on 54 % of frames, against a real job's 9.9 % on 56 % — the bar
was judged an object on **all 280 looks** and never once mistaken for a mouth. The rule is simply right there, so there
was no flicker to prevent.

On the open-mouth clip four one-off flips were suppressed, and they cascade through the mask smoothing into 64 of 84
frames differing by about 1 luma level.

**Why no averaged metric shows this, and the lesson for every future measurement here.** Four suppressed flips in 336
looks is about **1 %**. A defect that is rare but visible averages to nothing over a clip: measured over the whole
output, 11.2.240 added −0.450 of instability over the footage's own motion and 11.2.241 added −0.448. Every averaged
measurement taken in this effort came back flat for the same reason. **The count is the measurement**, so the job log now
reports it directly: `the mouth-or-object answer changed N times and was ignored as a one-off M` — M is the number of
single-frame flashes prevented, on the footage that matters.

## Cost, stated plainly

An object arriving at the mouth can be painted over for **one frame** before the verdict turns. That is the price of the
dwell, it is bounded at one frame, `mouth_hold_frames` tunes it, and `mouth_hold=0` reverts to 11.2.240 exactly.

## Settings

| name | default | what it does |
|---|---|---|
| `mouth_hold` | 1 | hold the mouth-or-object verdict across frames (0 = 11.2.240, re-decided every frame) |
| `mouth_hold_frames` | 2 | the answer must come up this many frames running before it is acted on |
| `mouth_hold_max` | 12 | a mouth region is reused for at most this many frames without being found again |

## Tests

`unit241`, 11 of 11:

- a verdict that alternates every frame is not acted on;
- **a cup held to the lips is never put back as face, on any frame** (11.2.240's defect — largest change to the map 0.000);
- a cup arriving at an open mouth: the mouth stops being put back;
- **a verdict that flips for a single frame does not reach the paint** — 1037 pixels held where 11.2.240 let it through;
- a mouth that really opens is put back from its second frame;
- a mouth not found again for a while stops being reused;
- `mouth_hold=0` restores 11.2.240 exactly;
- with no track nothing is held (the out-of-order erase path).

`unit231`, `unit232`, `unit233`, `unit234`, `unit236` and `unit239` all pass on the final files. Two fixes were needed
along the way and **both were in the tests, not the code**: `unit239` mocked `_mouth_is_face` with its old signature,
and one of the new checks used a face map whose mouth already reads as face, so there was nothing to put back — the
state trace showed the hold working correctly and the test was wrong.
