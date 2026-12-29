# Why the swap was not done on jobs C2851346 (14 %) and D0E34508 (53 %)

## The pattern across the eight jobs in those two logs

| job | mode | painted | identity gallery |
|---|---|---|---|
| 9B9904C8 | 2 faces | 100 % | yes, 9 and 6 views |
| A5C1864B | 2 faces | 100 % | yes, 10 and 10 |
| A0752318 | 2 faces | 99 % | yes, 6 and 6 |
| 2F4B4E43 | 2 faces | 93 % | yes, 1 and 10 |
| D2ACBE3A | 2 faces | 78 % | yes, 10 and 8 |
| 2523EDB6 | 2 faces | 77 % | yes, 10 and 10 |
| **D0E34508** | **1 face** | **53 %** | **none** |
| **C2851346** | **1 face** | **14 %** | **none** |

Both poor jobs are the only two that ran the SINGLE-face path. Both were submitted with one
replacement photo, so `slots=1` even though the dropdown said 2 faces.

## What the single-face path does differently

`_pairs_for_frame`, `max_faces == 1`: it compares every detected face against **one** embedding,
`_locked_emb`, averaged from the first three consistent frames of the video and then frozen. It
is cleared only on a shot cut, and C2851346 had `shot_cuts=0`.

    if on_head is not None and _id_sim(on_head) >= 0.20: best = on_head
    elif top_sim >= 0.32:                                best = top
    else:                                                return []      # nothing painted

So once the face leaves the previous box, getting it back needs 0.32 similarity to a snapshot of
the first three frames. If those frames were unrepresentative - one pose, one light - the rest of
the video can never clear the bar. C2851346's unpainted span is one continuous block, frames
**210-1805**, which is what that failure looks like.

The two-face path does not work this way: it builds an IDENTITY-GALLERY of 6-10 views per person
(SDOS-236) and admits a face relatively against the other person. The single-face path gets none
of that.

## Why the log does not say any of this

`return []` has no counter, and so do the `rs < _PICK_FLOOR` skips at swap_engine 5777 and 5984.
That is why C2851346 reports `ID-GATE {1: {'id_reject': 0, ... 'rel_below_floor': 0}}` and
`ID-WHY refusals per slot: {}` while 1612 frames went out untouched. Every statistic that should
explain the job reads zero. The only trace is `REVERTS=1612`, which says a frame was emitted with
nothing painted, not why.

## Confidence

Measured from the logs: the mode, the coverage, the absent gallery, the zero counters, the
continuous unpainted span. Read from the code: the frozen lock, the 0.20/0.32 thresholds, the
silent return. **Inferred:** that the 0.32 test is what failed on those particular frames. It
fits every number in the log, but the engine does not record it, so it is not proven.

## What would settle it, and what would fix it

* A counter on each silent skip, and one log line naming the reason a frame had no face. Then
  the next such job answers this question by itself.
* Give the single-face path the identity gallery the two-face path already has, or let the lock
  refresh on faces it has confidently painted, instead of freezing the first three frames.

## For the user, now

Supplying BOTH replacement photos keeps the job on the two-face path, which scored 77-100 % on
the same kind of footage. One photo silently selects the weaker identity logic.
