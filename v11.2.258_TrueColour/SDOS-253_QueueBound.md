# SDOS-253 — QueueBound

Built on 11.2.252. **The video output is identical.** What changes is memory and disk churn.

Source: an outside proposal (SDOS-254, a v11.3.0 pack). Two of its four parts are taken, one is
deliberately not, and its version labelling is corrected.

## Taken: the decoded-frame queue is bounded by memory

The queue of decoded frames waiting to be swapped was bounded by a frame COUNT,
`max(48, min(chunk_n * 2, 240))`. Measured on a 600-frame job it sat **completely full, 240 of
240**. That is memory held for nothing: the swap is about a hundred times slower than the
decode, so a few frames of runway is all it can use.

| output | a frame | held before | held now | saved |
|---|---|---|---|---|
| 720p | 2.8 MB | 240 (633 MiB) | 18 (47 MiB) | **585 MiB** |
| 900p | 4.3 MB | 240 (989 MiB) | 11 (45 MiB) | **943 MiB** |
| 1080p | 6.2 MB | 240 (1424 MiB) | 8 (47 MiB) | **1376 MiB** |
| 4K | 24.9 MB | 240 (5695 MiB) | 2 (47 MiB) | **5648 MiB** |

`PHOENIX_FRAME_QUEUE_MB` overrides the 48 MiB budget, clamped to 8-256. The floor of 2 frames
keeps decode and processing overlapped even at 4K.

## NOT taken: a budget for the processed-frame queue

The proposal budgeted that queue too, at 16 MiB. On the same 600-frame job it never held more
than **2 of its 240**, so a budget there saves nothing it does not already save, and the only
thing it can do is throttle the writer. Left exactly as it was.

## Taken: the upload is hard-linked into the session, not copied

`os.link` with `shutil.copy2` as the fallback (another filesystem, or a link refused). The
upload does not change while the job runs, so session recovery still works, and a multi-GB video
is no longer duplicated on disk.

## Taken: the identity gallery indexes its faces by frame

It used to rescan every face with `fr.count()` and a full list comprehension inside its
candidate loop, which made the preparation pass quadratic. Now the frame membership is indexed
once. Behaviour is unchanged - the one ordering risk (`mate[0]`) is guarded by a test requiring
exactly two faces in the frame, so that list always holds exactly one item. It is correct, but
it runs once per job over tens of faces, so the saving is milliseconds.

## Corrected from the source pack

* Three disagreeing version labels (zip `v11.3.0`, config `v11.2.253`, engine still
  `1.2.252-seenshare`). All three now say 253.
* `__pycache__` compiled for Python 3.13 was shipped; the Space runs 3.10. Removed.

## Expected effect, stated plainly

Lower peak memory and less disk churn. **No change to the picture, and no speed gain to expect**
- the jobs this was measured against peak at 8-10.3 GB of 14.9 GB, so this buys headroom on long
or high-resolution jobs rather than fixing a failure anyone has seen.

## Tests

Unit suites on this pack: 252, 236, 246, 244, 243, 242, 241, 239, 234, 232, 231, 223, 209, 204,
176 all pass.

Measured end to end, 600 frames, two faces, 720p, one run each:

| | peak memory | time |
|---|---|---|
| 11.2.252 | 3.14 GB | 1305.6 s |
| the source pack (both queues budgeted) | 2.54 GB | **1459.5 s, +11.8 %** |
| **11.2.253 (this)** | **2.56 GB, -0.58 GB** | **1319.9 s, +1.1 %** |

So the saving is real and nearly all of it survives, while the 11.8 % slowdown does not: it came
from budgeting the PROCESSED-frame queue, the half left out here. The +1.1 % is one run against
one run and is within what run-to-run variation can account for; it has not been shown to be a
real cost, and it has not been shown to be nothing either.

The job's own line confirms the sizing: `IO-QUEUE: decoded frames capped at 18 (47 MiB of the 48
MiB allowed, 1280x720); processed frames 240, as before`.
