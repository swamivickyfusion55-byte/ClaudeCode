# SDOS-216 — GenderTag: face detection sends each face's woman / man reading to the app

**Pack:** v11.2.216, built on v11.2.215. Engine `aequus-1.2.216-gendertag`. One change, in `phoenix_api_adapter.py`.

**Asked:** "the male female tagging in the identified photos, and its correction is required."

## What was wrong
The app (since 1.2.62) draws an F / M letter under each face found by Detect, which the user can tap to correct. The letters
come from the Space's detect reply: the app looks for `sex=F,M,...` in its message. The Space never sent it. Its message was
only `Frame i/n · found k face(s)`. So the app had no reading: no letter was drawn, and tapping did nothing (the app returned
when there was no reading).

## The change
`api_detect_video_frame` appends ` · sex=` and one letter per face, in the order of the crops: F (woman), M (man) or ? (no
reading). The reading is the job's own (insightface `genderage`, `_det_gender`), from the same detection that makes the crops.
Nothing else changes: the job, its identity rules and its output are as in 11.2.215.

## Test (real models)
| picture | message |
|---|---|
| a woman and a man side by side (the bench's public test photos) | `Frame 0/1 · found 2 face(s) · sex=F,M` |
| insightface's `t1.jpg` group photo (4 leftmost faces) | `Frame 0/1 · found 4 face(s) · sex=F,F,M,M` |

(`verification/gendertag216`.) With app 1.2.65 the letters show, can be corrected by a tap, and are sent with the job as
`person_gender` (each slot's tag is shown on its tile too). An older app ignores the extra text after `found k face(s)`.
The reading can be wrong on a side view, a child or a heavily made-up face. That is why the tap to correct exists.
