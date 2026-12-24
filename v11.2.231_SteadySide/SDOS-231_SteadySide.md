# SDOS-231 — SteadySide: a moving side view keeps its replacement; kisses in side view stay clean

**Pack:** v11.2.231, built on v11.2.230. `core_pipeline.py`, `swap_engine.py`, version strings. No app change (latest app 1.2.75).

**Asked:** "The moving side profile still reverts slightly to original, causing it look a visible flaw. Further kisses are not clean with back and forth to original and replacement with slight occlusion of faces. Please fix thoroughly" (with a Space log of 11.2.230).

No footage of the user was looked at. Test media: the public Lee Perry-Smith head scan (CC BY 3.0), a second head made from it with another identity (`bake_head_b.py`: likeness 0.08), phone-quality video (`make_moves.py`). The true pose and visible face of every frame are known. The measure is the **cover**: how opaque the replacement is over the truly visible face, frame by frame (`trace.py`, `cover.py`).

## What was wrong
1. **Moving side view.** The rule that gives a turned-away head its own face back (SDOS-213) followed the 3D model's reading between 78 and 86 deg. That model reads 83-85 deg for every true turn from 72 to 110 deg, so on a side view that moves the own face came through and went with every reading.
2. **People dropped for not being recognised.** A side view reads 0.0-0.35 as the person it is. With two people in the job a face under 0.25 was refused however exactly it continued the last frame (the user's log: 926 of 922 refusals of person 1 under that floor), and in a kiss both faces read 0.2-0.35 on BOTH people. A later step also traded the two people whenever the pair read 0.08 better the other way round, which at these values is noise.
3. **The covered face in a kiss was in the wrong place.** The detector fits a whole, narrower face into the part it can still see: 20-54 px (0.16-0.38 of the face height) away from the partner, differently on every frame. The carry of SDOS-210 for covered faces left side-view pairs out.
4. **The line between the two faces** stood at right angles to the stretch between their centres; with one head higher than the other it cut diagonally through both. The face map, shown both heads, took either for "the face".
5. **My side-profile lip correction (11.2.229 / 230)** chose its strength anew on every frame, and with the real swap at 78-86 deg could move the mouth out of the paint so that it vanished. It is switched off.
6. **AV1 videos** (two jobs in the log): OpenCV's own decoder has no software AV1, so the job ended at once with "Output video invalid or empty".

## What changed
- **Turned away or not** (`_turned_away`, `_turn_gate`): past profile the eyes fall together (nose offset over 2.6-3 eye distances; 0.5-2.3 in profile) and the face box gets narrow (0.61 at 60 deg, 0.55 at 80, 0.50 at 90, 0.46 from 100). A detection counts as turned away only when these agree; the detections 0.3 s before and after the frame vote; each change is one cross-fade of 0.27 s.
- **Continuity** (`_cont_admit`): a face at the same place, of the same size and with the same picture as this person's face of the last looks IS that person, recognisable or not. Not when the picture differs (a cut, a stranger), when it reads clearly as the other person (0.60; 0.35 when less certain), or when another tracked person fits the place. Such a pair is traded only when both faces can really be recognised as the other's (0.45).
- **Two side views touching** (`_SideHold`, `_side_flow`): from just before they touch until they are apart each face is carried by its own visible pixels. The detector corrects the face in front in full; for the one behind a correction away from the partner - the way a squeezed reading errs - counts for almost nothing, and the carry can never be further off than such a reading can explain.
- **The line** (`_own_side_edge`) runs along the faces, where the one in front ends; the partner's side is hidden from the face map (`_hide_partner`).
- **AV1 and the like** (`_make_readable`): converted once with the system ffmpeg; readable videos are not touched; an unreadable one is refused with a clear message.
- The job log has two new lines, `SIDE-HOLD` and `CONTINUITY`.

RESULTS

## Limits
- Tested on rendered heads, not on the user's footage. Real kisses have hair, hands and motion blur these clips do not.
- From 80 to about 88 deg the swap network still draws the face a little less turned than the head is. It now stays on there, steadily, instead of coming and going.
- The covered face's points are still about 0.12 of a face height off on average (it was 0.22): what lies behind the partner cannot be seen, and a cheek moves differently from a hidden mouth when the head leans.
- Long stretches where nobody was found (the user's log: several hundred frames at the start of a part) are not changed by this: there the person was not yet identified, or not in view.
