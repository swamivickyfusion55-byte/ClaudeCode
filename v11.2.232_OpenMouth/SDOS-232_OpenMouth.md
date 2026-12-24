# SDOS-232 — OpenMouth: an open mouth stays the replacement's; no more flashes in a side-view kiss

**Pack:** v11.2.232, built on v11.2.231. `core_pipeline.py`, `swap_engine.py`, version strings. No app change (latest app 1.2.75).

## Reported
Flaws, flicker and an "extra elevation" round the lower lip when the mouth is open (job log of 11.2.231).

## Causes found
1. **Open mouth.** The occlusion net calls the dark inside of an open mouth, teeth and tongue "not face". They were cut out of the paint as if something were in front of the
   face, so the footage's own mouth showed through beside the lower lip drawn by the swap: a second edge, coming and going with the net's answer.
2. **Side-view contact, off the face.** The job log says a carried face was up to **13 face widths** away from where the detector saw it. `_SideHold` (new in 11.2.231) had no limit.
3. **Side-view kiss, single-frame flashes.** In full profile the two eye points all but coincide; the "is it a side view" reading fell under its limit for single
   frames (0.84, 0.24, 0.82), the kiss rule went off for that frame, and the older rules cut the covered face away: the original flashed.
4. **The moment two heads part:** the object cut came back at once, while the other head was still in the crop, and took it for an object.

## Changes
- `_mouth_is_face`: a doubtful spot that touches the lips, has next to nothing certain outside them and no certain way out of the face is the mouth: kept as face. An object (a bar,
  a finger, a spoon, a cup) is certain and runs out of the face in one piece: cut as before. Used by the object cut, the object erase and the side-view mask.
- `_SideHold`: a face the detector finds more than 0.55 of a face away is let go on that very frame; one not seen for 10 frames too. Not carried again for 12 frames.
- `_side_offset`: eyes closer than a third of the eye-to-mouth height with the nose well to the side = a side view, whatever the line through the eyes says.
- `_partner_info`: two faces that have just kissed count as partners until 0.35 of a face lies between them (at most 45 frames).
- Log: `OPEN MOUTH: ... kept as face on N of M looks`; `SIDE-HOLD` also says how often a face was let go.
- Switches in `_P`: `own_mouth`, `side_steady` (0 = 11.2.231), `side_let_go`, `side_blind`, `side_part_frames`.

## A fault in the test head, found on the way
The rendered test head carried its skin texture **upside down** since 11.2.213 (brows on the neck, red lips on the chin). Tests of 11.2.213 and 11.2.229-231 were run on it. It is the right way
up now, and it is the corrected head that showed cause 3, which the old one had hidden. The clips here were made anew; the older versions' notes were not re-measured.

## Results
@@RESULTS@@

## Limits
- Rendered heads, not the user's footage. Dark or very blurred footage may still behave differently.
- Food lying entirely between the lips, held by nothing and touching neither lip's outside, may be painted over like a tongue.
- In a side-view kiss the covered person's visible sliver is painted 40-90 %, evolving smoothly; next to the front head's edge a narrow strip stays the original.
