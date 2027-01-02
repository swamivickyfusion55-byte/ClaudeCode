# SDOS-222 — RigidDepth: the 3D motion no longer changes the shape of the face

**Pack:** v11.2.222, built on v11.2.221. Engine `aequus-1.2.222-rigiddepth`. Only `depth3d.py` changes. App 1.2.69, unchanged.

**Asked:** "with movement the shape tends to change, e.g. when face moves it becomes a bit slimmer and then normal and so on."

## What was wrong
The depth motion shifts each point of the picture by an amount that grows with its depth. In 11.2.217-221, two things made a
face's shift vary across the face itself, so the face was squeezed and stretched with the sway instead of moving as one piece:
1. The depth was softened across the people's outline: the soft edge reached inside the face, so its edges moved less than its
   middle.
2. 11.2.220's "rounded people" moved a person's middle more than their outline (on purpose, for volume, but it bends the face).

Measured on the warp itself (`warp_probe.py`, inside the face's box, every 5th frame):

| | uneven stretch across the face (worst / mean) | sideways squeeze (worst / mean) |
|---|---|---|
| 11.2.221 Normal | 18.5 % / 11.1 % | 11.3 % / 7.1 % |
| 11.2.221 Strong | 28.3 % / 17.0 % | 17.2 % / 10.8 % |
| 11.2.221 Normal, two people kissing | 21.6 % / 11.0 % | 12.4 % / 8.3 % |
| **11.2.222, all of the above** | **0.0 % / 0.0 %** | **0.0 % / 0.0 %** |

## The change
- **Rigid people:** a person's depth is the same all over them, up to and just past their outline (the mask grown by 3.5 % of
  the width, softened only beyond that). The face is moved as one solid piece: the same shift, turn and scale for every point
  of it. The change of depth to the background happens in the background just around the people, which takes up the motion.
- **Rounding off:** `round` = 0 (was 0.35).
- Unchanged: the sway, the push in and out (now a uniform scale of each person), strength, background blur, the depth look,
  the pop-out.

Switch: `P["rigid"] = 0` restores 11.2.221's behaviour.

## Tests
- Steadiness (people leaving): largest frame-to-frame change 1.90 (11.2.221: 1.94).
- `sheet_222_rigid.jpg`: 11.2.221 / 11.2.222 at Strong, and two people at Strong with no blur. Faces keep their shape; no
  tearing visible in the background around them.
- About the detector-based measure (`shape_probe.py`): the face's width / height read by the face detector still swings by
  about 4 % with 11.2.222. That is the detector reading a zoomed, resampled picture: in 11.2.222 the warp over the face is an
  exact uniform scale (0.9617 both ways on every point), so the face cannot change shape. The warp measure above is the direct
  one.
