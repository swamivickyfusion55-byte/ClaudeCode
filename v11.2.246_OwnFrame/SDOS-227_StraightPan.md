# SDOS-227 — StraightPan: the camera orbit pans the whole background, straight

**Pack:** v11.2.227, built on v11.2.226. Engine `aequus-1.2.227-straightpan`. Only `depth3d.py` changes (the orbit's paths) plus the
version strings. App: 1.2.73 is unchanged and stays (the setting is the same).

**Asked:** "In strong and Ultra Strong. In the camera movement version, background doesn't move like when a camera moves
horizontally, it even gets disfigured/wavy. Pls fix that."

## What was wrong (the 226 camera orbit)
1. **A floor gradient in the background.** The background's depth still ran from 0 at the top to 0.35 at the bottom (the sway's
   guess that the lower part is a floor, nearer). With the still plane at the people's depth the top slid more than the bottom, so
   straight vertical edges (a door frame, a wall corner) leaned 8-11 px over a screen height. A camera moving sideways shifts a flat
   backdrop by the same amount everywhere.
2. **Bumps of "person depth" over the background.** The people's depth field was the larger of the blurred mask and `alpha x 4`. The
   segmenter answers faintly over the background (alpha about 0.08 measured; furniture, clothes, shadows more); x4 turned those into
   patches that stand still (the people's depth) while the picture around them slides. That is the wavy look.
3. **A soft band that was too wide.** My first repair (a wider band) made lines beside the people bend 19-28 px; narrower is better.

## What changed (orbit only; Sway is untouched)
- The background is **one flat, far plane** (`orbit_bg` 0): every point moves the same sideways.
- Only **alpha over 0.45** counts as a person (`orbit_cut`), with the same grown mask; the faint answers do nothing.
- The soft band round the people is **0.6x** the sway's (`orbit_band`): the background is held still only at the people's outline.
- The sideways move is **0.85x** (`orbit_amp`), so the difference of depth between people and background stays as in the sway.
- With the **AI scene depth**, a quarter of its variation round its median is kept (`orbit_ai` 0.25): objects still differ a little in
  how far they slide, a flat wall no longer leans.

## Tests (synthetic still-camera room; white vertical lines drawn in at x = 100, 340, 1060, 1230; `line_probe.py`)
- Plain room, no people: the 226 orbit leaned the lines +8.2 / -8.3 px (Strong) and +11 / -11 px (Extra) top to bottom; 227: 0.0.
- Room with people: far from the people tilt 0.0 and waviness 0.0; beside them (50 px away) tilt at most 4-8 px, waviness under 3.5 px,
  while the lines themselves move 25-40 px.
- With the AI depth (Strong): tilt at most 7 px, waviness at most 2.3 px.
- **Sway is unchanged:** 227 against 226, depth look + motion, Normal / Strong / Extra / Strong + AI: 0 of 120 frames differ in each.
- End-to-end Ultra job (`results_227.txt`).

## Limits
- Next to the people the background is held still over a thin strip and is stretched there (as in Strong): a thin smear along the outline.
- A real camera also shows what lies behind the people as it moves; a flat video cannot.
- The orbit's background moves as one flat plane; objects at different depths in the background move together unless the AI depth is on.
