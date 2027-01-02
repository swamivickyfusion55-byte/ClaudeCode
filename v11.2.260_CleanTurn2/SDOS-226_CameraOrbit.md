# SDOS-226 — CameraOrbit: a "3D motion" choice, sway or camera orbit

**Pack:** v11.2.226, built on v11.2.225. Engine `aequus-1.2.226-cameraorbit`. `depth3d.py` (the motion), small hooks in
`core_pipeline.py` and `phoenix_api_adapter.py` (the new setting `effect_3d_motion`). The swap is unchanged. App: 1.2.73.

**Asked:** "Instead of background and objects shaking, would it be possible to make an effect of camera angle moving slightly left
to right and back. Will it give better and natural effect of 3D", then, after a side-by-side test video, "Both look similar to
me pls go ahead".

## What it does
- **Sway** (`effect_3d_motion: sway`, the default and what every earlier version does): the screen's plane is in the middle of the
  scene, so the people swing one way and the background the other, with a slow push in and out and a little up and down.
- **Camera orbit** (`orbit`, with the motion effects only: depth motion, pop-out + depth motion, depth look + motion): the
  still plane is the people's own, as for a camera moving round a subject it stays pointed at: the people stay where they are and
  only the background slides behind them, sideways only. No up-down, no push, no vertigo (Extra strong's slow push). The depth
  difference between the people and the background is the same as in the sway. As people fade in or out, the still plane
  moves between the screen's and the people's, so an empty scene sways as it always did and nothing jumps.
- Everything else (strength, the AI scene depth, the background blur, the rigid people and the soft band round them) as in 225.

## Tests (synthetic room, still camera; no user footage)
- **Sway is unchanged:** 226 against 225, depth look + motion on the room clip at Normal, Strong, Extra and Strong with the AI
  depth: 0 of 120 frames differ in each.
- **The orbit moves what it should** (`disp_probe.py`, read from the effect's own displacement maps, still-camera room):
  | | people (px, over the 4 phases of the move) | background (px) |
  |---|---|---|
  | Sway, Normal | -14.5 .. +8.0 sideways, 0.7 .. -6.6 up-down | about -2 .. +3 on the top wall |
  | Orbit, Normal | -2.9 constant (the zoom's offset) | -13.3 .. +14.0 |
  | Orbit, Extra strong | -5.5 constant | -26.5 .. +27.9 |
  The people do not move between frames in the orbit; the zoom margin (3.5 % per strength step) covers the background's swing.
- **Side by side** (`sway_vs_orbit_room_still_camera.mp4`): to the user's eye the two looked similar on the test room; the
  orbit differs in which things move, not in how much depth there is.
- **End-to-end Ultra job** (`results_226.txt`).

## Limits
- With people filling the frame (a close-up, a group shot) there is little background to slide behind them; the orbit then looks
  like a very small sway of the background. All people share one depth (a person standing behind another does not move apart).
- A real orbit also turns the viewpoint a little; a flat picture can only slide the background.
