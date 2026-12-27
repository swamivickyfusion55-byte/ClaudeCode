# SDOS-247 — not shipped. The side-profile re-projection is OFF BY DESIGN.

**Do not ship this folder.** It is kept as the record of a lead that collapsed.

## What I thought I had found

unit229 reports 4 failures saying the re-projection applies nothing where its own tests
expect a full correction, and on the profile clip (yaw up to 83 deg) the trace shows it
firing on **0 of 70 frames**, in 11.2.245 and 11.2.246 alike. I called this a dead feature
and the likely cause of "the replacement is pasted at an incorrect angle on side profile".

## What is actually true

`swap_engine.py`: `"turn_warp": 0,  # 0 = 11.2.228. v11.2.231: OFF - on a real swap at
78-86 deg the mouth was moved out of the paint and vanished (SDOS-231)`.

It is a feature flag, deliberately set to off, with the reason recorded. 11.2.231 tried it
on real swaps, found it moved the mouth out of the painted area at 78-86 degrees, and turned
it off. The counters read zero because `_turn_amount` returns at its first line.

I should have read the flag before calling it a bug, and before offering it as the next fix.

## The wiring fault in here is real, but irrelevant while the flag is off

`face._turn_yaw_now` was set at ONE place, `core_pipeline._reuse_one` (the path that
re-pastes a cached face), and never on either main swap path, although `rec["turn_yaw"]`
carries the reading on every frame (the trace's `yaw` IS that field, 2-83 deg on the clip).
`TrackState` has no `turn_yaw` attribute, so the second fallback is always None, and nothing
sets `face._turn_yaw` on that path either. So even with `turn_warp=1`, a job that reuses
nothing (reused=0 on the profile clip) would still never re-project.

This folder adds `face._turn_yaw_now = rec.get("turn_yaw")` at core_pipeline:9008 and :9414.
Measured with the flag still off: no change, as expected (TURNWARP_STATS all zero on
profbar, turn and kiss; 70/70, 70/70 and 150/150 frames painted).

## If this is ever revisited

Turning `turn_warp` on is not a free win - it is the trade 11.2.231 already rejected. It
would need the wiring above AND evidence that the lip guard (`turn_warp_keep` 0.85,
`turn_warp_min_lips` 40) now holds the mouth at 78-86 degrees, which is exactly what failed
before. Test the mouth's survival first, not the angle.
