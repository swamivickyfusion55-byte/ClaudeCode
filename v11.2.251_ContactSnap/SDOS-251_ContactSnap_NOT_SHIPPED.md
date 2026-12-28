# SDOS-251 — ContactSnap. **Do not ship.** Measured as a no-op.

Built on 11.2.248 with one change, taken from Grok's 11.2.250: in `_turn_gate`, a face in
contact returns full paint on that frame instead of climbing back over `turn_xfade`.

## Why it does not ship

I recommended this change on a measurement of my own that was wrong.

My gate test fed the **raw** contact flag, with gaps of 12 and 8 frames. The pipeline does not
do that: it feeds `_touch_now`, which already holds contact for `turn_contact_hold` (0.5 s = 15
frames) after it was last seen. Re-run with the real input, 11.2.248 has **0 frames** under 0.9
paint, so there was nothing for the snap to fix:

| fed to the gate | 11.2.248 | 11.2.251 |
|---|---|---|
| raw contact (my first test) | 30 frames under 0.9, 19 under 0.5 | 18, 12 |
| `_touch_now`, as the pipeline feeds it | **0, 0** | 0, 0 |

On the real kiss clip the gaps are longer than the hold (47 and 18 frames), so they do reach the
gate — but **0 of 146 readings on either face vote "turned past profile"**, so the gate never
fades there either, with or without contact.

Whole-clip result against 11.2.248 on kiss, profile-behind-a-bar, turn and hand: not one face
pixel differs by more than 0.2 opacity.

## And it carries a risk

The snap makes a one-frame jump of up to 1.00 in the gate's output where 11.2.248 moves at most
0.18. `unit231`'s check "touching another face: the replacement comes back by the fade and
stays" fails on it. That check is 11.2.231's deliberate design: every change is one even
cross-fade, because a stepped opacity is what the person sees as a flash.

## Also found

`unit241` hard-codes `ENGINE_VERSION.startswith("aequus-1.2.24")`, so it fails on any version
from 250 on, whatever the code does. That assertion needs replacing with a real comparison.
