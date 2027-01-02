# SDOS-230 — TurnWarp, contact safe: the correction of SDOS-229 is not made on a face touching another

**Pack:** v11.2.230 (the pack first sent as 11.2.229 was withdrawn: see below). `swap_engine.py` (one rule in `_turn_amount`, one counter), `core_pipeline.py` (the log line), version strings.

## What happened
11.2.229 was sent after two rendered-head single-face clips and the unit checks, with a kiss clip and a frontal clip still to run. The kiss clip (two heads in profile, `verification/fastrestore/make_kiss3d.py`, turned 67-81 deg throughout) showed that 11.2.229 spoiled it: from 228 it differed in all 150 frames (228 against its own repeat: 22 of 150, mean 0.05), and frames 75 and 90 showed a grey patch in front of the mouth and a broken chin line. The guard of SDOS-229 judges the lips only; where two faces touch, the contact edge and the chin are placed by the rules of 11.2.210-215 and the correction moves the lower face under them. The pack was withdrawn the same hour (its zip removed).

## Fix
A face with partners (touching another face: `face._partners`) gets no correction; it is counted in the job log line ("N not touched because the face was touching another").

## Tests (verification/angle229)
- `unit229.py` 21 of 21 (two new: a face with partners is returned as it was and counted; an empty partner list is corrected as usual). `slots_check.py` passes.
- Kiss clip (phone-quality copy), 228 against 11.2.230: 26 of 150 frames differ, mean abs diff 0.07 (228 against its own repeat: 22 frames, mean 0.05). The log: 8 paintings corrected, 34 left as they were (lips would be cut off), 258 not touched (contact). The frames that changed most (131, 135, 136, the heads parting at 70-73 deg) look the same as 228 by eye, no damage.
- Frontal clip (the two-person room, 3D off): 228 against 229 differs by mean 0.52 / max 54, but 228 against its own repeat differs by mean 0.53 / max 50: that clip is not repeatable run to run, so nothing can be said beyond "no difference above its own noise"; the correction did nothing there (0 paintings: below the cap). The 11.2.229 code with the correction off equals 228 on both single-face clips.
- Single-face rendered-head clips (no partners, so unchanged by this fix): see SDOS-229.

## Limits
- As SDOS-229: modest gain, one synthetic head, never the user's footage.
- A face that is nearly touching another, but not yet counted as in contact, is corrected under the same guard as any other.
