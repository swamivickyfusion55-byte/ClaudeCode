# SDOS-219 — DepthSteady: the 3D effect follows people coming and going smoothly

**Pack:** v11.2.219, built on v11.2.218. Engine `aequus-1.2.219-depthsteady`. Only `depth3d.py` changes. App 1.2.67, unchanged.

Found by the tests that ran after 11.2.218 was shared (`verification/depth3d217/results.txt`):

| what | 11.2.218 | 11.2.219 |
|---|---|---|
| A scene with nobody in it | The segmenter's faint haze (mean 0.08, no pixel over 0.5) counted as a person, so an empty scene got the depth look (softened, dimmed) | "Nobody" means under 0.4 % of the frame clearly a person (over 0.5). An empty scene is left as filmed |
| People leaving or arriving | The effect switched off or on in one frame: a flash of the whole background | The effect fades over 0.5 s |
| A cross-fade between shots | Taken as a new shot when the mask changed a lot: the look jumped by 6.7 grey levels in one frame (depth look) | A new shot needs the picture to change sharply as well (mean 22 grey levels). A large mask change without one is followed more slowly. Largest step now 2.2 (depth look) and 1.9 (depth look + motion) |
| Hard cuts | Taken at once | Still taken at once (2 of 2 on the test clip) |
| An ordinary clip | - | Steady: largest frame-to-frame change of the effect 0.41 |
| The effect off (`none`) | - | Output identical to 11.2.217 (0 of 90 frames differ) |

Also tested: a group shot of six small, distant people. The bars stand behind the people and the depth look softens the room
behind them.
