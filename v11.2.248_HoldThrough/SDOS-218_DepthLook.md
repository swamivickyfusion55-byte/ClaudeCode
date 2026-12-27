# SDOS-218 — DepthLook: 3D without bars

**Pack:** v11.2.218, built on v11.2.217. Engine `aequus-1.2.218-depthlook`. App 1.2.67.

**Asked:** "Can this effect be created without the bar?" Then: build the depth look, both alone and with the motion.

| setting | app label | what it does |
|---|---|---|
| `look` | Depth look (no bars) | The people are left exactly as filmed. The background behind them is softened a little (Gaussian sigma 0.45 % of the width, about 6 px at 1280 px, like a mild phone portrait mode) and dimmed to 88 %. A faint, soft shadow of the people falls on it (up to 22 % darker, offset slightly right and down), so they stand forward of it, like a cut-out in a diorama. |
| `look_depth` | Depth look + motion (no bars) | The same, with the depth motion's gentle sway (as in 11.2.217). |

The background is blurred with the people taken out (a normalised blur), so none of their colours spreads into a rim around
them. Ultra only, as before; the other choices are unchanged.

**Tests** (`verification/depth3d217/results.txt`):
- On a 720p job output: 264-310 ms per frame.
- Full Ultra job with `look_depth`: applied (28 s on a 233 s job); the message reads "3D: depth look + motion".
- Edges: clean around the hair on the close-up and on a sharp-background clip (`sheet_depth_look*.jpg`).
