# SDOS-220 — Depth3DPlus: more depth in the 3D effect, and a strength setting

**Pack:** v11.2.220, built on v11.2.219. Engine `aequus-1.2.220-depth3dplus`. Changes: `depth3d.py`, plus the setting
`effect_3d_strength` (adapter, job). App 1.2.68.

**Asked:** "This is coming out very well in the depth + motion.. is there any further way to enhance the effect."

| | what | settings |
|---|---|---|
| Rounded people | A person's outline sits 35 % farther back than their middle (the middle is about 7 % of the frame's width in from the outline). As the view sways, the people turn a little, like solid figures, instead of sliding as flat cut-outs. | `round`, `round_reach` |
| Push in and out | Once every two sways, the view moves slowly in and out. Near things grow and shrink more than far ones (looming): a second depth cue on top of the side-to-side parallax. | `push` (1.2 %) |
| 3D strength | Subtle ×0.65, Normal ×1, Strong ×1.5: the sway, the push and the zoom that hides the border, and, in the depth look, the background's blur (×√k), dimming and shadow. | `effect_3d_strength`: subtle / normal / strong (the app's "3D strength"; missing = normal) |

These apply to every mode with motion (depth motion, pop-out + motion, depth look + motion); strength also applies to the
depth look. Ultra only, as before.

## Tests (`verification/depth3d217/`)
- **Steadiness** (people leaving, a cross-fade; largest frame-to-frame change of the effect): Normal 1.93, the same as 11.2.219;
  Strong 2.93, scaling with the stronger effect.
- **Faces at the sway's extremes:** no distortion at Normal or Strong (`sheet_220_sway_extremes.jpg`).
- **Motion:** `compare_219_220_normal_strong.mp4`, side by side: 11.2.219, 11.2.220 Normal, 11.2.220 Strong.
- **Cost:** about the same as 11.2.219 (the rounding is computed at 640 px).
