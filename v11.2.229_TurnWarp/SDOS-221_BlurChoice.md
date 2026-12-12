# SDOS-221 — BlurChoice: the depth look's background blur is a choice

**Pack:** v11.2.221, built on v11.2.220. Engine `aequus-1.2.221-blurchoice`. App 1.2.69.

**Asked:** "Is it necessary that for 3d effect background needs to be so blurred?" Then: add the choice.

The blur is the least important of the depth look's cues (motion first, then the darkening and the shadow behind the people).
Setting `effect_3d_blur` (the app's "Background blur", shown with Depth look and Depth look + motion):

| choice | background |
|---|---|
| None | As sharp as filmed. The darkening (88 %) and the shadow behind the people stay. |
| Light (**default**) | Half the blur of 11.2.218-220 (about 3 px at 720p, Normal strength) |
| Normal | As in 11.2.218-220 (about 6 px) |

An app that sends no choice (1.2.67, 1.2.68) gets Light, half the former blur. Strength (Subtle / Normal / Strong) still
scales the blur, by √k.

## Tests
- All three choices on a clip with a sharp background (`verification/depth3d217/sheet_221_background_blur.jpg`). Background
  sharpness (Laplacian variance at the frame's sides): original 14.1, None 11.0, Light 10.4, Normal 9.9. With None, the whole
  drop from the original is the 12 % darkening (darkening alone would give 10.9): no blur.
- Steadiness (people leaving, depth look + motion, None): largest frame-to-frame change 1.94, as before.
- Code: every change read through (`Phoenix_v11.2.221_vs_220.diff`); the app compiled with no new error against 1.2.68.
