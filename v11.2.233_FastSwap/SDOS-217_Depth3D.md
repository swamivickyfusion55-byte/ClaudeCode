# SDOS-217 — Depth3D: a 3D look without glasses (Ultra only)

**Pack:** v11.2.217, built on v11.2.216. Engine `aequus-1.2.217-depth3d`. New file `depth3d.py`; small hooks in
`core_pipeline.py` (after the job's own encode) and `phoenix_api_adapter.py` (the setting). App: 1.2.66.

**Asked:** "an option which gives 3D effect to the video. And the human characters appear to be 3d, without wearing the special
glasses." Chosen: pop-out, depth motion, both, and none; Ultra only; the effect in its own Python file.

## What a flat screen can do
True stereo 3D needs a different picture for each eye: glasses, or a 3D screen. A phone screen shows both eyes the same
picture, so reading or distance glasses make no difference either way. What a flat screen can show is depth that the eye reads
from overlap and from motion. The effects below use those two cues:

| setting (`effect_3d`) | app label | what it does |
|---|---|---|
| `popout` | Pop-out frame | Two thin white bars (at 30 % and 70 % of the width, 1.3 % wide) stand over the picture as the screen's plane. The people are cut out and drawn **in front of** the bars, so they seem to step out of the screen. |
| `depth` | Depth motion | Each frame gets a depth: the people near, the background far, its lower part (the floor) nearer than its top. The view sways gently, once to each side and back every 4 s. Near things shift more than far ones (motion parallax): the people move against the background, as when you move your head in front of a real scene. A 3.5 % zoom keeps the frame's border out of view. |
| `popout_depth` | Pop-out + depth motion | The sway, then the bars over the swayed picture. |
| none / missing | None | Nothing changes: the output is exactly as before. |

**Only on Ultra.** Asked on another tier, nothing is applied, and the log and the job's message say so. The app only offers it
with Ultra.

## How it works (`depth3d.py`)
- **The people:** MediaPipe's multiclass selfie segmenter (`selfie_multiclass_256x256`, the model the Skin tone step already
  downloads and uses). Every class except background counts as a person. The mask is refined along the picture's own edges
  (guided filter) and steadied over time: a small change follows at 55 % per frame, and a large one (a new shot or a fast move,
  mean change ≥ 0.18) is followed at once.
- **The pass:** runs over the finished video, after the swap and the encode, before the result is saved. Frames are decoded and
  re-encoded by ffmpeg with the BT.709 matrix and accurate rounding, at the job's own Ultra settings (x264 CRF 18). The audio
  is copied unchanged.
- **Failure:** if anything fails (segmenter missing, encoder error, cancel), the video is delivered without the effect. The
  job's message says "3D effect not applied (reason)".

## Tests
- **Colour:** passing a real job output (BT.709) through with the effect off gives a mean signed error of +0.08 / 0.00 / +0.07
  (B, G, R) and a mean absolute error of 0.95 levels. That equals a plain re-encode of the same file (0.95). A first version
  without accurate rounding came out 2 levels darker, which was fixed.
- **The modes** on a job output (two people, 720p, 120 frames): people found on every frame. Cost per frame: pop-out 150 ms,
  depth 164 ms, both 202 ms, plus the encode. That is small next to an Ultra job's swap, which is several seconds per frame.
  See `verification/depth3d217/sheet_modes.jpg`.
- **End-to-end jobs** (`bench_pipeline.py fx3d=...`, `verification/depth3d217/results.txt`): Ultra with both effects - applied (3D pass 16.7 s on a 257 s job, +6.5 %); Ultra with none - output identical to 11.2.216 (0 of 90 frames differ); Optimized with pop-out asked - not applied, the message says "3D effect: Ultra only, not applied".

## Limits
- The depth is people versus background, not a full depth of every object: a table in front of the people is treated as
  background. A real depth network (for example Depth Anything) would model every object but could not be downloaded or tested
  here. It can be added later.
- The pop-out works best when people cross the bars' positions. A person standing entirely between the bars shows the bars
  beside them, not behind them.
- The segmenter is made for people close to the camera (selfie model). Small, distant people are found less well; there the
  effect is weaker, and nothing breaks.
