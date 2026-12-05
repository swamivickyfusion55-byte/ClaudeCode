# SDOS-224 — Depth3DExtra: an Extra strong 3D and an AI scene depth

**Pack:** v11.2.224, built on v11.2.223. Engine `aequus-1.2.224-depth3dextra`. Changes: `depth3d.py` (the effect),
`config.py` (the depth model's pinned address and checksum), small hooks in `core_pipeline.py` and `phoenix_api_adapter.py`
(the new setting `effect_3d_ai`). The swap is unchanged. App: 1.2.71.

**Asked:** "Can there be a further optimised stronger effect created in depth + motion", then "Please create one with 1 to 4
and also AI depth model."

## What is new
| setting | what it does |
|---|---|
| 3D strength **Extra strong** (`effect_3d_strength: extra`) | (1) Twice the Normal sway. The frame is drawn in two layers, so the larger sway does not stretch the background around the people: the background with the people taken out and what is behind them put back (as seen in the last half second, the camera's own motion followed; where never seen, filled from the background around them), and the people over it, each moved as one solid piece. (2) Distance haze on the background (depth look only): the farther, the more it goes towards a light, slightly cool tone (at most 14 %); the people get a little more clarity (+15 % local contrast) and colour (+6 %). (3) A slow "vertigo" push: the far background grows up to 3.5 % and back over 8 s, the people keep their size. |
| **AI scene depth** (`effect_3d_ai: on`, with the motion effects) | Each frame's depth from Depth Anything V2 Small (ONNX, 252 px high). The background is no longer a flat wall: a table or a lamp in front moves more than the wall behind. The people stay one solid piece each at the front, so faces keep their shape (SDOS-222). The background's depth is smoothed over frames (the model's own jitter), and never comes in front of the people. |

Subtle, Normal and Strong are unchanged: their output is identical to 11.2.223.

**The model:** Depth Anything V2 **Small** (Apache-2.0; the Base and Large models are non-commercial and are not used), the
ONNX export by onnx-community, pinned to revision `4472b736`, sha256 `afb6a5c2…`, 99 MB. It is downloaded from Hugging Face at
the first job that asks for it, and its size and checksum are checked. If it cannot be downloaded or loaded, the 3D effect
is made without it and the job's message says "AI depth not available (reason)".

## Tests
Test clips (synthetic, and a public sample photo; no user footage): a ray-cast room with known true depth (floor, walls,
pictures, two boxes, a drifting camera, two people cut out of insightface's sample photo walking across; `make_room.py`), and
insightface's sample photo `t1.jpg` seen by a slowly panning, zooming camera (`make_scene_pan.py`). All in
`verification/depth3d224/`.
- **The depth model on the room** (`ai_depth_probe_results.txt`): rank correlation with the true depth 0.94 on the
  background (0.89 over the whole picture), the people nearer than the background behind them on every frame, 283 ms per
  frame on 2 CPU threads. Its frame-to-frame change is about twice the true change, so the effect smooths it.
- **As the effect uses it** (smoothed, `ai_smooth_probe_results.txt`): rank correlation 0.92 on the background; it changes
  from frame to frame as much as the true depth does (0.0097 against 0.0089; 0.023 unsmoothed).
- **End-to-end Ultra job** (`results.txt`, item 4): Extra + AI depth applied on 60 of 60 frames, 0.92 s a frame (56 s for the
  3D pass after a 218 s swap); the job's message reads "3D: depth look + motion (extra strong) (AI depth)".
- **The download:** from an empty model folder, downloaded and checked in 3 s. A wrong file at the address fails the size /
  sha256 check, is deleted, and the video is made without the AI depth ("AI depth not available" in the message).
- **3D off is unchanged:** an Ultra job with 3D off on 224 and 223: 0 of 60 frames differ.
- **Normal is unchanged:** depth look + motion at Normal on 224 and 223 on both clips: 0 of 120 frames differ.
- **The look** (`sheet_224_normal_extra_ai.jpg`, `zoom_room_f90.jpg`): Normal stretches a picture on the wall across the
  space next to a head as the view sways; Extra puts the wall back there. A first version showed faint double copies of the
  wall pictures near the people: the background behind them was kept too long while the camera moved through a scene with
  real depth. It is now used only for half a second after it was last seen. The first haze (28 %) washed the background out;
  it is now 14 %.
- **Cost** (720p, 2 threads, the 3D pass alone): Normal about 0.36 s a frame, Extra about 0.6 s, Extra + AI depth about 0.9 s.
  An Ultra job's swap is about 4 s a frame, so Extra + AI adds roughly 15-20 % to an Ultra job.

## Limits
- What was never seen behind a person (they never move) is filled from the background around them, a soft patch. The depth
  look's background blur hides most of it; with "Background blur: None" it shows more.
- Something a person holds that the person mask misses (a cup, cards) moves with the background, not with the person.
- The AI depth is relative (near / far), not metres. Very dark or very plain backgrounds give it little to read.
- Two people are always at the same depth, as before: one in front of the other is not moved separately (doing so tears
  faces in contact apart).
