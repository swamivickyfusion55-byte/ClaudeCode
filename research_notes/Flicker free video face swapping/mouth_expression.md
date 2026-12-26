# The mouth region in face swapping: flicker, doubling, open-mouth artefacts, and how to paint it cleanly

Scope note: everything below was gathered for a CPU-only (2 vCPU) insightface SCRFD + 106-landmark + `inswapper_128.onnx` pipeline with an XSeg occluder (`xseg_2.onnx`, 256x256) and an available-but-unused `bisenet_resnet_34.onnx`. Where a number is my own estimate rather than a source's, it is explicitly marked **[ESTIMATE]**.

One source could not be reached: `docs.facefusion.io` does not resolve from this session's network, so the official FaceFusion CLI documentation page for the face masker could not be read. Everything about FaceFusion below comes from its source code (GitHub raw + Hugging Face mirrors of forks) and its model repositories. That has to be allowed in the session's network settings to verify the CLI help text.

## Q1 — What is known about inswapper_128's handling of an open mouth?

### Takeaway
There is no authoritative, documented statement from InsightFace about open-mouth/teeth behaviour; the practitioner-level consensus visible in code is that the mouth interior is handled by *not trusting the swapper there* — both FaceFusion and Deep-Live-Cam ship explicit mechanisms to put the ORIGINAL mouth back over the swap (region/area masks and a dedicated `--mouth-mask`), which is strong circumstantial evidence that the 128px mouth interior is a known weak region. I could not find a primary InsightFace issue stating "inswapper does not reproduce teeth".

### Cited Findings
- `inswapper_128.onnx` is distributed as a ~554 MB file on multiple Hugging Face mirrors; the model is fixed at 128x128 output — [Hugging Face inswapper_128](https://huggingface.co/Thram/inswapper_128/tree/main)
- ReSwapper, the project that reverse-engineered InSwapper's architecture, states that **InSwapper's output changes body shape as well as facial features**, and that **"face alignment is handled incorrectly at resolutions other than 128"**, with a suggested fix of adding an offset to `dst` in `face_align.estimate_norm`, approximately `offset = (128/32768) * resolution - 0.5`. It also states the InSwapper and SimSwap architectures are very similar. — [ReSwapper](https://github.com/somanchiu/ReSwapper)
- Deep-Live-Cam's official README lists **"Mouth Mask"** as a headline feature: *keeps your own mouth visible while the rest of the face is swapped*, described as *retaining your original mouth for accurate movement*, exposed as the CLI flag `--mouth-mask`. — [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam)
- A DeepWiki analysis of Deep-Live-Cam says the mouth masking system *selectively retains the original mouth region while swapping the rest of the face*, using **106-point facial landmarks** to isolate the mouth area. — [DeepWiki: Deep-Live-Cam advanced topics](https://deepwiki.com/hacksider/Deep-Live-Cam/6-advanced-topics)
- FaceFusion exposes `mouth` (11), `upper-lip` (12) and `lower-lip` (13) as *excludable/selectable* parsed regions in `face_mask_region_set`, and a landmark **area** mask whose `mouth` entry is the 68-point indices `[48..67]` (the full outer+inner lip ring). — [facefusion/choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py)
- Teeth are a recognised hard region in the adjacent talking-head literature: an IJCAI-2025 paper reports *"significant hallucinations appear in the lower teeth"* and *"severe degradation of teeth details and surface textures, with blurred gaps between teeth"* in generated mouths. — [IJCAI 2025 #211](https://www.ijcai.org/proceedings/2025/211)
- In a blind-face-restoration-to-video benchmark, **teeth** are called out as the sub-region where single-image models and video models differ most, i.e. teeth are treated as a distinct, fragile structure. — [arXiv 2410.11828](https://arxiv.org/html/2410.11828v1)

### Inferences
- The decisive number is sampling, not model skill: a 128x128 ArcFace-aligned crop puts the inter-lip gap at roughly **12–20 px tall** for a typical "talking" opening and **25–40 px** for a wide open mouth **[ESTIMATE, from the ArcFace 112/128 template geometry]**. Individual teeth are then 2–4 px wide, i.e. below what a 128px generator can place consistently. A generator that must *hallucinate* 2–4 px structures from an identity embedding will place them differently on consecutive frames — this is the mechanical origin of "teeth flicker" independent of any masking bug.
- "Doubling" (two sets of lips / a ghost lip edge) is a *registration* symptom, not a generation symptom: it appears when the pasted crop's lip line sits 1–3 px from the original's lip line and the blend mask is soft enough that both are visible. On an open mouth the lip line moves the fastest of any facial feature, so landmark jitter translates directly into a doubled lip edge. The ReSwapper alignment-offset note is the same class of bug at a different scale.
- Because the swapper cannot see a correct mouth interior and cannot be made to produce one at 128px, every shipped tool converges on the same remedy — **composite the original mouth interior back** — which is the recipe to implement (Q5 gives the stable form).

### Gaps
- No primary InsightFace issue or paper was found that documents inswapper's mouth/teeth behaviour; InsightFace never published the training recipe or a model card for `inswapper_128`. Searches on "inswapper teeth / open mouth" returned only model-hosting pages.
- No published measurement of inswapper's output fidelity restricted to the mouth region (e.g. a mouth-crop LPIPS or teeth-region SSIM) was found.

## Q2 — FaceFusion's face mask types, in detail

### Takeaway
FaceFusion 3.x has **four** mask types — `box`, `occlusion`, `region`, `area` — produced by three different model families (XSeg for occlusion, BiSeNet for region, pure landmarks for box/area), and all three non-box masks share the same post-processing: Gaussian blur sigma 5, then clip to [0.5, 1] and rescale `(x-0.5)*2`. The mouth-relevant controls are region ids 11/12/13 and the 68-point area index list 48–67.

### Cited Findings
All from the current `master` sources unless noted.

- **Mask types and their generators** — `create_box_mask` (rectangle with per-edge padding + Gaussian blur), `create_occlusion_mask` (XSeg occluder models), `create_area_mask` (convex hull over selected **68-point** landmark groups), `create_region_mask` (BiSeNet face-parser argmax, filtered by selected region ids). — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- **Region ids (`face_mask_region_set`)**, exact dict:
  `{'skin': 1, 'left-eyebrow': 2, 'right-eyebrow': 3, 'left-eye': 4, 'right-eye': 5, 'glasses': 6, 'nose': 10, 'mouth': 11, 'upper-lip': 12, 'lower-lip': 13}`
  Note ears (7,8), earring (9), neck (14), necklace (15), cloth (16), hair (17), hat (18) are deliberately **not** exposed. — [facefusion/choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py)
- **Area ids (`face_mask_area_set`)**, exact dict (68-point indices):
  `{'upper-face': [0,1,2,31,32,33,34,35,14,15,16,26,25,24,23,22,21,20,19,18,17], 'lower-face': [3,4,5,6,7,8,9,10,11,12,13,35,34,33,32,31], 'mouth': [48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67]}` — [facefusion/choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py)
- **Ranges**: `face_mask_blur_range = 0.0..1.0 step 0.05`; `face_mask_padding_range = 0..100 step 1`. — [facefusion/choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py)
- **Occluder models**: `xseg_1`, `xseg_2`, `xseg_3`, all **256x256**, DeepFaceLab-derived, GPL-3.0; `xseg_1/2` shipped in `models-3.1.0`, `xseg_3` in `models-3.2.0`. With the setting `many`, all three are run and combined by **element-wise minimum** (i.e. the most aggressive cut wins) before blur/rescale. Input is resized to 256, scaled to [0,1], output clipped to [0,1] and resized back. — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- **Parser models**: `bisenet_resnet_18` (models-3.1.0) and `bisenet_resnet_34` (models-3.0.0), both declared at **512x512**, vendor `yakhyo`, MIT licence (2024). `create_region_mask` resizes the crop to 512, BGR→RGB, /255, normalises with ImageNet mean `[0.485,0.456,0.406]` / std `[0.229,0.224,0.225]`, NCHW, then `numpy.isin(argmax, region_ids)`. — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- **Box mask parameters**: `blur_amount = int(width * 0.5 * face_mask_blur)`; minimum blur area `max(blur_amount // 2, 1)`; each edge zeroed to `max(blur_area, padding_pct * dimension)`; Gaussian sigma `blur_amount * 0.25`. — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- **Shared post-process for occlusion/region/area**: `GaussianBlur(sigma=5)` → `clip(x, 0.5, 1)` → `(x - 0.5) * 2`. This is a soft threshold at 0.5: everything under 0.5 becomes 0, 1 stays 1. — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- **BiSeNet 19-class order is confirmed independently** (zllrunning/CelebAMask-HQ convention): `background, skin, l_brow, r_brow, l_eye, r_eye, eyeglass, l_ear, r_ear, earring, nose, mouth, u_lip, l_lip, neck, necklace, cloth, hair, hat` → mouth **11**, u_lip **12**, l_lip **13**. — [litert-community/BiSeNet-Face-Parsing-LiteRT](https://huggingface.co/litert-community/BiSeNet-Face-Parsing-LiteRT); same mapping in [yakhyo uniface parsing docs](https://yakhyo.github.io/uniface/modules/parsing/)
- **Deep-Live-Cam's `--mouth-mask` implementation** (read from `modules/processors/frame/face_swapper.py` on `main`): uses `landmark_2d_106` **indices 52–63** (12 outer-lip points, taken in index order as one polygon, the code's own comment calls them "the lip outline only"); the `mouth_mask_size` slider 0–100 maps to `s∈[0,1]` and scales points about the polygon centroid by `1 + 2s` (1x–3x), with points *below* the centroid getting an **extra** y-stretch of the same factor (so up to ~9x downward toward the chin at max); the bounding box is padded **10%** per side and clamped to the frame; the ROI polygon is filled hard, then feathered with a Gaussian of kernel `2f+1` where `f = max(1, min(30, min(box_w, box_h) // 8))`, sigma 0; the blend is `cutout * mask + swapped_roi * (1 - mask)` — the **original** mouth over the swap. `create_lower_mouth_mask` separately blurs with `mask_blur_kernel` (default **15**, forced odd, sigma 0) but that mask is **discarded by the caller**; the `face_mask` argument of `apply_mouth_area` is accepted and **never used**. — [Deep-Live-Cam face_swapper.py](https://raw.githubusercontent.com/hacksider/Deep-Live-Cam/main/modules/processors/frame/face_swapper.py)
- Some FaceFusion forks mirrored on Hugging Face contain a `create_mouth_mask` that builds a landmark convex hull then **erodes with a 21x3 kernel** and applies a Gaussian with a larger vertical sigma. — [fork mirror of face_masker.py](https://huggingface.co/spaces/myfr/facefusion/blob/main/facefusion/face_masker.py)

### Inferences
- The distinction that matters for your pipeline: **`region` is a *keep-list*** (paint only the selected parsed classes) while **`occlusion` is a *cut-list*** (remove what the occluder says is not face). Your current design uses only the cut-list, so a mouth interior that the occluder dislikes is simply *dropped* and the original shows through — which is sometimes right (teeth) and sometimes a visible hole (lips).
- The 21x3 erosion kernel in the fork is the right shape intuition: a mouth mask should be eroded **much more horizontally than vertically** (kernel wide, 1–3 px tall), because the lip corners are where double-lip edges appear and the vertical extent is what must track the real opening.
- The `clip(0.5,1)*2` post-process is a cheap and effective anti-flicker device: it makes the mask binary-ish in the middle and soft only in a narrow band, so small per-frame probability wobble (0.3↔0.45) produces **no** change in the output. Adopting exactly this in your mouth mask is a one-line win.
- Deep-Live-Cam's "extra downward stretch" exists because the lower-lip/chin boundary is where a swapped chin and an original mouth disagree most; the stretch hides the seam in the flat chin skin rather than at the lip edge.

### Gaps
- The FaceFusion **default** values for `face-mask-blur` and `face-mask-padding`, and the literal `face_mask_types` strings, live in modules not retrieved (`facefusion/types.py`, the defaults module). The ranges are confirmed, the defaults are not.
- `facefusion/processors/modules/face_swapper.py` returned **404** on `master`, so the per-model templates / mean / std for each swapper could not be read first-hand.

## Q3 — Face parsing for mouth/lip regions on CPU

### Takeaway
BiSeNet with the 19-class CelebAMask-HQ label set is the practical choice and you already have `bisenet_resnet_34.onnx`; mouth interior = class **11**, lips = **12** (upper) and **13** (lower). The main cost trap is that FaceFusion feeds BiSeNet at **512x512**, which is far too expensive on 2 vCPU — run it at 256 or 128 on a mouth-centred sub-crop instead.

### Cited Findings
- `bisenet_resnet_34.onnx` is **93.6 MB**; `codeformer.onnx` 377 MB; `gfpgan_1.4.onnx` 340 MB; `gpen_bfr_256.onnx` 75.8 MB; `gpen_bfr_1024.onnx` 285 MB; `gpen_bfr_2048.onnx` 286 MB; `dfl_xseg.onnx` 70.3 MB; `ghost_1_256.onnx` 515 MB, `ghost_2_256.onnx` 739 MB, `ghost_3_256.onnx` 856 MB; `blendswap_256.onnx` **1.66 GB**; `arcface_converter_ghost.onnx` and `arcface_converter_simswap.onnx` 21 MB each; `arcface_w600k_r50.onnx` 174 MB; `2dfan4.onnx` 97.9 MB. — [facefusion/models-3.0.0](https://huggingface.co/facefusion/models-3.0.0/tree/main)
- FaceFusion declares both BiSeNet parsers at **512x512** input with ImageNet normalisation (see Q2 citation). — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- The 19-class ordering is consistent across the yakhyo/uniface port and the LiteRT port; `jonathandinu/face-parsing` (a SegFormer port, not BiSeNet) uses a **different** ordering with nose at 2 and mouth/u_lip/l_lip at **10/11/12** — index lists are checkpoint-specific and must be verified per file. — [litert-community/BiSeNet-Face-Parsing-LiteRT](https://huggingface.co/litert-community/BiSeNet-Face-Parsing-LiteRT); [jonathandinu/face-parsing](https://huggingface.co/jonathandinu/face-parsing); [yakhyo/face-parsing](https://deepwiki.com/yakhyo/face-parsing)
- A LiteRT (TFLite) BiSeNet face-parsing build exists, i.e. the network is small enough to be targeted at mobile runtimes. — [litert-community/BiSeNet-Face-Parsing-LiteRT](https://huggingface.co/litert-community/BiSeNet-Face-Parsing-LiteRT)
- Grouping `mouth + u_lip + l_lip` into a single "mouth" category and `l_eye + r_eye + eyeglass` into one is an established reduction of the 19 classes to 11 semantic categories in the literature. — [AAAI 2020 paper using BiSeNet groupings](https://cdn.aaai.org/ojs/6832/6832-13-10061-1-10-20200524.pdf)

### Inferences — concrete recipe
- **Cost**: BiSeNet-ResNet34 at 512x512 is roughly a 10–20 GFLOP forward pass; on 2 vCPU with onnxruntime that is on the order of **1.5–4 s per crop** — far outside your 0.1–0.3 s budget. At **256x256** it is ~4x cheaper (**0.4–1.0 s** [ESTIMATE]) and at **128x128** ~16x cheaper (**0.1–0.25 s** [ESTIMATE]). Only the 128–256 range is usable, and only if you reuse the result. All four numbers are **[ESTIMATE]** — no source measured BiSeNet on 2 vCPU. Measure before committing; an ONNX `Resize` of the input graph plus `sess_options.intra_op_num_threads = 2` is the only change needed to try 256.
- **Cheaper placement**: you do not need the whole face parsed. Crop a **mouth box** from the 128 aligned face (lip landmarks + 25% margin, squared), resize that to 128x128, and parse only that. The mouth then occupies most of the 128 input, so the *effective* resolution on the lips is higher than a 512 whole-face parse, at ~1/16 the cost.
- **Stable mouth-interior mask from BiSeNet** (recipe):
  1. `probs = bisenet(crop)`; `cls = argmax(probs)`.
  2. `interior = (cls == 11)`; `lips = (cls == 12) | (cls == 13)`; `skin = (cls == 1)`.
  3. Confidence gate: accept `interior` only where `softmax(probs)[11] > 0.6` **[ESTIMATE threshold]** — the argmax alone is what flickers.
  4. `interior = interior ∩ fill(convexHull(lip_landmarks))` — a hard geometric cage so a mis-parse elsewhere (nostril shadow, dark beard) can never create an "interior" island.
  5. Keep only the largest connected component of `interior`; drop components under ~0.3% of the crop area **[ESTIMATE]**.
  6. Morphological close with a 5x5 ellipse, then the FaceFusion post-process: blur sigma 5 → clip(0.5,1) → `(x-0.5)*2`.
  7. Final paste mask = `hull_mask * (1 - interior_soft)` when you want the original interior to show; the lips themselves (12/13) stay **swapped**, which is what preserves identity around the mouth.
- **Do not** derive the mouth mask from the *reference/source* face parse — only from the **target frame**, because the interior you want to preserve is the target's.

### Gaps
- No source measured BiSeNet-ResNet18/34 ONNX latency on 2 vCPU; all CPU timings here are estimates.
- `bisenet_resnet_18` vs `_34` accuracy difference on lips specifically: not documented in any source found.
- Whether FaceFusion's shipped `bisenet_resnet_34.onnx` (yakhyo port) keeps the exact zllrunning class order was not verified against the file itself — it matches the yakhyo docs, which claim 11/12/13, but verifying by running one crop and colour-coding the argmax is cheap and worth doing before hard-coding.

## Q4 — Occlusion/parsing models mistaking a dark open mouth, teeth or tongue for an occluder

### Takeaway
This failure is real and structural — occlusion segmentation is trained with occluders as *background/not-face*, and a dark mouth interior is visually a hole — but I found **no published or community fix specific to it**; the shipped workarounds are all geometric gates (exactly what your pipeline's "open mouth with nothing in it" rule already is) rather than better models.

### Cited Findings
- Occlusion-aware face segmentation is defined as extracting face pixels from an occluded face where **occlusions are treated as the background class**; if the mouth interior lands in that class it is excluded from the face region. — [Voo et al., CVPRW 2022](https://openaccess.thecvf.com/content/CVPR2022W/VDU/papers/Voo_Delving_Into_High-Quality_Synthetic_Face_Occlusion_Segmentation_Datasets_CVPRW_2022_paper.pdf)
- DeepFaceLab's own paper gives XSeg's reason for existing: *"some state-of-the-art face segmentation models fail to generate fine-grained masks in some particular shots"*, and XSeg is a **few-shot** model the user trains per face set. — [DeepFaceLab paper, arXiv 2005.05535](https://arxiv.org/pdf/2005.05535)
- The DeepFaceLab XSeg guide's troubleshooting table lists "poor mask prediction" with the single prescribed fix: **create more diverse manual masks for training**; the guide names hair boundaries, glasses and facial accessories as the problem areas and **does not mention mouths or teeth at all**. — [DeepWiki: DeepFaceLab XSeg guide](https://deepwiki.com/iperov/DeepFaceLab/3.5-xseg-guide)
- Alternative architectural answers in the literature avoid masks for this region: FaceShifter learns to recover occluded regions self-supervised with no annotations; FSGANv2 adds an **inpainting generator** so the rendered face covers the whole segmentation mask. — [FaceShifter, arXiv 1912.13457](https://arxiv.org/pdf/1912.13457); [FSGANv2, arXiv 2202.12972](https://arxiv.org/pdf/2202.12972)
- FaceFusion's `many` occluder setting combines xseg_1/2/3 by **element-wise minimum**, i.e. a disagreement between occluders is resolved in favour of cutting more. — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)

### Inferences — what to do about it
- The element-wise-**min** combine is the wrong default for the mouth. For a mouth-zone occluder decision, combine by **max** (or median of three) so a single model's dark-mouth false positive cannot open a hole. If you run one occluder, apply a *higher* cut threshold inside the lip hull than outside it: e.g. cut where `xseg < 0.3` generally but only where `xseg < 0.1` inside the lip hull **[ESTIMATE thresholds]**.
- Your job log is already showing this signature: the occluder fired on **1078 of 1935** face-frames (56%) at a mean of **9.9%** of the crop, and the open-mouth rule fired on **556 of 7211** looks (7.7%). A 56% occlusion rate on footage that is mostly unoccluded faces is itself evidence that the occluder is cutting things that are not occluders; the mouth is the prime suspect, and `away from the mouth: 0 pieces` in the log says every cut piece was *at* the mouth.
- A reliable positive discriminator between "object in the mouth" and "empty open mouth" that does not need a model: inside the lip hull, compute (a) mean luma, (b) saturation, (c) the fraction of pixels whose hue is skin-like, (d) edge density. An empty open mouth is **dark, low-saturation, low-edge** with a bright near-horizontal teeth band at the top; an inserted object is usually either bright, saturated, or high-edge, and crucially **continues past the lip boundary** — test the connected component for whether it crosses the outer lip contour. "Crosses the lip contour" is the single most discriminative feature and is free. Treat a candidate occluder component as a real occluder only if **>15% of its area lies outside the lip hull** **[ESTIMATE]**.
- Teeth specifically are a *bright* region surrounded by *dark*; an occluder trained on hands/mics will often flag the bright band. Dilating the lip hull by 2 px and forbidding occluder cuts whose entire component lies within it removes that class of error outright.

### Gaps
- No community thread, issue or paper was found that documents the dark-mouth-as-occluder failure by name, nor any published fix. Searches on "open mouth treated as occlusion" returned only general occlusion-aware swapping papers. This appears to be undocumented folklore; treat the mitigations above as engineering, not as cited practice.
- Whether `xseg_2.onnx` in particular was trained with open-mouth negatives is unknowable — the DeepFaceLab XSeg weights have no published training-set description.

## Q5 — Temporal stability at the mouth

### Takeaway
No source publishes a mouth-mask temporal-stability recipe; the literature confirms the *cause* (per-frame independent inference, latent codes shifting between adjacent frames) and the shipped tools do nothing about it. The implementable answer is a small state machine: a landmark-derived mouth-open ratio with asymmetric hysteresis, plus EMA smoothing of the mask *field* and of the lip polygon, with the FaceFusion 0.5-clip soft threshold on top.

### Cited Findings
- Flicker in codebook-based face models is traced to **latent codes shifting between adjacent frames**, which changes the output visibly. — [DicFace, arXiv 2506.13355](https://arxiv.org/html/2506.13355v1)
- Frame-by-frame application of single-image models produces **jitter and flicker**, which is why video-specific networks exist. — [arXiv 2410.11828](https://arxiv.org/pdf/2410.11828)
- Alignment error itself is a flicker source: a parsing-guided transformer that **avoids pre-alignment** is reported to reduce *"artifacts and jitter caused by alignment errors"*. — [IJCAI 2024 #165](https://ijcai.org/proceedings/2024/165.md)
- Other published remedies: recurrent guidance from previously restored frames, and temporal layers inside diffusion models. — [arXiv 2411.16468](https://arxiv.org/abs/2411.16468)
- Deep-Live-Cam's mouth mask is computed **independently per frame** from landmarks 52–63 with no temporal term at all. — [Deep-Live-Cam face_swapper.py](https://raw.githubusercontent.com/hacksider/Deep-Live-Cam/main/modules/processors/frame/face_swapper.py)
- FaceFusion's masks are likewise per-frame; its only stabiliser is the blur(5) → clip(0.5,1) → `(x-0.5)*2` soft threshold. — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)

### Inferences — the recipe to implement
**(a) Mouth-open ratio (MOR) from landmarks.** Confirmed from Deep-Live-Cam's code, `landmark_2d_106` indices **52–63** are the 12 outer-lip points in polygon order. Define

```
lip_w = || P(outer-left-corner) - P(outer-right-corner) ||      # the two extreme-x points of 52..63
lip_h = || P(top-mid) - P(bottom-mid) ||                        # the two extreme-y points of 52..63
MOR   = lip_h / max(lip_w, eps)
```

Using extreme-x / extreme-y points of the 52–63 ring rather than hard-coded single indices makes this robust to pose and to any 106-index uncertainty. Normalising by `lip_w` (not by face size) cancels scale and most of the pose foreshortening.

Thresholds **[ESTIMATE — no source gives numbers for the 106-point set]**: closed mouth `MOR ≈ 0.08–0.15`; talking `0.20–0.35`; wide open `> 0.45`. Calibrate on your own footage by logging MOR for 500 frames and reading the histogram — it is reliably bimodal.

**(b) Asymmetric hysteresis (attack/release).** Two thresholds and two time constants, because opening is fast and real while "closing" is often a landmark dropout:

```
OPEN_ON   = 0.28     # enter open state
OPEN_OFF  = 0.18     # leave open state        (hysteresis band 0.10 wide)
attack    = 1 frame  # react to opening immediately
release   = 4-6 frames of MOR < OPEN_OFF before declaring closed   # ~0.2 s at 25 fps
```
All five numbers are **[ESTIMATE]**. The band must be wider than the frame-to-frame MOR noise of your landmarker; measure that noise on a held still frame and set the band to ≥3x its standard deviation.

**(c) Smooth the measure, not just the decision.** `MOR_s[t] = a*MOR[t] + (1-a)*MOR_s[t-1]` with `a = 0.5` while opening and `a = 0.25` while closing **[ESTIMATE]** — i.e. the same asymmetry at the signal level. Drive the mask's *vertical extent* from `MOR_s`, so the mask grows and shrinks continuously instead of switching.

**(d) Smooth the mask field.** Keep the previous frame's mouth mask warped into the current crop (your alignment matrix already gives you the warp) and blend `M[t] = max(0.6*M_warp[t-1], M_raw[t])` **[ESTIMATE weight]**. Using `max` rather than a plain EMA is important: it prevents the mask *collapsing* for one frame (the hole-flicker you see) while still letting it grow instantly. Follow with blur(5) → clip(0.5,1) → `*2`.

**(e) Smooth the polygon, not only the raster.** EMA the 12 lip points themselves (per-point, in the aligned 128 space, `a = 0.4` **[ESTIMATE]**) before building any hull. This is what removes the doubled-lip-edge shimmer, because the double edge comes from the polygon moving, not from the fill.

**(f) Shape the kernels anisotropically.** Erode the interior mask with a wide-flat kernel (e.g. 15x3 or the 21x3 the FaceFusion fork uses) so the lip **corners** are pulled in hard while the vertical opening is preserved; feather vertically more than horizontally (sigma_y ≈ 2x sigma_x).

**(g) Freeze on low confidence.** If the landmark score drops or SCRFD misses, hold the previous mouth state rather than recomputing — identical in spirit to the "hold the placement toward the frame before" behaviour your pipeline already has for occlusion.

### Gaps
- No source gives validated numeric thresholds for a mouth-open ratio on the insightface 106-point set; every threshold in (b)/(c)/(d) is my estimate and must be calibrated on real footage.
- The exact insightface `landmark_2d_106` index→name table could not be confirmed from a primary source (the mapping lives in `insightface/alignment/coordinateReg`, which the search did not surface; the 106-point layout originates from the **JD-landmark** dataset, Liu et al. 2019). The only *code-confirmed* fact is Deep-Live-Cam's use of 52–63 as the outer lip ring. Whether the inner lip is 64–71 is **my inference** from the 20-point mouth structure (12 outer + 8 inner), not a cited fact — verify by plotting indices on one frame before using inner-lip points.

## Q6 — Expression / lip-sync fidelity: alternatives to inswapper_128 on CPU

### Takeaway
There are real drop-in 256px ONNX alternatives in the FaceFusion ecosystem — HyperSwap 1a/1b/1c (403 MB each), GHOST 1/2/3 (515/739/856 MB), SimSwap 256, BlendSwap 256 (1.66 GB), UniFace 256, HiFiFace-unofficial 256, ReSwapper 256 — but none has a published CPU benchmark, and a 256px swapper is ~4x the compute of a 128px one, which on your already-1677 ms/swap budget means **~6–7 s per face-frame**. On 2 vCPU this is not viable for video; the mouth must be fixed with masking, not with a bigger swapper.

### Cited Findings
- HyperSwap: `hyperswap_1a_256.onnx`, `hyperswap_1b_256.onnx`, `hyperswap_1c_256.onnx`, **403 MB each**, in `facefusion/models-3.3.0`. — [facefusion/models-3.3.0](https://huggingface.co/facefusion/models-3.3.0/tree/main)
- Community guidance on the variants conflicts: one ComfyUI wrapper calls **1c** *"Recommended - best quality/speed"*; a separate CPU-oriented project calls **1b** *"Best quality in most cases (recommended)"* and **1a** *"Most stable, fewer artifacts"*, adding that 1b *"occasionally fails on specific faces (try 1a if this happens)"*. Both are user projects, not FaceFusion. — [Facefusion_comfyui](https://github.com/huygiatrng/Facefusion_comfyui); [FaceFusion Face Swap HYPERSWAP (CPU)](https://huggingface.co/prstyaDev/FaceFusion-Face-Swap-Hyperswap)
- Model sizes in the same ecosystem: `ghost_1_256` 515 MB, `ghost_2_256` 739 MB, `ghost_3_256` 856 MB, `blendswap_256` **1.66 GB**. GHOST models are listed as **Apache-2.0 (commercial OK)**, while `inswapper_128`/`inswapper_128_fp16`, `simswap_256` and the HyperSwap series are grouped as **non-commercial** because they rely on InsightFace components; a mobile port lists `hyperswap_1a_256` as **ResearchRAIL**. — [facefusion/models-3.0.0](https://huggingface.co/facefusion/models-3.0.0/tree/main); [Facefusion_comfyui](https://github.com/huygiatrng/Facefusion_comfyui); [facefusion-mobile-models](https://huggingface.co/AbrahamPJ/facefusion-mobile-models)
- Other 256px options present in the ecosystem: `simswap_256`, `simswap_unofficial_512`, `uniface_256`, `hififace_unofficial_256`, `inswapper_128_fp16`. — [netrunner-exe/Insight-Swap-models-onnx](https://huggingface.co/netrunner-exe/Insight-Swap-models-onnx/tree/main); [Uni-Face models](https://huggingface.co/Pakaho-q1/Uni-Face)
- SimSwap and GHOST need an **embedding converter**: `arcface_converter_simswap.onnx` and `arcface_converter_ghost.onnx`, 21 MB each — i.e. you cannot feed them an inswapper-style ArcFace embedding directly. — [facefusion/models-3.0.0](https://huggingface.co/facefusion/models-3.0.0/tree/main)
- ReSwapper: open training + inference code, AGPL-3.0; checkpoints `reswapper_256-1567500.pth`, `reswapper_256-1399500.pth` (256) and `reswapper-1019500.pth/.onnx`, `reswapper-429500.pth/.onnx` (128) on `somanchiu/reswapper`; **ONNX is available for the 128 models only**, they *"work with the original INSwapper class"*, and `ModelFormat.save_as_onnx_model` can export a trained model (re-download or re-export with `opset_version=11` if obtained before 2024-11-25). A 512 model is listed as to-do. — [ReSwapper](https://github.com/somanchiu/ReSwapper)
- A `reswapper_256.onnx` does exist in the ReActor model set, so a 256 ONNX export is in circulation even though the ReSwapper repo lists only `.pth` at 256. — [Gourieff/ReActor models](https://huggingface.co/datasets/Gourieff/ReActor/blob/main/models/reswapper_256.onnx)
- `edtalk_256.onnx` (271 MB) ships in models-3.3.0, i.e. FaceFusion now carries a dedicated **lip-sync/talking-head** model separate from the swappers. — [facefusion/models-3.3.0](https://huggingface.co/facefusion/models-3.3.0/tree/main)

### Inferences
- **Cost scaling**: inswapper at 128 already costs you 1677 ms/swap on 2 vCPU. A 256px network of similar depth is ~4x the pixels; the FaceFusion 256 models are also *larger* nets (403–856 MB vs 554 MB at a quarter the pixels), so expect **4–8x**, i.e. **7–13 s per face-frame** **[ESTIMATE]**. That is 10–40x your stated 0.1–0.3 s extra budget. Mark every 256px swapper as **heavier than budget**.
- The only within-budget identity-side change is `inswapper_128_fp16` (smaller file, but onnxruntime CPU usually *upcasts* fp16 to fp32 so expect no speedup, possibly a slowdown) — not worth it. Your existing Winograd/`PHOENIX_FAST_SWAP` path is the right lever.
- **Expression fidelity ranking, from architecture rather than benchmarks**: inswapper and SimSwap share an architecture (per ReSwapper), and both are identity-injection models that largely inherit the *target's* expression from the un-reconstructed structure — their weakness is resolution, not expression transfer. So switching swapper will **not** fix teeth flicker; it will only make the hallucinated teeth larger. This is the single most important conclusion for your reader: **the mouth is a masking problem, not a model problem, at your compute budget.**
- If identity around the mouth is being lost because you composite the original mouth back, the fix is to composite **only the interior** (BiSeNet class 11) and keep **lips** (12/13) swapped — not to change swapper.

### Gaps
- **No CPU benchmark** for any of these models was found: no source reports ms/face on 2 vCPU (or any CPU) for hyperswap_256, ghost_*, simswap_256 or reswapper_256. All timing figures above are estimates.
- No quantitative expression-preservation comparison (e.g. expression-AU error or lip-landmark error) between inswapper and SimSwap/GHOST/FaceDancer/HyperSwap was found in these searches; the FaceDancer and GHOST papers themselves were not retrieved.
- HyperSwap has no retrievable paper or model card — its provenance and training data are undocumented in the sources found; the only descriptions are user-project READMEs that disagree with each other.
- Licensing is a genuine blocker, not a footnote: inswapper/simswap/hyperswap are flagged non-commercial, GHOST Apache-2.0, ReSwapper AGPL-3.0.

## Q7 — Does a face restorer help or hurt at the mouth?

### Takeaway
It hurts at the mouth specifically, and the literature names the mechanism: single-image restorers invent detail per frame and that invention is not consistent across frames. Teeth are the worst case because they are small, high-contrast and genuinely ambiguous at low resolution. Your current GPEN strength of 0.23 is already low; the right move is to make it **zero inside the mouth interior**.

### Cited Findings
- CodeFormer is described as a single-image model that *"invents face details that are unnatural and inconsistent across frames"*. — [arXiv 2408.05205](https://arxiv.org/pdf/2408.05205v1)
- The flicker mechanism in codebook restorers is that **latent codes shift between adjacent frames**. — [DicFace, arXiv 2506.13355](https://arxiv.org/html/2506.13355v1)
- In a blind-face-restoration-to-video benchmark, image-based models outperformed video-based methods **on teeth**, yet the authors still report limits applying them to video and built a video network specifically to handle *"the jitter and flicker that frame-by-frame processing creates"*. — [arXiv 2410.11828](https://arxiv.org/html/2410.11828v1); [PDF](https://arxiv.org/pdf/2410.11828)
- Proposed fixes are all temporal: recurrent guidance from previously restored frames; temporal layers in diffusion models; parsing-guided temporal-coherent transformers. — [arXiv 2411.16468](https://arxiv.org/abs/2411.16468); [arXiv 2404.13640](https://arxiv.org/pdf/2404.13640)
- Restorer file sizes if you want to swap one in: `gpen_bfr_256.onnx` 75.8 MB, `gfpgan_1.4.onnx` 340 MB, `codeformer.onnx` 377 MB. — [facefusion/models-3.0.0](https://huggingface.co/facefusion/models-3.0.0/tree/main)

### Inferences
- The contradiction in the benchmark result is worth stating plainly to the reader: image restorers *score better on teeth per frame* yet *flicker across frames*. That is exactly the trade you are making. The resolution is spatial, not temporal: **restore the skin, not the mouth interior.**
- Concrete recipe: build the interior mask from Q3/Q5 and set restorer strength to `0` inside it, ramping to full over a 3–5 px band at the lip boundary **[ESTIMATE]**. Equivalently, blend `out = restored*(1-M_interior) + swapped*M_interior` before the paste-back. This costs nothing — you already compute the mask.
- GPEN at 256 on a 128 crop is upsampling by 2x; the teeth it draws are entirely invented. Of the three, GPEN-256 is the cheapest (75.8 MB) and the least aggressive; CodeFormer with a low fidelity weight is the worst offender for per-frame invention because the codebook lookup is discrete — a one-step change in the chosen code is a visible jump.
- Your log's `61 crops skipped (footage no sharper than the swap)` shows you already have a skip rule. Extend the same idea temporally: if the restorer's output inside the mouth differs from the previous frame's by more than a threshold while MOR barely changed, that difference is invention, not signal — reuse the previous frame's interior.

### Gaps
- No source quantifies restorer-induced teeth flicker (e.g. a per-frame teeth-region variance metric), so "how much worse" is unmeasured.
- No source tests GPEN specifically for teeth consistency; the cited evidence names CodeFormer and image restorers generically.
- No CPU-feasible *video* face restorer was identified — every temporally-coherent method found (DicFace, the parsing-guided transformer, diffusion-based ones) is GPU research code.
