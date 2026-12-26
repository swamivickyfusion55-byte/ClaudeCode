# Blending and paste-back for video face swapping: order of operations, masks, seams, colour match, resolution, grain, metrics

Scope note: all FaceFusion and DeepFaceLab claims below are read from the current `master` source on raw.githubusercontent.com (fetched 2026-12-26), not from blog posts. Two source classes I could **not** reach from this session's network: `deepwiki.com`, `arxiv.org` and `openaccess.thecvf.com` all failed DNS resolution (outside the session's allowed domains), so the temporal-metric equations are reported from search-result summaries of those papers rather than from the PDFs, and are flagged as such.

Timings labelled **[measured here]** are my own benchmarks run in this session: OpenCV 5.1.0 (`opencv-python-headless`), `cv2.setNumThreads(2)` on a 4-vCPU x86-64 container, float32 arrays, warm cache, 3–20 repeats. Script kept at `/tmp/claude-0/s/646435861116/scratchpad/bench3.py` and `/tmp/claude-0/s/646435861116/scratchpad/ct.py`. They should be read as *relative* costs; absolute numbers on a 2-vCPU box will be somewhat worse (less thread headroom, likely slower clock).

---

## Q1. The canonical ORDER of operations (swap → restore → colour-match → mask → paste): what FaceFusion and DeepFaceLab actually do

### Takeaway
There are two genuinely different canonical orders. **FaceFusion** does *no* colour transfer at all and runs the restorer as a **separate pass over the already-pasted frame** (re-crop at 512 → enhance → own box+occlusion mask → paste → global blend at 80 %). **DeepFaceLab** does everything **inside the aligned crop before paste-back**: predict → super-resolution/enhancer on the predicted face → mask build/erode/blur → colour transfer (aligned space) → warp to frame → composite; and for its `seamless` modes it re-warps the *composited frame* back into aligned space to run colour transfer a second time. For an inswapper pipeline the defensible order is: **align → swap → (upscale/restore in aligned space) → colour-match in aligned space using mask-weighted statistics → build+combine masks in aligned space → inverse-warp crop and mask → alpha composite → grain match in frame space**.

### Cited Findings

**FaceFusion `face_swapper` (`facefusion/processors/modules/face_swapper/core.py`, `swap_face`)** — exact statement order:
1. read model template/size; `pixel_boost_total = pixel_boost_size[0] // model_size[0]`
2. `crop_vision_frame, affine_matrix = warp_face_by_face_landmark_5(temp_vision_frame, target_face.landmark_set['5/68'], model_template, pixel_boost_size)`
3. **pre-swap masks on the UNSWAPPED crop**: `box` → `create_box_mask(crop_vision_frame, face_mask_blur, face_mask_padding)`; `occlusion` → `create_occlusion_mask(crop_vision_frame)`
4. pixel-boost tiling: `implode_pixel_boost` → per-tile `prepare_crop_frame`/`forward_swap_face`/`normalize_crop_frame` → `explode_pixel_boost`
5. **post-swap masks on the SWAPPED crop**: `area` (68 landmarks transformed into crop space with `cv2.transform(..., affine_matrix)`) and `region` (BiSeNet parser)
6. `crop_mask = numpy.minimum.reduce(crop_masks).clip(0, 1)`
7. `paste_vision_frame = paste_back(temp_vision_frame, crop_vision_frame, crop_mask, affine_matrix)`
— [facefusion/processors/modules/face_swapper/core.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/processors/modules/face_swapper/core.py)
- **FaceFusion's swapper contains no colour transfer and no histogram matching at all.** `prepare_crop_frame`/`normalize_crop_frame` only do BGR↔RGB, [0,1] scaling and the model's mean/std normalisation; `normalize_crop_frame` de-normalises only for `ghost`, `hififace`, `hyperswap`, `uniface`. — [same file](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/processors/modules/face_swapper/core.py)
- **FaceFusion's "pixel boost" is not super-resolution**: the crop is taken at the boosted size, split into `model_size` tiles, each tile swapped, and the tiles reassembled. No upscaler model is involved. — [same file](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/processors/modules/face_swapper/core.py)
- **The restorer is a separate frame-level processor, not a step inside the swap.** `face_enhancer/core.py::enhance_face` does: read `model_size` (`(512,512)` for the default `gfpgan_1.4`) → `warp_face_by_face_landmark_5` (its own fresh crop from the frame the swapper already wrote) → `box_mask = create_box_mask(crop_vision_frame, face_mask_blur, (0,0,0,0))` (note: **padding forced to zero**, blur taken from the global setting) → optional `create_occlusion_mask` → `prepare/forward/normalize` → `numpy.minimum.reduce(crop_masks).clip(0,1)` → `paste_back` → `blend_paste_frame`, where `face_enhancer_blend = 1 - (blend/100)` then `blend_frame(temp_vision_frame, paste_vision_frame, 1 - face_enhancer_blend)`, i.e. the enhanced frame gets weight `blend/100`. Default `face_enhancer_blend = 80`. — [facefusion/processors/modules/face_enhancer/core.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/processors/modules/face_enhancer/core.py)
- Consequence of that design: the restorer sees the *pasted, already-blended* face, re-aligns it at 512, and composites with a second, independent soft mask. So in FaceFusion the restoration happens **after** the paste, not before it.

**DeepFaceLab `merger/MergeMasked.py::MergeMaskedFace`** — exact order:
1. frame → float [0,1] `img_bgr`; hull mask from landmarks (`img_face_mask_a`) in frame space; three matrices built: `face_mat` (aligned crop), `face_output_mat` (crop scaled by `output_face_scale`), `face_mask_output_mat`; `dst_face_bgr` = frame warped into aligned space at `predictor_input_shape`
2. `predictor_func` → `prd_face_bgr`, `prd_face_mask_a_0`, `prd_face_dst_mask_a_0`
3. **super-resolution / face enhancer runs on the predicted face only, before masking and before colour work**: `face_enhancer_func(prd_face_bgr, is_tanh=True, preserve_size=False)`, blended as `prd_face_bgr = resize(prd)*(1-mod) + enhanced*mod` with `mod = super_resolution_power/100`; when enabled `output_size = input_size*4`
4. mask selection (`mask_mode` 0 full, 1 dst, 2 learned-prd, 3 learned-dst, 4 prd\*dst, 5 prd+dst, 6–9 XSeg variants), values `< 1/255` zeroed, resized to `mask_subres_size`
5. mask erode/blur (skipped if the mode name contains `raw`): zero-pad by `input_size` → `cv2.erode` elliptical kernel if `erode_mask_modifier > 0` / dilate if `< 0` → zero the border up to `input_size + blur//2` → `cv2.GaussianBlur(blur_mask_modifier)` → crop padding, clip [0,1]
6. mask back to frame: `cv2.warpAffine(..., face_mask_output_mat, ..., WARP_INVERSE_MAP)`
7. **colour transfer, pass 1, in ALIGNED space**, only when `'seamless' not in mode and color_transfer_mode != 0`: transforms `prd_face_bgr` toward `dst_face_bgr`
8. `hist-match` mode: `imagelib.color_hist_match(prd, dst, hist_match_threshold)`, optionally masked
9. warp predicted face to frame with `face_output_mat`+`WARP_INVERSE_MAP`, clip; for seamless modes `cv2.seamlessClone(..., cv2.NORMAL_CLONE)` with centre = bounding-rect centre of a **binarised** seamless mask (thresholded in steps of 0.1); exceptions caught and printed, `MemoryError` re-raised
10. alpha composite regardless: `out_img = img_bgr*(1-img_face_mask_a) + out_img*img_face_mask_a`
11. conditional post block (seamless+ct, `seamless-hist-match`, motion blur, blur/sharpen, denoise, bicubic degrade): the **composite is warped back into aligned space** with `face_mat`, **colour transfer runs a second time there for seamless modes**, then `LinearMotionBlur` / `blursharpen` / `cv2.medianBlur(img_bgr,5)` per `image_denoise_power` / bicubic degrade `p = 1 - bicubic_degrade_power/101`, then warped out and recomposited
12. `color_degrade_power` → `imagelib.reduce_colors(out_img,256)` blended at `alpha = color_degrade_power/100`
— [merger/MergeMasked.py](https://raw.githubusercontent.com/iperov/DeepFaceLab/master/merger/MergeMasked.py)
- The DeepFaceLab paper states the toolkit supplies several colour-transfer algorithms (Reinhard, iterative distribution transfer among them) specifically to keep the swapped face's complexion consistent with the target. — [DeepFaceLab paper, arXiv 2005.05535](https://ar5iv.arxiv.org/html/2005.05535)

**insightface's own inswapper paste-back** (the reference implementation the pipeline in question is derived from), `INSwapper.get()`:
- `img_white = np.full((aimg.shape[0], aimg.shape[1]), 255, dtype=np.float32)`; `IM = cv2.invertAffineTransform(M)`; the fake face, the white mask and a `fake_diff` map are all warped with `IM` and `borderValue=0.0`
- `img_white[img_white > 20] = 255` (binarise); `fake_diff` thresholded at 10
- mask bounding box → `mask_size = int(sqrt(h*w))`; erosion kernel `k = max(mask_size // 10, 10)`, `cv2.erode(..., np.ones((k,k)), iterations=1)`; blur `k = max(mask_size // 20, 5)`, window `(2k+1, 2k+1)`
- `img_mask /= 255`, reshape to H×W×1, and `fake_merged = img_mask*bgr_fake + (1-img_mask)*target_img`
- the `fake_diff` map is computed but **never used** (`#img_mask = fake_diff` is commented out)
— [insightface/model_zoo/inswapper.py](https://raw.githubusercontent.com/deepinsight/insightface/master/python-package/insightface/model_zoo/inswapper.py)

### Inferences
- The two mature tools disagree on restorer placement, and the disagreement is explainable: DFL restores *before* paste because its predicted face is small (64–448 px) and the restorer must work in the aligned frame where the landmarks are; FaceFusion restores *after* paste because its restorer is an independent processor stage that re-detects and re-aligns, which also lets it run with or without a swapper. For a 128-px inswapper the DFL placement is the one that matters: **restore the 128 crop (upscaled) before you inverse-warp it**, because the restorer is what supplies the missing high-frequency detail that the inverse warp will then resample.
- Colour transfer should sit **after** restoration and **before** masking/paste. Rationale visible in both codebases: DFL runs CT on `prd_face_bgr` *after* `face_enhancer_func` has already replaced the pixels (step 3 → step 7), so the statistics being matched are the statistics of the pixels that will actually be pasted. Running CT before a GAN restorer is wasted work — GFPGAN/GPEN re-synthesise skin tone and will partly undo the match.
- FaceFusion's masks being built on the **unswapped** crop for box/occlusion and on the **swapped** crop for area/region is deliberate and worth copying: the occluder (hand, hair) is a property of the *target* frame, so detecting it on the pre-swap crop keeps the occlusion mask independent of swap-output jitter — one less feedback loop into the temporal signal. Parsing/region masks, by contrast, must run on the swapped pixels because the swapped face is what is being segmented.
- DFL's double colour transfer for seamless modes is a workaround for the fact that `seamlessClone` destroys the absolute colour the first CT pass established (Poisson blending only preserves gradients), so the match has to be redone on the composited result. That is direct code-level evidence that **Poisson blending and colour matching fight each other**.

### Gaps
- FaceFusion has no documented rationale text for processor ordering that I could retrieve; the ordering is inferred from code. Its docs site was not reachable in this session.
- I could not confirm whether FaceFusion's recommended processor sequence is enforced or purely user-specified (`--processors face_swapper face_enhancer`); `program.py` only shows that processor args are registered per module.

---

## Q2. Mask construction: which masks, with what defaults, and how they combine

### Takeaway
FaceFusion builds four mask types — `box` (per-edge padding + blur), `occlusion` (XSeg-family ONNX at 256²), `area` (convex hull of chosen 68-landmark subsets) and `region` (BiSeNet parser at 512²) — all in aligned-crop space, all post-processed identically, and **combines them with `numpy.minimum.reduce(...).clip(0,1)`, i.e. a per-pixel minimum (intersection), not a product**. Defaults: `face_mask_types = ['box']`, `face_mask_blur = 0.3`, `face_mask_padding = (0,0,0,0)`.

### Cited Findings
- Defaults from `create_face_masker_program()`: `--face-mask-types` default `box`; `--face-mask-blur` default **0.3** (`float`, range `face_mask_blur_range`); `--face-mask-padding` default **`0 0 0 0`** (ints, sanitised by `sanitize_int_range` against `face_mask_padding_range`); `--face-mask-areas` and `--face-mask-regions` default to *all* values of their choice lists. — [facefusion/program.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/program.py)
- Ranges from `facefusion/choices.py`: `face_mask_blur_range = create_float_range(0.0, 1.0, 0.05)` (0.0–1.0 in 0.05 steps); `face_mask_padding_range = create_int_range(0, 100, 1)` (**0–100 integer, interpreted as a percentage of crop width/height per edge**). — [facefusion/choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py)
- `face_mask_area_set` landmark indices (68-point): `upper-face` = 0,1,2,31,32,33,34,35,14,15,16,26,25,24,23,22,21,20,19,18,17; `lower-face` = 3,4,5,6,7,8,9,10,11,12,13,35,34,33,32,31; `mouth` = 48–67. `face_mask_region_set` BiSeNet class ids: skin 1, left-eyebrow 2, right-eyebrow 3, left-eye 4, right-eye 5, glasses 6, nose 10, mouth 11, upper-lip 12, lower-lip 13. — [facefusion/choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py)
- `create_box_mask(crop, face_mask_blur, face_mask_padding)`: `blur_amount = int(width * 0.5 * face_mask_blur)`; `blur_area = max(blur_amount // 2, 1)`; the mask is float32 ones with the four padded edges set to 0, each edge padded by its percentage of width (left/right) or height (top/bottom) **with `blur_area` as a floor**; if `blur_amount > 0`, `cv2.GaussianBlur` with **sigma = `blur_amount * 0.25`**. Padding indices 0–3 are top, right, bottom, left. — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- `create_occlusion_mask`: model `'many'` runs `xseg_1`, `xseg_2`, `xseg_3`; each runs at **256×256**, input scaled to [0,1], output clipped to [0,1] and resized to crop size; the per-model masks are combined with **`numpy.minimum.reduce`**; then post-processed with **Gaussian blur sigma 5, clip to [0.5, 1], rescale `(x - 0.5) * 2`**. — [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- `create_area_mask`: convex hull of the selected 68-landmark subsets, filled, then **the same blur-5 / clip-[0.5,1] / rescale** post-processing as the occlusion mask. — [same](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- `create_region_mask`: BiSeNet (`bisenet_resnet_18` or `bisenet_resnet_34`) at **512×512**, BGR→RGB, [0,1], ImageNet mean/std, NCHW; per-pixel `argmax`, `numpy.isin` against the selected class ids, resize, then the same blur/clip/rescale. — [same](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- Final combination in the swapper: `crop_mask = numpy.minimum.reduce(crop_masks).clip(0, 1)`. There is **no product**. If `face_mask_types` is empty, `numpy.minimum.reduce([])` raises — there is no guard. — [face_swapper/core.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/processors/modules/face_swapper/core.py)
- DeepFaceLab's mask pipeline instead offers combination at the *source* level (`mask_mode` 4 = `prd × dst`, 5 = `prd + dst`) and then a single erode→border-zero→blur chain with `erode_mask_modifier` (negative = dilate) and `blur_mask_modifier`, with zero-padding by `input_size` before erosion so the kernel never wraps the crop edge. — [merger/MergeMasked.py](https://raw.githubusercontent.com/iperov/DeepFaceLab/master/merger/MergeMasked.py)

### Inferences
- Concrete numbers you can implement directly, from the FaceFusion box-mask formula at `face_mask_blur = 0.3`: at a **128** px crop, `blur_amount = int(128*0.5*0.3) = 19`, `blur_area = 9`, Gaussian **sigma = 4.75**; at **256** px, `blur_amount = 38`, sigma **9.5**; at **512** px, `blur_amount = 76`, sigma **19**. In other words FaceFusion's default feather is **~15 % of the crop width in sigma terms (0.125 × width × blur)**, which is a much softer edge than the insightface default (`mask_size/20` blur ≈ 5 % of width). The feather scales with crop size, which is what keeps the seam looking identical across resolutions.
- The `clip(0.5, 1)` + `(x-0.5)*2` post-processing on occlusion/area/region masks is a **soft-threshold with hysteresis-like effect**: everything the net scores below 0.5 is hard zero, 0.5→1.0 is stretched back to 0→1. This both removes low-confidence speckle (a big flicker source) and keeps a soft ramp. It is a one-line change and is probably the single cheapest stability win available from FaceFusion's code.
- `minimum` vs `product`: minimum is the right choice for *independent* masks because it is idempotent and does not compound feathers. A product of three masks each feathered over 19 px narrows the effective support and, worse, makes the alpha ramp depend multiplicatively on three independently jittering signals — three times the temporal variance in the ramp. Minimum lets whichever mask is locally tightest govern, and the other two contribute no variance there. For an implementer with box ∧ hull ∧ occluder, use `np.minimum.reduce`.
- The existing pipeline's "landmark convex hull + occluder cut" is FaceFusion's `area ∧ occlusion` without the `box`. Adding the box mask is worthwhile: it guarantees the alpha goes to zero *before* the crop boundary, which removes the `BORDER_REPLICATE` streaks that otherwise appear when the hull touches the crop edge (a known cause of the "smeared strip" artefact described in the log).

### Gaps
- `facefusion/choices.py` does not define `face_swapper_pixel_boost` options or `face_enhancer_blend_range`; those live in per-module `*_choices` files I did not fetch, so the exact pixel-boost option list (commonly 128/256/384/512/1024 in the UI) is unverified here.
- The XSeg ONNX models' training data/licences and their behaviour on partial occlusion were not investigated.

---

## Q3. Seam quality: alpha vs Laplacian vs Poisson/seamlessClone in video

### Takeaway
For video, **feathered alpha compositing is the correct default and the other methods are measurably worse temporally**, not just more expensive. I measured it: alpha compositing is *exactly* invariant to changes outside the blend interior, while `cv2.seamlessClone` propagates any boundary-region change into the whole interior — a 10-level change in a ring of swapped pixels near the seam shifts the untouched face interior by **mean 2.87 / max 5 levels**, a 30-level change by **mean 8.5 / max 17 levels**, and a 1-px mask-radius jitter shifts it by **mean 0.20 / max 1 level** (alpha: exactly 0.000 in all three). Poisson is also 20–50× slower than alpha. Laplacian pyramid blending sits in between on both axes and is cheap enough to be worth having for *stills*.

### Cited Findings (all **[measured here]** unless noted)
- **Cost, 2 threads, ms per call, square patch:**

| size | `cv2.seamlessClone` | alpha composite (float32) | Laplacian 5-level | `cvtColor BGR2LAB` | `GaussianBlur` σ=0.03·S | `warpAffine`→3× (LINEAR) | →3× (CUBIC) | `resize`→3× LANCZOS4 |
|---|---|---|---|---|---|---|---|---|
| 128 | **4.73** | 0.092 | 0.44 | 0.063 | 0.073 | 0.64 | 1.65 | 1.02 |
| 256 | **18.46** | 0.209 | 1.30 | 0.237 | 0.464 | 2.45 | 6.21 | 3.84 |
| 384 | **34.05** | 0.670 | 2.98 | 0.367 | 1.983 | 5.01 | 13.45 | 8.46 |
| 512 | **56.01** | 1.215 | 5.38 | 0.578 | 4.507 | 9.83 | 23.21 | 12.79 |

- **Temporal response to perturbations** (256 px crop, mask radius 80 px, feather σ=8 px, measurement region = fixed central disc r<55 px, i.e. strictly *inside* and untouched by the perturbation):

| perturbation | alpha | Poisson (`seamlessClone`) | Laplacian 5-level |
|---|---|---|---|
| swapped pixels in a ring near the seam +10 levels | **0.000 / max 0.00** | 2.873 / max 5.00 | 0.181 / max 0.50 |
| same ring +30 levels | **0.000 / max 0.00** | 8.547 / max 17.00 | 0.542 / max 1.50 |
| mask radius 80→81 px | **0.000 / max 0.000** | 0.199 / max 1.00 | — |
| mask radius 80→84 px | **0.000 / max 0.000** | 0.634 / max 2.00 | — |
| target background under the seam −10 levels | 9.998 / max 10 | 10.000 / max 10 | 9.241 / max 9.85 |

(values are mean |Δ| in 8-bit levels inside the measurement region; the last row is the *correct* response — all three track a genuine lighting change equally, so the first three rows isolate spurious interior motion.)
- **`cv2.seamlessClone` mutates its `mask` argument in place** (OpenCV 5.1.0): a radius-80 filled circle had 20 081 non-zero pixels before the call and 7 716 after. **[measured here]** — this silently corrupts any downstream use of the same mask array, and it bit my own first benchmark run. Pass `mask.copy()`.
- DeepFaceLab's merger wraps `cv2.seamlessClone` in a `try/except`, re-raising only `MemoryError` and printing other exceptions, i.e. the call is treated as failure-prone in production. — [merger/MergeMasked.py](https://raw.githubusercontent.com/iperov/DeepFaceLab/master/merger/MergeMasked.py)
- DeepFaceLab must run colour transfer a **second** time, on the composited frame warped back to aligned space, specifically for the seamless modes — in the code's own structure, `'seamless' not in mode` guards the first CT pass. — [same](https://raw.githubusercontent.com/iperov/DeepFaceLab/master/merger/MergeMasked.py)
- On flicker causes in the literature generally: frame-wise application of image face-swap methods "introduces severe flickering and loss of temporal coherence due to the lack of temporal modeling"; mitigations in recent work are optical-flow warping at the attention level (VFace), hybrid image-video training (VividFace), and position-weighted latent fusion plus temporal TV regularisation at inference (DynamicFace). — [VividFace, arXiv 2412.11279](https://arxiv.org/html/2412.11279v1); [DynamicFace, arXiv 2501.08553](https://arxiv.org/html/2501.08553v2)
- I found **no** published benchmark that measures `cv2.seamlessClone` flicker in a face-swap video pipeline; the search returned only diffusion-era papers. The quantitative table above is my own measurement, not a citation.

### Inferences
- The mechanism behind the numbers is structural, not incidental: Poisson blending solves ∇²f = ∇²g with Dirichlet boundary conditions taken from the destination. The solution's **DC level is determined entirely by the boundary**, so every frame's interior brightness is a function of the boundary ring — which in a face swap is exactly where hair, hands and the mask edge move. That is the definition of pumping. Laplacian pyramid blending leaks less because its coarsest level still carries the *source* DC inside the mask, but it still mixes a heavily-downsampled target DC into the interior (hence 0.18–0.54 levels, not 0).
- Practical rule: **never use `seamlessClone` per-frame in video.** If a residual seam is visible with alpha, the fix is a wider/softer feather plus a better colour match, not a gradient-domain solver. A seam that alpha cannot hide is a colour-match failure, and colour match is the cheap, temporally-stable lever (1.75 ms at 256 px, below).
- Budget check against the stated 0.1–0.3 s/face budget: `seamlessClone` at 384–512 px (34–56 ms) would fit the budget numerically, so cost is *not* the reason to reject it — temporal instability is. Laplacian blending at 5 levels costs 0.44–5.4 ms and is essentially free; it is a reasonable option for *single-image* output or for a final poster frame, but on a 2-vCPU box the 5.4 ms at 512 px is better spent on the restorer.
- A cheap middle ground that keeps alpha's locality: do the alpha composite **per-band** only on the two coarsest pyramid levels while keeping fine levels pure-alpha, or equivalently high-pass the swapped crop and low-pass-match it to the target (that is what a per-channel linear fit on the mask interior achieves, Q4). This gets most of the "seam disappears" benefit with zero boundary-driven DC coupling.

### Gaps
- No source measures the *perceived* seam quality difference between alpha-with-good-colour-match and Poisson on real faces; my measurements cover temporal stability and cost, not perceptual seam quality.
- OpenCV has no published benchmark page for `seamlessClone`; the complexity is not documented (the implementation uses a DCT/FFT Poisson solver, so the scaling I measured — roughly linear in pixel count, 4.7 → 56 ms for 16× the pixels — is consistent with O(N log N) but I did not verify the algorithm in the OpenCV source).

---

## Q4. Colour and lighting match: which method, in which space, and what pumps

### Takeaway
DeepFaceLab offers 8 colour-transfer modes with `rct` (Reinhard LAB mean/std) as the **default**; FaceFusion offers none. In video the failure mode is not the choice of algorithm but **what support region the statistics are computed over**: in my measurement, computing LAB mean/std over the *whole aligned crop* injected ~0.79 levels of spurious frame-to-frame jump versus the ground-truth signal, while computing them over the **soft mask weights** injected only ~0.14, and a hard-eroded binary mask was as bad as the full crop (1.30) because the erosion flips as the occluder moves. Colour transfer belongs **in the aligned crop**, with **mask-weighted statistics**, optionally with an EMA on the statistics themselves.

### Cited Findings
- DeepFaceLab merger modes: `0:"None", 1:"rct", 2:"lct", 3:"mkl", 4:"mkl-m", 5:"idt", 6:"idt-m", 7:"sot-m", 8:"mix-m"`, **default `rct`**; `-m` suffix = masked variant; `sot-m` = sliced optimal transport, masked. — [MergerConfig.py as indexed](https://dagshub.com/rfm.lnx1/DeepFaceLab/src/master/merger/MergerConfig.py) (reported via search result summary of that file; I could not fetch dagshub directly)
- Implementations, from `core/imagelib/color_transfer.py`:
  - `reinhard_color_transfer` (**rct**): `cv2.cvtColor(..., COLOR_BGR2LAB)`, match per-channel mean and std, clip **L to [0,100], a/b to [-127,127]**; params `target_mask=None, source_mask=None, mask_cutoff=0.5`. **No `preserve_paper` flag** in this code (that flag belongs to the widely-copied pyimagesearch implementation, not DFL).
  - `linear_color_transfer` (**lct**): centre on the mean and match **covariance** with a linear transform; `mode='pca'` default (also `'chol'`, `'sym'`), `eps=1e-5` on the covariance diagonal; output clipped to [0,1].
  - `color_transfer_mkl`: no tunables, `eps = np.finfo(float).eps` to clamp eigenvalues, transform built from both covariance matrices by eigendecomposition, clipped [0,1].
  - `color_transfer_idt`: `bins=256`, **`n_rot=20`** random-rotation rounds, each round per-axis histogram matching with `relaxation = 1/n_rot`; clipped [0,1].
  - `color_transfer_sot`: `steps=10`, `batch_size=5`, `reg_sigmaXY=16.0`, `reg_sigmaV=5.0` (bilateral filter on the difference image; skipped when `reg_sigmaXY == 0.0`); **does not clip** — the caller must.
  - `color_hist_match`: per-channel CDF match on the first three channels via `channel_hist_match`, `hist_match_threshold=255`.
  - **Important caveat found in the code: `channel_hist_match`'s `mask` argument has no effect — `masked_source`/`masked_template` are computed and never used, so the full image is always matched.** And the masked Reinhard variant zeroes sub-cutoff pixels *in the statistics copy*, so those zeros still enter the mean/std and bias them.
  - `color_transfer_mix`: LAB, `linear_color_transfer` on L, L forced to 100 on both, `color_transfer_sot` on the chroma-only BGR, then L restored.
  - Dispatcher `color_transfer(ct_mode, src, trg)` accepts only `lct, rct, mkl, idt, sot` and clips only `sot`; `mix` is not exposed there.
  — [core/imagelib/color_transfer.py](https://raw.githubusercontent.com/iperov/DeepFaceLab/master/core/imagelib/color_transfer.py)
- DFL community guidance from the auto-generated code wiki: try a different colour-transfer mode when colours do not match, with `idt-m` listed as a choice for a "natural look" preset. — [DeepWiki DFL merging guide](https://deepwiki.com/iperov/DeepFaceLab/3.4-merging-guide) (reported via search summary; deepwiki.com was unreachable from this session, and it is an auto-generated summary, so treat as weak evidence of community practice)
- **Measured pumping [measured here]** — 40 synthetic frames, 256 px crop, ±2 px support jitter, slow 3-level sinusoidal lighting drift, and an occluder covering the lower-left of the face for frames 10–19. Metric = mean grey level inside a *fixed* central disc (r<40), so any variation beyond the baseline is spurious:

| method | std over 40 frames | max frame-to-frame jump | jump when occluder enters / leaves |
|---|---|---|---|
| no colour transfer (baseline signal) | 2.062 | 0.499 | 0.007 / 0.498 |
| rct, statistics over **full crop** | 2.029 | **1.289** | 0.115 / 0.232 |
| rct, statistics **mask-weighted** | 2.048 | **0.641** | 0.022 / 0.543 |
| rct, statistics over **hard-eroded binary mask** | 2.040 | **1.300** | 0.063 / 0.128 |
| rct mask-weighted at **strength 0.5** | 2.090 | 0.627 | 0.044 / 0.570 |
| histogram match over mask>0.5 | 2.061 | 0.552 | 0.019 / 0.552 |
| per-channel weighted linear fit | 2.047 | 0.597 | 0.005 / 0.475 |
| rct mask-weighted + **EMA(0.25) on the statistics** | 2.007 | 0.542 | 0.015 / 0.443 |

- Cost **[measured here]**, 256 px crop: Reinhard LAB mean/std **1.75 ms**; 3-channel CDF histogram match **0.81 ms**; `cvtColor BGR2LAB` alone 0.237 ms.

### Inferences
- Ranking for video, from the measurement: **mask-weighted Reinhard LAB (or a per-channel weighted linear fit) ≥ histogram match ≫ full-crop statistics ≈ hard-eroded-mask statistics**. The two extremes that pump are both support-region problems: the full crop lets background and hair into the statistics (so when a hand enters frame, the face recolours), and a hard-thresholded eroded mask changes its pixel *count* discontinuously.
- Use **soft weights**, i.e. compute `mu = Σ w·x / Σ w` and `sigma = sqrt(Σ w·(x-mu)² / Σ w)` with `w` = the same combined soft mask you are about to composite with. This costs nothing extra and removes the discontinuity. (This is the fix for DFL's own bug where masked hist-match silently ignores the mask.)
- **EMA the statistics, not the output.** Smoothing `(mu_src, sigma_src, mu_tgt, sigma_tgt)` with α≈0.25 gave the lowest spurious jump in my test *and* costs 12 floats per face. Critically it does not introduce ghosting, which EMA on the pasted pixels does. Pair it with a reset on shot cut and a faster α (≈0.6) when the face box moves more than ~15 % of its width in one frame, otherwise genuine lighting changes lag.
- `idt` (20 rotations × 256-bin matching) and `sot` (10 steps × 5 projections + a bilateral filter) are **stochastic-direction** algorithms: unless the random projections are seeded identically per frame, consecutive frames get different transforms even on identical input. For video, prefer the closed-form family (`rct`, `lct`, `mkl`) — they are deterministic functions of the statistics, so temporal stability reduces to statistics stability, which you can then control with the EMA. I could not find a source stating this explicitly; it follows from the implementations cited above.
- **Aligned crop vs frame**: do it in the aligned crop. Three reasons visible in the sources: DFL does it there (step 7); the crop is the only place where "the face" is a well-defined support region without a second mask warp; and doing it in frame space means re-running `cvtColor` on a region whose size varies with the face, so the cost varies per frame. The one exception is DFL's seamless path, which is forced to re-do CT in aligned space *after* compositing — an argument against the seamless path, not for frame-space CT.
- `lct`/`mkl` (full 3×3 covariance match) are stronger than `rct` (diagonal only) and will correct colour *casts* that mean/std cannot; they are also more aggressive and more prone to visible over-correction on small supports. A reasonable tiering: `rct` at low strength (0.2–0.4) as the default, `lct` only when the mean |ΔLAB| between swapped and target interiors exceeds a threshold (e.g. ΔL > 8 or Δ(a,b) > 5), and never above strength 0.7.

### Gaps
- No controlled study comparing these modes on real face-swap video was found; the DFL mode recommendations in circulation are community preference, and the only wiki source for them was unreachable.
- My pumping measurement uses synthetic gradients and Gaussian noise, not real skin; it isolates the support-region effect correctly but understates histogram matching's weakness (256-bin CDFs on a few thousand real skin pixels are noisier than on my smooth synthetic image). Treat the hist-match row as optimistic.

---

## Q5. Resolution: pasting a 128 px crop onto a 300–600 px face

### Takeaway
No mature tool simply upsamples a 128 px crop with the inverse warp and calls it done. DeepFaceLab quadruples the output size when its enhancer is on (`output_size = input_size*4`) and runs the enhancer **on the predicted face before paste**; FaceFusion takes a *larger aligned crop* and tiles it through the 128-px model ("pixel boost") rather than upscaling, and separately runs a 512-px restorer. The implementable recipe for inswapper is: restore the aligned crop at **512** (GPEN/GFPGAN's native size) before the inverse warp, and use `INTER_LINEAR`/`INTER_CUBIC` for the inverse warp — **never `INTER_AREA`**, which is for downscaling only.

### Cited Findings
- `warp_face_by_face_landmark_5` uses `cv2.estimateAffinePartial2D` with `method=cv2.RANSAC, ransacReprojThreshold=100` (a **similarity** transform — rotation, uniform scale, translation — not a full affine) and warps **in** with `cv2.warpAffine(..., borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)`. `cv2.INTER_AREA` is hardcoded for the *forward* crop (correct: that direction is usually a downscale). — [facefusion/face_helper.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_helper.py)
- `paste_back` warps **out** with: `inverse_matrix = cv2.invertAffineTransform(affine_matrix)`; a `paste_matrix` whose translation is shifted by `-x1,-y1` so it maps into a local patch computed by `calculate_paste_area` (crop corners transformed, min floored / max ceiled, clipped to frame bounds); then
  - mask: `cv2.warpAffine(crop_vision_mask, paste_matrix, (paste_width, paste_height)).clip(0,1)` — **no `flags`, so default INTER_LINEAR; no `borderMode`, so default BORDER_CONSTANT(0)**
  - frame: `cv2.warpAffine(crop_vision_frame, paste_matrix, (paste_width, paste_height), borderMode=cv2.BORDER_REPLICATE)` — default INTER_LINEAR
  - composite: `paste = bg*(1 - m) + warped*m`, then `temp[y1:y2, x1:x2] = paste.astype(dtype)`
  — [facefusion/face_helper.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_helper.py)
- So **FaceFusion uses exactly the border/interpolation combination the pipeline in question already uses** (REPLICATE for the face, CONSTANT for the mask, linear interpolation both ways, per-patch warp rather than full-frame warp).
- FaceFusion's "pixel boost": `pixel_boost_total = pixel_boost_size[0] // model_size[0]`, crop taken at `pixel_boost_size`, `implode_pixel_boost` → N tiles of `model_size` → per-tile swap → `explode_pixel_boost`. **It is tiling, not super-resolution.** — [face_swapper/core.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/processors/modules/face_swapper/core.py)
- DeepFaceLab: the enhancer runs on `prd_face_bgr` with `preserve_size=False`, blended as `resize(prd)*(1-mod) + enhanced*mod` where `mod = super_resolution_power/100`, and **`output_size` becomes `input_size*4` when the enhancer is enabled** — i.e. the paste happens from a 4× larger aligned image. — [merger/MergeMasked.py](https://raw.githubusercontent.com/iperov/DeepFaceLab/master/merger/MergeMasked.py)
- FaceFusion's default restorer `gfpgan_1.4` works at `(512, 512)` and re-crops from the frame at that size. — [face_enhancer/core.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/processors/modules/face_enhancer/core.py)
- Inverse-warp cost **[measured here]**, warping a crop to 3× its size with `BORDER_REPLICATE`: 128→384 px: LINEAR **0.64 ms**, CUBIC 1.65 ms; 256→768: 2.45 / 6.21 ms; 384→1152: 5.01 / 13.45 ms; 512→1536: 9.83 / 23.21 ms. `cv2.resize` with LANCZOS4 to 3×: 1.02 / 3.84 / 8.46 / 12.79 ms.

### Inferences
- **Do the resolution change once, in aligned space, with a learned model.** The chain `128 swap → 512 restore (GPEN) → inverse warp with INTER_LINEAR to the frame` resamples twice but only one of those resamplings is an upscale of information-free pixels, and the restorer is what fills in the missing octaves. The alternative — `128 → inverse warp to 400 px → restore in frame space` — is what FaceFusion does, and it works, but it forces a second detection/alignment and a second mask, and it lets the restorer "fix" background pixels too.
- Interpolation choice for the inverse warp, given the restorer already supplies detail: `INTER_LINEAR` is adequate and is what both FaceFusion's `paste_back` and the insightface reference use. `INTER_CUBIC` costs 2.4× more (measured) and, on a 512→~400 px *downscale*, cubic's negative lobes produce ringing at high-contrast edges (eyelashes, teeth) that reads as per-frame sparkle. Only move to cubic/Lanczos if the aligned crop is *smaller* than the target face region. If GPEN is restoring at 512 and the face is 300–600 px, you are near 1:1 or downscaling, so **linear is right and `INTER_AREA` would also be defensible for the >512 px case only.** Marked as my inference.
- A **larger aligned crop (`choose_crop_size`) helps for a different reason than sharpness**: it moves the crop boundary away from the face, so `BORDER_REPLICATE` streaks and box-mask padding never land on skin, and it gives the feather room (FaceFusion's default feather at 256 is σ=9.5 px, which needs ≥20 px of non-face margin). It does **not** add detail by itself with a fixed 128-px model — with inswapper you would have to adopt FaceFusion's tiling to exploit it, and tiling multiplies the ONNX cost by `(size/128)²` (4× at 256, 16× at 512), which on 2 vCPU with a measured `swap_avg` of 1677 ms in the user's own log is not affordable.
- **Restoring at 256 vs 512**: GPEN and GFPGAN are trained at 512 and their ONNX graphs are fixed at 512, so "restoring at 256" means feeding an upscaled 256 crop into a 512 graph — same cost, less input information. The only reason to use a 256 variant is if a genuinely 256-input checkpoint exists. Given a measured 256 ms/crop for GPEN in the user's log, the restorer is already ~15 % of the per-face budget; keep it at 512 and control it with a *blend* factor instead (FaceFusion's default `face_enhancer_blend = 80`, i.e. 0.8 of the restored result).
- One temporal caveat for restorers: GAN restorers are not temporally consistent — identical-looking consecutive crops can get different hallucinated detail, which reads as texture crawl. The practical controls are (a) blend < 1.0 (0.5–0.8), (b) restore the *aligned* crop so that at least the geometry fed to the net is stabilised by the same landmark smoothing used everywhere else, and (c) keep the restorer strength low where the source footage is soft (which the user's pipeline already does: "mean strength 0.23, lowered where the footage is soft"). Marked as inference; I found no published measurement of GAN-restorer temporal consistency.

### Gaps
- No source quantifies the quality gain of pixel-boost/tiling vs plain 128 for inswapper; FaceFusion ships it as an option without published metrics.
- I did not find a 256-input GPEN/GFPGAN ONNX to compare against 512.

---

## Q6. Grain / noise matching

### Takeaway
The reason it matters is that a GAN-restored face is **noise-free** while real footage is not, so the swapped region reads as a clean patch floating in grain — and because denoised regions have no temporal noise, the eye locks onto the boundary where grain stops. The mature-tool approach is not "match the grain" but "**degrade the output to match the footage**": DeepFaceLab exposes `image_denoise_power` (repeated `cv2.medianBlur(img, 5)`), `bicubic_degrade_power` (downscale by `p = 1 - power/101` then upscale back), `blursharpen`, `LinearMotionBlur`, and `color_degrade_power` (`reduce_colors(out, 256)` blended at `power/100`). I found **no** published recipe for *additive* grain matching in a face-swap tool; the recipe below is my own construction.

### Cited Findings
- DeepFaceLab's degrade/sharpen block, applied in the conditional post-processing stage after the composite is warped back into aligned space: `imagelib.LinearMotionBlur(out_face_bgr, k_size, motion_deg)` with `k_size` from `motion_power * cfg_mp` and **doubled when super-resolution is on**; `imagelib.blursharpen(out_face_bgr, sharpen_mode, 3, blursharpen_amount)`; `cv2.medianBlur(img_bgr, 5)` repeated `image_denoise_power` times (**on the full frame, not the face crop**); bicubic degrade `p = 1 - bicubic_degrade_power/101` down-then-up (**also full frame**); `color_degrade_power` → `reduce_colors(out_img, 256)` blended at `alpha = power/100` (**full frame**). — [merger/MergeMasked.py](https://raw.githubusercontent.com/iperov/DeepFaceLab/master/merger/MergeMasked.py)
- FaceFusion's only comparable control is the global `face_enhancer_blend` (default **80**), which linearly mixes the restored frame back toward the original and therefore restores part of the original grain. — [face_enhancer/core.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/processors/modules/face_enhancer/core.py)
- Cost of the primitives a grain-matching step needs **[measured here]**, 256 px: `GaussianBlur` σ≈7.7 → 0.464 ms; `cvtColor` 0.237 ms; alpha composite 0.209 ms. At 512 px: blur 4.51 ms, composite 1.22 ms. So a high-pass/transplant recipe costs ~1–6 ms per face — negligible against the stated budget.

### Inferences — concrete recipe (my construction, not from a source)
Measure, then inject, in the **aligned crop, after restoration and colour match, before the inverse warp**:
1. Estimate target noise sigma from an annulus of *target* skin just inside the mask: `hp = tgt_gray.astype(f32) - cv2.GaussianBlur(tgt_gray, (0,0), 1.0)`; `sigma_t = 1.4826 * median(|hp[w>0.8]|)` (MAD estimator, robust to edges). Do the same on the swapped crop → `sigma_s`.
2. If `sigma_t > sigma_s`, synthesise grain: `n = rng.normal(0, 1, crop.shape[:2]).astype(f32)`; low-pass it slightly (`cv2.GaussianBlur(n, (0,0), 0.6)`) and renormalise to unit std — real sensor grain after demosaic is not white, it has a correlation length of ~1 px; then `crop += (sigma_t**2 - sigma_s**2)**0.5 * n[...,None] * luma_weight`, where `luma_weight = (crop_luma/255)**0.5` so grain scales with brightness (shot noise), clipping to [0,255].
3. Apply the grain to **chroma at ~1/3 the luma amplitude**, or generate it in YCrCb and add mostly to Y; coloured grain at full amplitude looks like compression noise.
4. **Re-seed the RNG per frame** (`rng = np.random.default_rng(frame_index)`), not per session: fixed grain across frames is "stuck grain" and is far more visible than no grain. Conversely do *not* let `sigma_t` jump per frame — EMA it with the same α as the colour statistics, otherwise the grain amplitude itself pumps.
5. Cheaper alternative that needs no RNG and is temporally honest by construction: **transplant the target's own high-frequency residual**. `residual = tgt - cv2.GaussianBlur(tgt, (0,0), 1.0)`; `out = swapped + k * residual` with `k ≈ 0.5–0.8`. This is automatically correlated with the real footage frame-to-frame (because it *is* the real footage) and so cannot flicker relative to the surround. Risk: it re-imports the target's facial micro-texture, which at `k > 0.8` starts to re-import target identity cues around the eyes; keep `k ≤ 0.8` and zero the residual inside the mouth/eye regions if identity bleed is visible.
6. Order matters: grain must come **after** any blur/sharpen and after the colour match, otherwise the colour match's std term partly absorbs the grain and the two interact.

### Gaps
- No source gives measured parameter values for grain matching in face swapping; items 1–6 are my construction from standard denoising/film-grain practice, and the constants (σ 0.6–1.0, k 0.5–0.8, chroma 1/3) are my estimates, not measured on real footage.
- DFL's `imagelib.blursharpen` and `reduce_colors` internals were not fetched, so their exact kernels/quantisation are unverified.

---

## Q7. Measurable metrics for temporal stability

### Takeaway
The standard pair in the video-translation literature is **a flow-based temporal warping error `E_warp` reported alongside a perceptual metric (LPIPS-style)** — because warping error alone rewards blur. For a face-swap implementer the cheap, directly actionable additions are a masked per-frame difference inside a *tracked* face region and the per-frame std of the colour-match statistics, both of which isolate the specific failure the pipeline shows.

### Cited Findings
- `E_warp` originates with Lai et al., "Learning Blind Video Temporal Consistency," ECCV 2018, which trains a deep recurrent network taking the original and per-frame-processed videos and evaluates output with temporal warping error plus a learned perceptual metric. — [arXiv 1808.00449](https://arxiv.org/pdf/1808.00449)
- Definition as described by Lei, Xing & Chen: "the warping error `E_warp` is used to measure the temporal inconsistency. For each frame `O_t` they calculate the warping error with frame `O_{t-1}` and the first frame `O_1`, for considering both short-term and long-term consistency. `W` is backward warping with optical flow, and `M` is the occlusion map for a pair of images." — [Blind Video Temporal Consistency via Deep Video Prior, arXiv 2010.11838](https://arxiv.org/pdf/2010.11838)
- The general form reported across video-translation papers: average over the T−1 adjacent frame pairs of the (occlusion-masked) difference between a frame and the next frame warped back by the estimated optical flow, normalised by image size; papers differ on the norm (L1 / L2 / Manhattan), forward vs backward warping, whether the first frame is also used, and occlusion handling. — [Sketch Animation state-of-the-art report, arXiv 2510.10218](https://arxiv.org/pdf/2510.10218); [Learning Temporally and Semantically Consistent Unpaired Video-to-video Translation, arXiv 2201.05723](https://arxiv.org/pdf/2201.05723); [Preserving Semantic and Temporal Consistency for Unpaired Video-to-Video Translation, arXiv 1908.07683](https://arxiv.org/pdf/1908.07683)
- One occlusion-mask convention in that family: the mask is an exponential of the warping error between the source frame and its warped counterpart, with **α = 50**, combined with an L1 loss on the translated frames. — [arXiv 1908.07683](https://arxiv.org/pdf/1908.07683)
- **Important caveat, cited:** a blurry video tends to have a *low* temporal warping error while its perceptual distance is large, so `E_warp` must be reported with a perceptual metric. — [Lai et al. supplementary](https://jbhuang0604.github.io/supp/ECCV_2018_VideoConsistency_Supp.pdf)
- A second caveat, from video restoration: the warping error is non-zero even for ground-truth video, so raw WE "can't reflect temporal consistency accurately"; their fix is a **relational warping error** that subtracts the same warp error computed on adjacent ground-truth frames. — [Toward Accurate and Temporally Consistent Video Restoration from Raw Data, arXiv 2312.16247](https://arxiv.org/pdf/2312.16247)
- Related measures in use: average frame-to-frame PSNR (ITF), and validity masks computed by forward-backward flow consistency. — [arXiv 2603.14023](https://arxiv.org/pdf/2603.14023)
- Flicker-specific prior work exists as a separate problem class (blind video deflickering), e.g. scale-time equalisation. — [BlazeBVD, arXiv 2403.06243](https://arxiv.org/pdf/2403.06243)

### Inferences — what to actually implement (CPU-affordable)
For a face swap you have the enormous advantage that the **input video is the ground truth for motion**: you can compute the flow or the warp from the *target* frames and apply it to the *output*, so the relational form of the metric is free.

1. **Relational masked warping error (the primary metric).** With `F_t` = target frames, `O_t` = output frames, `M_t` = your combined face mask warped to frame space:
   `E_t = Σ_i M_t(i)·||O_t(i) − W(O_{t−1})(i)||₁ / Σ_i M_t(i)`, and the relational version `E_t^rel = E_t − E_t^gt` where `E_t^gt` is the identical quantity computed on `F_t`, `F_{t−1}`. Flow from `cv2.calcOpticalFlowFarneback` on the *target* pair (grayscale, half resolution to keep cost down) and `W` via `cv2.remap`. Report `mean(E^rel)` and `p95(E^rel)`. A change that reduces `mean(E^rel)` without raising a sharpness proxy is a real win. Restrict the sum to the face mask: a whole-frame metric is dominated by background and will not move when the face flickers.
2. **Occlusion/validity mask**: compute forward and backward flow and keep only pixels where `|f_fwd + f_bwd| < 0.5 + 0.01·(|f_fwd|² + |f_bwd|²)` (the standard forward-backward consistency test); multiply into `M_t`. Without this, every disoccluded pixel at a moving hand edge counts as flicker.
3. **Blur guard (mandatory, per the cited caveat).** Report alongside: mean Laplacian variance inside the face mask (`cv2.Laplacian(gray, cv2.CV_32F).var()`), or the mean gradient magnitude. If `E^rel` drops and sharpness drops with it, you bought stability with blur.
4. **Three cheap diagnostics that localise the specific failures in the user's log**, all flow-free and essentially free to compute:
   - *Mask-area and mask-centroid series*: `area_t = Σ M_t`, `c_t = Σ M_t·x / Σ M_t`. Plot `|Δarea|/area` and `|Δc|` per frame. A spike here at the same frame as a visible flicker proves the problem is in mask construction/EMA, not in the swap network. Threshold suggestion (my estimate): flag frames with `|Δarea|/area > 0.08` or `|Δc| > 0.02·√area`.
   - *Colour-statistics series*: log the 12 numbers `(mu, sigma)` for source and target LAB per face per frame and report their frame-to-frame std. In my synthetic test this metric separated the good and bad support regions cleanly (0.64 vs 1.29 levels of max jump) while the final-image metric barely moved — it is the *sensitive* probe for pumping.
   - *Alpha-ramp energy*: `Σ M(1−M)` normalised by area, i.e. how much of the mask is in the feather. If this jumps, your feather width is changing per frame (e.g. because `blur_amount` is derived from a varying crop size).
5. **LPIPS between consecutive output frames** is the usual perceptual companion, but an LPIPS forward pass per frame pair on 2 vCPU is heavy — **mark as over budget** for in-loop use; run it offline on a 200-frame sample only. A cheap stand-in is multi-scale SSIM between `O_t` and `W(O_{t−1})` inside the mask (`cv2`-free implementation in NumPy, ~5 ms at 256 px — my estimate).
6. Cost sanity: Farneback flow at half resolution on a 1080p frame is roughly 30–60 ms on 2 vCPU (**my estimate, not measured**), so compute metrics on a sampled subset of frames (every 3rd) or on a 300-frame validation clip rather than in the production path.

### Gaps
- I could not fetch the Lai et al. PDF or the DVP PDF (arxiv.org and openaccess.thecvf.com were both unreachable from this session), so **the exact normalisation constants and the precise form of the occlusion map in the original `E_warp` equation are not verified here** — the formula in item 1 is the standard form as described by the secondary sources cited, with my own masking adaptation. An implementer should check §3 of arXiv 1808.00449 and §4 of arXiv 2010.11838 before publishing numbers.
- There is **no** face-swap-specific temporal-stability benchmark or standard reporting protocol that I could find; all of the metric literature is video translation / restoration / deflickering. If the user wants comparability with published numbers, there is nothing to compare to.
- I found no reference implementation specifically for a masked, face-local warping error; `E_warp` reference code exists inside the DVP and Lai repositories (not fetched).

---

## Cross-cutting summary of the implementable recipe (synthesised from the above)

Order, per face, per frame:
1. align → `warp_face_by_face_landmark_5`-style similarity transform, `INTER_AREA` in, `BORDER_REPLICATE`, crop larger than the model input so the feather has margin
2. build **box** mask and **occlusion** mask **on the pre-swap crop** (FaceFusion's choice — keeps occlusion independent of swap jitter)
3. swap (inswapper 128)
4. **restore** the crop (GPEN/GFPGAN at 512), blended at 0.5–0.8
5. build **hull/area** and **region/parsing** masks on the post-swap crop
6. **colour match** in LAB with **mask-weighted** mean/std, strength 0.2–0.4, statistics EMA'd at α≈0.25 with shot-cut reset and a fast-motion α bump
7. combine masks with `np.minimum.reduce(masks).clip(0,1)`; apply FaceFusion's soft-threshold `clip(0.5,1)` then `(x−0.5)*2` to every net-derived mask; feather σ = `0.125 × crop_width × blur` with `blur = 0.3` (σ=4.75 at 128, 9.5 at 256, 19 at 512)
8. EMA the mask across frames (the existing α=0.36 is reasonable; note it is a *second* smoother on top of the soft threshold, so consider lowering to ~0.25 if the mask still lags)
9. **grain/degrade** step
10. inverse warp crop (`BORDER_REPLICATE`, `INTER_LINEAR`) and mask (`BORDER_CONSTANT 0`, `INTER_LINEAR`, `.clip(0,1)`) into a **local paste patch** only, then `out = bg*(1−m) + face*m`
11. **do not** use `cv2.seamlessClone`; if you ever do, pass `mask.copy()` because it mutates the mask in place

Total extra cost of steps 2, 6, 7, 9, 10 at 256–512 px, from the measurements above: roughly **8–20 ms per face** excluding the restorer and the occlusion net — comfortably inside the stated 0.1–0.3 s budget. The items that would blow it are `seamlessClone` at 512 (56 ms, and temporally wrong), pixel-boost tiling (4–16× the ONNX swap cost), and any in-loop LPIPS.
