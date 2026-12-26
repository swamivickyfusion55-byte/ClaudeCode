# Temporal stability (flicker) in video face swapping

> **Note on method.** Published literature on *face-swap-specific* flicker is thin; most of what practitioners
> rely on lives in tool source code and forum lore. To close the biggest gaps I ran my own measurements on this
> exact stack (`inswapper_128.onnx` from HuggingFace, onnxruntime 1.19.2 CPU EP, 2 intra-op threads, OpenCV
> 4.11/5.1, 2 vCPU container). Everything labelled **[measured here]** is my own benchmark on this machine, not a
> source's figure. Raw scripts: `/tmp/claude-0/s/646435861116/scratchpad/sens.py`, `comp.py`, `flowacc.py`,
> `bench.py`. Numbers labelled **[my estimate]** are reasoned guesses, not measurements.

---

## Q1. Known causes of frame-to-frame flicker in a per-frame swap-and-paste pipeline, ranked

### Takeaway
The dominant cause is **geometric**: the ArcFace alignment matrix (derived from per-frame detections) changes
slightly every frame, and the swap network passes that change straight through to the output at roughly unity
gain — it neither amplifies nor absorbs it. The second-biggest cause is **the mask/segmentation changing shape
per frame**. Running a face restorer independently per frame is a real but *third-tier* contributor; making its
*strength* vary per frame is a documented, deliberately-dampened feature in at least one tool, which implies
practitioners found it visible.

### Cited Findings
- `inswapper_128` has no notion of temporal coherence: the model swaps faces frame-by-frame, so frame-level
  swapping is a likely source of jitter — [aimodels.fyi inswapper_128 overview](https://www.aimodels.fyi/models/huggingFace/inswapper128onnx-ezioruan)
- InsightFace's own `in_swapper` example README states the model and demo code is **no longer maintained**, so no
  upstream temporal fix is coming — [insightface/examples/in_swapper/README.md](https://github.com/deepinsight/insightface/blob/master/examples/in_swapper/README.md)
- A 2025 comparison paper lists **ghosting, expansion and flicker** as failure modes of current face-swap tools
  built on this model, attributing them to under-constrained 2D inference rather than a specific bug —
  [Comparative Analysis of Video Face Swap Tools](https://www.academia.edu/145414734/Comparative_Analysis_of_Video_Face_Swap_Tools_Architectural_Limitations_and_Research_Frontiers)
- Errors in landmark alignment or paste-back show up as frame-to-frame shimmer because the swap happens on a
  normalized 128×128 crop that is then inverse-warped into the full-resolution frame —
  [caljh/ai-free-face-swap](https://huggingface.co/caljh/ai-free-face-swap)
- Video face enhancement flicker is a recognised open research problem: current methods "still suffer from …
  inconsistent spatial-temporal visual effects (e.g., flickering)", requiring an explicit de-flickering mechanism
  — [Wang et al., *Efficient Video Face Enhancement with Enhanced Spatial-Temporal Consistency*, arXiv:2411.16468](https://arxiv.org/abs/2411.16468)
- FaceFusion's only temporal mechanism is a **detection-gap filler**, not a smoother: `track_faces()` builds
  tracks by bounding-box overlap and then `refill_faces()` **linearly interpolates the bounding box and all four
  landmark sets** between the surrounding detected anchors, while **reusing the anchor face's ArcFace embedding
  and scores verbatim** — [facefusion/face_tracker.py](https://github.com/facefusion/facefusion/blob/master/facefusion/face_tracker.py),
  [facefusion/face_creator.py `refill_faces`/`average_face_geometry`](https://github.com/facefusion/facefusion/blob/master/facefusion/face_creator.py)
- Third-party FaceFusion guides treat "flicker" as the swapped face briefly reverting to the original, and fix it
  by changing the **detector model** (to `retinaface`) and tuning **FACE DETECTOR SCORE** / **MASK PADDING** in
  preview — [FaceFusion 3.5.2 tuning guide](https://note.com/fine_dog7291/n/n6c5ef47c416d?hl=en),
  [aiprovideos mirror](https://aiprovideos.com/the-complete-guide-to-maintaining-facefusion-3-5-2-from-basic-operation-to-professional-tuning-settings-2/)
- A DeepFaceLab issue titled "Video output is shaking" collects a full merge-settings dump (erode/blur values,
  colour transfer) but shows no accepted fix in the thread —
  [iperov/DeepFaceLab issue #5716](https://github.com/iperov/DeepFaceLab/issues/5716)

### Measured ranking (my benchmark, see Q2 for the data)
| Rank | Cause | Evidence |
|---|---|---|
| 1 | **Alignment-matrix jitter** (translation / scale / rotation of the 128px crop) | 0.25 px of crop translation ⇒ mean \|Δ\| **1.40/255**, p95 **5.1**, max **36** in the swapped crop **[measured here]** |
| 2 | **Mask / occluder shape changing per frame** | XSeg is re-run per frame on a crop that is itself jittering, so mask-edge motion ≈ rank-1 jitter *plus* segmentation noise; your own log shows the occluder firing on 1078/1935 face-frames at mean 9.9 % of the crop — an edge that large moving even 1 px is visible **[inference]** |
| 3 | **Per-frame restoration with varying strength** | VisoMaster ships a damping slider specifically to narrow per-frame auto-blend variation (Q3) — [VisoMaster-Fusion user manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md) |
| 4 | **Identity/latent churn** (re-picking the source face or re-deriving the 512-d latent) | A cosine change of 2.6e-4 in the source latent ⇒ only 0.31/255 output change, so smooth churn is minor; *switching reference faces* is a step change and is large **[measured here]** |
| 5 | **Colour/grain/sharpening applied per frame with per-frame statistics** | DeepFaceLab's 2020 changelog credits the `sot-m` colour-transfer mode with reducing colour flickering, at ~5× the processing cost — reported via [DFL 2020 changelog summary](https://www.deepfaker.xyz/?page_id=1604) (secondary source; I could not fetch the original changelog) |
| 6 | **The swap network itself** | **Zero** — bit-exact determinism **[measured here]** |

### Inferences
- Because the network's gain is ≈1.0 (Q2), the flicker you see is almost exactly the flicker you put in. There is
  no "network noise" to filter out; there is only *input* noise to stop generating. This reorders the whole
  problem: stabilising the alignment matrix is worth more than any amount of output-domain smoothing.
- Your pipeline already One-Euro-smooths the **5 keypoints** and slow-EMAs the **scale**, but `inswapper` is fed a
  crop built from the *similarity transform* those keypoints imply. Smoothing keypoints independently does not
  guarantee a smooth 2×3 matrix — residual rotation and shear still wobble. Smoothing the **matrix parameters**
  themselves (tx, ty, log-scale, θ) is the more direct fix.
- Your log's `OPEN MOUTH` symptom and `occ_cut=191/1935` / `430 held while leaving` lines suggest the mask is
  switching *state* (held vs. following) rather than drifting — state switches are step changes in the mask, which
  no mask-EMA with α=0.36 can hide (a step is ~63 % resolved after 1 frame, ~95 % after 7). **[inference]**

### Gaps
- No controlled, published measurement ranking flicker causes in a swap-and-paste pipeline exists. The ranking
  above is mine, built from my measurements plus your log.
- I could not fetch the original DeepFaceLab changelog text for the `sot-m` / "flickering in overlay+rct mode"
  claims; they come from a Chinese-language mirror summary via search, so treat them as second-hand.

---

## Q2. Does `inswapper_128` itself vary frame to frame? By how much, and from what?

### Takeaway
**No — the network is bit-exactly deterministic on the CPU execution provider.** All observed frame-to-frame
variation comes from its *inputs*. The network is approximately **1-Lipschitz** with respect to the input crop:
output change ≈ input change (amplification 0.90–1.38 across translation, scale and rotation perturbations). It is
very *in*sensitive to the source latent. Damping therefore means stabilising the crop, not the network.

### Cited Findings
- Model signature confirmed: inputs `target [1,3,128,128] float32` and `source [1,512] float32`, output
  `[1,3,128,128]` — **[measured here]** from the ONNX graph of
  [ezioruan/inswapper_128.onnx](https://huggingface.co/ezioruan/inswapper_128.onnx)
- A real-time face-swap engine spec asks for a temporal filter to smooth jitter "around the eyes and chin" and
  **caches the target identity embedding so per-frame recognition is skipped** —
  [PedroLiu1999/faceswap issue #1](https://github.com/PedroLiu1999/faceswap/issues/1)

### Measured: determinism **[measured here]**
Two runs on byte-identical input: `mean|Δ| = 0.000000`, `max|Δ| = 0.000000` on a 0–255 scale.
Inference cost: **~1.92 s per call** at 2 intra-op threads (matches your log's `swap_avg=1676.9 ms`).

### Measured: sensitivity to crop perturbation **[measured here]**
Perturbations applied to the ArcFace-style similarity warp of a real aligned face crop
(`insightface/data/images/Tom_Hanks_54745.png` upsampled to 512 then re-warped to 128px). Units are 0–255.

| Perturbation | input mean\|Δ\| | **output mean\|Δ\|** | output p95 | output max | gain |
|---|---|---|---|---|---|
| translate 0.25 px | 1.318 | **1.399** | 5.13 | 36.2 | 1.06 |
| translate 0.5 px | 2.583 | **2.576** | 9.93 | 66.9 | 1.00 |
| translate 1.0 px | 4.921 | **4.820** | 19.49 | 97.2 | 0.98 |
| translate 2.0 px | 8.747 | **8.574** | 35.38 | 141.3 | 0.98 |
| scale +0.2 % | 0.363 | **0.500** | 1.70 | 20.9 | 1.38 |
| scale +1 % | 2.058 | **1.857** | 6.20 | 51.7 | 0.90 |
| rotate 0.25° | 0.932 | **1.100** | 3.86 | 22.7 | 1.18 |
| rotate 1.0° | 3.447 | **3.381** | 12.65 | 96.4 | 0.98 |

**Reading:** sub-pixel jitter already produces a *max* deviation of 20–36/255 — localised on high-contrast
structures (eye corners, nostrils, teeth, lid lines). Mean is small; the eye is sensitive to the max, in the
places that matter. Note the **>1 gain for small scale and small rotation** (1.38 and 1.18): the network is
*slightly* more sensitive to scale and rotation wobble than to translation of the same pixel magnitude. Your
separate slow-EMA on scale is the right instinct; it should be matched by one on rotation.

### Measured: sensitivity to the 512-d source latent **[measured here]**
| latent perturbation | cosine change | output mean\|Δ\| | output max\|Δ\| |
|---|---|---|---|
| ε = 1e-4 | 2.15e-6 | 0.025 | 0.66 |
| ε = 1e-3 | 2.64e-4 | 0.308 | 9.09 |
| ε = 1e-2 | 2.67e-2 | 2.699 | 67.1 |

**Reading:** the latent path is *near-linear and mild*. Recomputing the source latent per frame with tiny
variation costs almost nothing visually. But a *discrete* change — swapping which reference face feeds the latent,
or re-averaging a gallery as new views are added — is a step of the ε=1e-2 magnitude or larger and will show as a
one-frame identity pop. **Freeze the latent for the whole job per identity.**

### Measured: how much of the jitter is pure apparent motion? **[measured here]**
Key experiment: take the swapped output at jitter `dx`, and compare it to the *previous* output (a) raw,
(b) re-warped by the **known** affine difference, (c) re-warped by a **DIS ULTRAFAST** dense flow estimated on the
two input crops. Border 4 px excluded.

| jitter | raw mean\|Δ\| (p95) | known-affine compensated | DIS-flow compensated |
|---|---|---|---|
| 0.25 px | 1.481 (5.42) | **1.043 (3.53)** | 2.545 (9.75) |
| 0.5 px | 2.737 (10.42) | **1.579 (5.39)** | 4.898 (19.15) |
| 1.0 px | 5.151 (20.47) | **2.138 (7.25)** | 9.123 (37.05) |
| 2.0 px | 9.211 (37.28) | **2.442 (8.03)** | 15.598 (61.14) |

Two conclusions, both actionable:
1. **Re-registering the previous output with the known affine removes 30 % (at 0.25 px) to 74 % (at 2 px) of the
   frame-to-frame change.** The residual is the network's genuine response to new pixel content. So a temporal
   filter *in a motion-compensated frame* is 1.4–3.8× more effective than the same filter applied naively.
2. **A dense DIS flow warp made things 1.7× *worse* at every sub-pixel displacement.** Not because DIS is
   inaccurate globally — it recovers the shift precisely (table below) — but because applying the *per-pixel*
   field adds resampling noise larger than a sub-pixel misregistration. **Dense flow is the wrong tool below ~2–3
   px of motion.** Use the analytic affine you already have.

### Inferences
- You do not need any mechanism to damp the swap network. You need (a) a smooth alignment matrix and (b) a
  motion-compensated temporal filter. Everything else is secondary.
- Because gain ≈ 1 and the network is deterministic, a cheap offline diagnostic exists: feed the *same* crop
  through twice and confirm 0 difference; then feed consecutive real crops and the measured output Δ tells you
  exactly how much alignment jitter you still have. This turns flicker into a measurable, trackable number.

### Gaps
- My perturbation study used one real aligned face at one scale with a synthetic re-warp; absolute magnitudes will
  vary with face size, texture and lighting. The *gain ≈ 1* result is the robust part; the specific Δ values are
  illustrative.
- I found **no GitHub issue or paper** measuring inswapper's frame-to-frame variance, so there is nothing to
  corroborate my determinism and gain figures against. They should be re-run on the reader's own footage.
- I did not test ONNX Runtime's `ORT_ENABLE_ALL` graph optimisation or a Winograd-converted variant for
  determinism. Your log mentions a `FastSwap` Winograd path — **Winograd convolution is numerically different from
  direct convolution**, so a run-to-run A/B is not enough; if the Winograd path is selected per-frame or per-start,
  it could introduce a *persistent* offset between frames processed by different paths. Worth checking explicitly.

---

## Q3. Does per-frame face restoration cause flicker? Does varying strength make it worse? What do people do instead?

### Takeaway
Yes on both counts, and the strongest evidence is that a major tool ships an explicit **damping control for
per-frame restoration-strength variation**. Practitioner consensus, such as it exists, is: pick a restorer version
known to be temporally calmer (GFPGAN v1.3/v1.4 over CodeFormer), use a **fixed** blend, and fix the upstream swap
rather than leaning on the restorer.

### Cited Findings
- **CodeFormer flickers where GFPGAN does not.** A ComfyUI practitioner reports that `codeformer-v0.1.0.pth`
  "improves image quality but results in some flickering", and that specifying `GFPGANv1.3.pth` or
  `GFPGANv1.4.pth` "eliminates the flickering, but the image quality decreases" —
  [ComfyUI face-swap writeup](https://note.com/comfyui_lab/n/ne430d05d663d?hl=en)
- Restoration can *add* flicker: small per-frame differences appear as "shimmer on skin or flicker at the face
  boundary, most visible in exactly the frames that were already hard: motion blur, lighting changes, profile
  turns"; and "if enhancement makes flicker worse, the problem to fix is upstream" —
  [GFPGAN vs GPEN comparison](https://deepface.cam/blog/gfpgan-vs-gpen-face-enhancement/) *(vendor blog — treat as
  informed opinion, not measurement)*
- **Per-frame varying strength is a real feature, and tools dampen it.** VisoMaster's restorer exposes:
  - **Blend** — "mix ratio (0–100 %) between the restored face and the raw swap output. 100 % uses only the
    restorer result."
  - **Auto Restore** — "Automatically adjusts the blend amount **per frame** based on a sharpness analysis. Useful
    when face size or motion varies across a video." With an **Adjust Sharpness** offset slider (−60 to 60).
  - **Sharpness Mask / Mask Adjust** — "(0.00–1.00, default 1.00) scales the min/max blend range around the base
    auto-blend value — **lower values narrow the adjustment range for subtler automatic variation**."
  — [VisoMaster-Fusion user manual §5.2](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- VisoMaster also fixes the diffusion denoiser's noise: **Base Seed** is a "Fixed random seed (1–999) for
  reproducible noise patterns **across all frames** and all denoiser passes" —
  [same manual §6](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- Restorer **Alignment** choice matters for stability: "**Original** restores directly on the existing swap crop —
  the default and fastest option. **Blend** re-warps the crop to a standard ArcFace-aligned position before
  restoring" — [same manual §5.2](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- CodeFormer's **Fidelity Weight** (0–1): "lower values tend to produce higher-quality, more heavily restored
  results, while higher values stay closer to the original face" — [same manual §5.1](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- Cost framing: a GFPGAN step "runs a full model pass per detected face, per frame, on top of whatever the swap
  step already cost", and projects keep it off by default for that reason —
  [pfrankov/video-face-swap](https://github.com/pfrankov/video-face-swap)
- Community blend guidance: 50–70 % is "usually the sweet spot; 100 % looks plastic" —
  [third-party restorer comparison](https://visomaster.studio/blog/gfpgan-vs-codeformer-vs-gpen) *(unofficial)*

### Inferences
- The documented existence of "Mask Adjust … lower values narrow the adjustment range for subtler automatic
  variation" is the single best evidence that **per-frame-varying restore strength is visible and needs damping**.
  Your pipeline's "mean strength 0.23 (lowered where the footage is soft)" with "61 crops skipped" is exactly the
  pattern VisoMaster's Mask Adjust exists to tame — and *skipping* restoration on some frames is a hard 0/1 step,
  the worst case. **[inference]**
- Concrete recipe implied by the sources, for a CPU pipeline:
  1. **Never hard-skip.** Replace the skip with a strength that eases to 0 over several frames. A 0→0.23 step is a
     full-amplitude flicker event; your log shows 61 such events in 1879 crops.
  2. **Low-pass the strength itself.** Treat GPEN strength as a signal and EMA it, α ≈ 0.10–0.15 (≈ 7–10-frame
     time constant), or clamp its per-frame change to ±0.02. This is the direct analogue of Mask Adjust.
     *(α values are my estimate; no source gives a number.)*
  3. **Prefer one fixed strength per shot.** Compute the sharpness statistic over the whole shot (you already do a
     gallery pass over the video), take the median, and hold it constant between shot cuts. Your log reports
     `shot_cuts=0`, i.e. one continuous shot — so a single global strength is defensible for this job.
  4. **Restore on a stabilised crop.** If the crop you hand GPEN is the jittering one, GPEN's hallucinated detail
     re-lands differently each frame. Restoring the *motion-compensated* crop (Q2) and then warping out is
     strictly better. This is what VisoMaster's "Blend" alignment mode is doing in spirit.
- **Restore-once-and-reuse** is not viable for a talking face (expression changes), but a hybrid is: restore every
  frame, then temporally blend the *restored* crop against the motion-compensated previous restored crop at
  α ≈ 0.25–0.35, which costs ~0.4 ms at 256px **[measured here: `addWeighted` 256px = 0.04 ms; `remap` = 0.32 ms]**.
- GPEN at 256 ms/crop on your box is ~15 % of your per-face budget. Dropping it to **every 2nd frame** and
  flow-blending the in-between is *not* recommended: alternating restored/unrestored frames is a 12.5 Hz
  sharpness oscillation, the textbook flicker signature. Either restore every frame at fixed strength, or none.
  **[inference]**

### Gaps
- No controlled measurement of flicker amplitude introduced by GPEN/GFPGAN/CodeFormer per frame. The CodeFormer-
  flickers-more claim rests on a single practitioner report.
- No source states a numeric EMA alpha or step-clamp for restoration strength; my suggested values are estimates.
- `gpen_bfr_256.onnx` specifically: I found no discussion of its temporal behaviour versus GFPGAN or CodeFormer.

---

## Q4. Optical-flow temporal propagation: which implementations are cheap enough on CPU, and what do they cost?

### Takeaway
DIS optical flow is **absurdly cheap** — 0.34 ms for a 256×256 crop at PRESET_ULTRAFAST on 2 threads — i.e. ~0.1 %
of your per-face budget, and Farneback is ~30× more expensive. But my measurements show **dense flow warping
actively hurts for sub-pixel motion**; its value is for real motion of several pixels or more. For sub-pixel
alignment jitter, the analytic affine difference between consecutive alignment matrices is free and strictly
better.

### Cited Findings
- **DIS runs at 300 Hz up to 600 Hz on a single CPU core**, "order(s) of magnitude faster than state-of-the-art
  methods in the same range of accuracy" — [Kroeger et al., *Fast Optical Flow using Dense Inverse Search*,
  arXiv:1603.03590](https://arxiv.org/abs/1603.03590). (Those rates are for full frames at benchmark resolution,
  not 128px crops.)
- **Exact OpenCV DIS preset parameters** (from source, since `docs.opencv.org` returns HTTP 403 to non-browser
  clients):

  | preset | finestScale | patchSize | patchStride | gradientDescentIterations | variationalRefinementIterations |
  |---|---|---|---|---|---|
  | `PRESET_ULTRAFAST` | 2 | 8 | 4 | 12 | **0** |
  | `PRESET_FAST` (default) | 2 | 8 | 4 | 16 | 5 |
  | `PRESET_MEDIUM` | 1 | 8 | 3 | 25 | 5 |

  — [opencv/modules/video/src/dis_flow.cpp](https://github.com/opencv/opencv/blob/4.x/modules/video/src/dis_flow.cpp)
  (preset bodies at L1653–1678; class defaults `finest_scale=2, patch_size=8, patch_stride=4,
  grad_descent_iter=16, variational_refinement_iter=5, coarsest_scale=10` at L222–236)
- `create()`'s default preset is `PRESET_FAST`; `finestScale` is "Finest level of the Gaussian pyramid on which
  the flow is computed (zero level corresponds to the original image resolution). **The final flow is obtained by
  bilinear upscaling.**" — [opencv2/video/tracking.hpp L748–849](https://github.com/opencv/opencv/blob/4.x/modules/video/include/opencv2/video/tracking.hpp)
  — this is the mechanism behind the sub-pixel noise I measured: at `finestScale=2` the field is computed at 1/4
  resolution and bilinearly upscaled.
- `setCoarsestScale(-1)` means "the auto-computed coarsest scale will be used" — same header. **Relevant for small
  crops:** on a 128px crop the auto coarsest scale is far smaller than the stored `coarsest_scale=10`, which is
  why DIS is so cheap here.

### Measured: cost per call, 2 threads (`cv2.setNumThreads(2)`) **[measured here]**
| crop | DIS ULTRAFAST | DIS FAST | DIS MEDIUM | Farneback (lvls=3, win=15) | `remap` LINEAR | `addWeighted` |
|---|---|---|---|---|---|---|
| 128px | **0.10 ms** | 0.23 ms | 1.22 ms | 2.62 ms | 0.05 ms | 0.01 ms |
| 256px | **0.34 ms** | 0.95 ms | 3.32 ms | 10.47 ms | 0.32 ms | 0.04 ms |
| 512px | **2.51 ms** | 3.14 ms | 12.39 ms | 54.04 ms | 0.95 ms | 0.14 ms |

A full propagate-and-blend step at 256px (DIS ULTRAFAST + remap + addWeighted) is **≈ 0.4 ms** — 0.02 % of your
1677 ms swap. Cost is a non-issue; correctness is the issue.

### Measured: DIS sub-pixel accuracy on a 128/256px face crop **[measured here]**
Median recovered `flow_x` for a known pure translation:

| configuration | true 0.25 | 0.5 | 1.0 | 2.0 | cost (128px) | cost (256px) |
|---|---|---|---|---|---|---|
| ULTRAFAST (finest=2, varRef=0) | 0.25 | 0.51 | 1.02 | 1.98 | 0.12 ms | 0.51 ms |
| finest=1, varRef=5 | 0.25 | 0.50 | 1.00 | 2.00 | 0.89 ms | 3.59 ms |
| finest=0, varRef=5, stride=3 | 0.26 | 0.49 | 1.00 | 2.00 | 4.13 ms | 13.75 ms |
| finest=0, varRef=10, stride=2 | 0.26 | 0.50 | 1.00 | 2.00 | 7.94 ms | 23.83 ms |

**The global estimate is accurate even at ULTRAFAST.** It is the *per-pixel* field that is noisy. Hence the
recommended recipe below.

### Recommended recipe (synthesising the measurements) **[my construction, not a published recipe]**
```
# per face, per frame, in the ALIGNED CROP domain
M_t      : 2x3 ArcFace similarity matrix this frame (after your keypoint smoothing)
prev_out : previous frame's swapped crop, 128px, in ITS aligned frame M_{t-1}

# 1. analytic re-registration: bring prev_out into THIS frame's crop coordinates
A = M_t @ inv3x3(M_{t-1})                   # exact; costs microseconds
prev_reg = cv2.warpAffine(prev_out, A[:2], (128,128),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

# 2. OPTIONAL residual flow, only when real motion is large
#    gate: estimate median |flow| on the INPUT crops with DIS ULTRAFAST (0.10 ms)
f = dis.calc(gray(prev_in_reg), gray(cur_in), None)
if np.median(np.hypot(f[...,0], f[...,1])) > 3.0:      # px, my estimate
    prev_reg = cv2.remap(prev_reg, gx+f[...,0], gy+f[...,1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
# below ~3 px, SKIP the dense warp: measured to increase error 1.7x

# 3. confidence-gated temporal blend
resid = np.abs(cur_out.astype(np.float32) - prev_reg).mean()
w = 0.35 if resid < 6.0 else 0.0        # disocclusion / expression change -> trust current frame
out = cv2.addWeighted(cur_out, 1.0 - w, prev_reg, w, 0)
```
Blend weight `w = 0.30–0.35` is my estimate, chosen to match your existing mask EMA α = 0.36 so the mask and the
pixels have the same time constant (a mismatch between them is itself a flicker source). **No source gives a
published blend weight for flow-warped swapped crops** — see Gaps.

- **RAFT-small ONNX**: GPU-oriented. Even the "small" variant is ~1 M params with an iterative update operator
  (typically 12 iterations at inference); on 2 vCPU this is **far outside** a 0.1–0.3 s budget and offers nothing
  over DIS for a 128px crop. **Marked GPU-only. [my assessment — I found no CPU benchmark for RAFT-small at 128px]**
- **TV-L1** (`cv2.optflow.DualTVL1OpticalFlow`, opencv-contrib): iterative duality-based; in the same family as
  Farneback for cost or slower, and it lives in `opencv_contrib` which many ONNX-only deployments don't ship.
  **[my assessment — not benchmarked here]**

### Gaps
- `docs.opencv.org` serves HTTP 403 to non-browser clients, so I documented DIS from the OpenCV source and header
  rather than the rendered docs page. The parameter values are authoritative (they *are* the implementation) but I
  could not quote the docs page's prose.
- **I found no published or community recipe with concrete blend weights for optical-flow propagation of swapped
  face crops.** Not in FaceFusion, DeepFaceLab, Rope or VisoMaster. The recipe above is constructed from my
  measurements. This is a genuine hole in the field's public knowledge, not a search failure on one query.
- No CPU benchmark of RAFT-small at face-crop resolution found.

---

## Q5. Aligned-crop domain vs. frame domain: which is correct?

### Takeaway
**The aligned crop domain is correct, but only once you re-register consecutive crops to each other.** Smoothing in
the raw crop domain without re-registration is smoothing two differently-posed images together, which is the
classic cause of ghosting/double-edges. My measurement quantifies the win: re-registration removes 30–74 % of the
inter-frame difference before any filtering happens.

### Cited Findings
- VisoMaster's restorer **Alignment** control is exactly this distinction made into a setting: **Original**
  ("restores directly on the existing swap crop") vs **Blend** ("re-warps the crop to a standard ArcFace-aligned
  position before restoring") vs **Reference** ("aligns to the detected target face landmarks") —
  [VisoMaster-Fusion user manual §5.2](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- FaceFusion's temporal operation also happens in a *geometry* space, not pixel space: it averages **landmark sets
  and bounding boxes** (`average_points` over `'5'`, `'5/68'`, `'68'`, `'68/5'`) with a linear `average_factor`,
  and re-derives the face angle from the averaged landmarks (`estimate_face_angle(landmark_set['68/5'])`) —
  [facefusion/face_creator.py](https://github.com/facefusion/facefusion/blob/master/facefusion/face_creator.py)

### Measured comparison **[measured here, from Q2's table]**
At 1 px of alignment jitter, mean \|Δ\| between consecutive swapped crops:
- raw crop domain: **5.151**
- after analytic re-registration: **2.138** (−58 %)
- after dense DIS warp: 9.123 (+77 %, i.e. worse)

### Inferences
- **Correct order of operations:** smooth the *alignment matrix* → build the crop → swap → re-register the
  previous output into this crop's frame via `M_t · M_{t-1}⁻¹` → blend → restore at a smoothed strength → mask →
  paste back. Putting the temporal filter *after* the paste-back (frame domain) means the face's real motion gets
  smeared along with the jitter: you would be low-pass filtering genuine head movement, which reads as motion blur
  or rubber-banding, not as stability.
- **Why frame-domain EMA is actively wrong here:** a face moving 10 px/frame across the frame, EMA'd at α = 0.35,
  leaves a 3.5 px ghost of the previous face position every frame. In the aligned crop domain that same motion is
  ~0 px by construction (the crop *follows* the face), so the EMA only touches the residual. This is the whole
  argument for crop-domain filtering. **[inference, supported by the measured re-registration gain]**
- **Median-of-N** (N = 3) in the re-registered crop domain is the best choice for *impulsive* flicker — a single
  bad detection frame, a one-frame mask collapse, a one-frame restore skip. It rejects outliers completely where
  an EMA merely attenuates them, and costs ~0.3 ms at 128px (`np.median` over three 128×128×3 arrays).
  It needs 1 frame of lookahead (causal median-of-3 over t−2, t−1, t biases toward the past). Combining both —
  median-of-3 for outliers, then EMA α ≈ 0.3 for residual shimmer — is the standard video-denoising pattern.
  **[inference; no source for this applied to face swap]**
- **Temporal bilateral** (weight by `exp(-Δ²/2σ²)` per pixel across the N frames) is the principled version of my
  `resid < 6.0` gate: it preserves genuine change (mouth opening, disocclusion) while smoothing static regions. At
  128px × 3 frames this is a handful of NumPy ops, well under 1 ms. σ ≈ 8/255 is a reasonable starting point.
  **[my estimate]**
- Your reported `OpenMouth` and `face contacts` symptoms are *disocclusion* events — new pixel content with no
  temporal predecessor. Any unconditional temporal blend will drag stale mouth-interior pixels forward and produce
  exactly the "open mouth" artefact you describe. **The residual gate is not optional for your footage.**

### Gaps
- No source directly compares crop-domain vs frame-domain temporal filtering for face swapping; the argument above
  is mine, anchored on the measured re-registration gain and on VisoMaster's Alignment control existing at all.
- No published σ or N values for temporal bilateral / median filtering of face crops.

---

## Q6. Academic work: temporal consistency losses and blind temporal consistency as a CPU post-process

### Takeaway
Blind video temporal consistency is a well-defined, solved-on-GPU problem with two canonical methods — **Lai et
al. (ECCV 2018)** and **Deep Video Prior (NeurIPS 2020)** — both of which take *(original video, per-frame
processed video)* and emit a temporally consistent video, i.e. exactly your post-process shape. **Neither is
viable on 2 CPU vCPUs**, and the older gradient-domain method (Bonneel et al.) is documented at **0.25 FPS on CPU**
(~4 s/frame). The useful transfer is the *principle*, not the code.

### Cited Findings
- **Lai et al. 2018** — "takes the original unprocessed and per-frame processed videos as inputs to produce a
  temporally consistent video. Consequently, our approach is **agnostic to specific image processing algorithms**
  applied on the original video." Trained by "minimizing both **short-term and long-term temporal losses** as well
  as the **perceptual loss** to strike a balance between temporal stability and perceptual similarity." Crucially:
  "**At test time, our model does not require computing optical flow** and thus achieves real-time speed even for
  high-resolution videos." — [arXiv:1808.00449](https://arxiv.org/abs/1808.00449)
- Architecture: "two strided convolutional layers, B residual blocks, one **ConvLSTM** layer" and a
  transposed-conv decoder; the ConvLSTM "captures the spatial-temporal correlation of natural videos" and lets the
  network "be applied to videos with arbitrary lengths" — [arXiv:1808.00449 PDF, §3](https://arxiv.org/pdf/1808.00449v1)
- Optical flow is used **only in the training loss**: "We use the **FlowNet2** to efficiently compute the backward
  flow between I_{t−1} and I_t", with occlusion masks — [arXiv:1808.00449 PDF, §3](https://arxiv.org/pdf/1808.00449v1)
- **Hard runtime numbers:** on "a 3.4 GHz Intel i7 CPU (64G RAM) and an Nvidia Titan X", "the execution speed
  achieves **418 FPS on GPU** for videos with a resolution of 1280 × 720. In contrast, the speed of **Bonneel et
  al. is 0.25 FPS on CPU**." — [arXiv:1808.00449 PDF, §5](https://arxiv.org/pdf/1808.00449v1)
  **This is the key feasibility datum: Bonneel's gradient-domain blind consistency ≈ 4 seconds per 720p frame on
  CPU — 13–40× over your whole per-face budget.**
- **Deep Video Prior (Lei, Xing, Chen, NeurIPS 2020)** — "only trained on a pair of original and processed videos
  directly instead of a large dataset. Unlike most previous methods that enforce temporal consistency with optical
  flow, we show that temporal consistency can be achieved by **training a convolutional network on a video with the
  Deep Video Prior**", plus "a carefully designed **iteratively reweighted training strategy** … to address the
  challenging **multimodal inconsistency** problem" — [arXiv:2010.11838](https://arxiv.org/abs/2010.11838)
- Video *face* enhancement has its own dedicated de-flickering line of work using a **3D-VQGAN** backbone with
  "spatial-temporal codebooks recording high-quality portrait features and residual-based temporal information",
  trained in two stages, and benchmarked on VFHQ-Test against "blind face video restoration **and de-flickering**
  methods on both efficiency and effectiveness" — [arXiv:2411.16468](https://arxiv.org/abs/2411.16468)

### Inferences
- **Deep Video Prior is the wrong shape for you**: it trains a CNN per video pair. That is minutes-to-hours of GPU
  training per clip. Mark GPU-only, and in practice GPU-and-slow.
- **Lai et al. is the right shape but still GPU**: a ConvLSTM over full 1280×720 frames. 418 FPS on a Titan X maps
  to roughly 1–4 s/frame on 2 CPU vCPUs **[my estimate — I have no CPU benchmark; the paper reports GPU only]**,
  and there is no released ONNX export I could find. Mark GPU-only.
- **What transfers to CPU is the loss structure, reimplemented as a filter.** Lai's short-term temporal loss is, in
  effect, "penalise `||O_t − warp(O_{t−1})||` weighted by an occlusion mask". My re-registration + residual-gated
  blend (Q4) is a one-step, closed-form, zero-training version of precisely that objective: the analytic affine
  plays the role of the flow, and the residual gate plays the role of the occlusion mask. The measured 30–74 %
  reduction in inter-frame difference is the practical payoff. **[inference]**
- **Bonneel et al.'s 0.25 FPS on CPU closes the door on gradient-domain blind consistency** for a 2 vCPU pipeline.
  Do not pursue it.
- Note that *your* problem is strictly easier than blind video temporal consistency: BVTC methods must work
  without knowing *why* frames are inconsistent. You know exactly why (alignment jitter, mask churn, restore-
  strength churn) and you have the alignment matrices in hand. Spending effort on a general BVTC post-process when
  you can fix the cause is backwards. **[inference]**

### Gaps
- No CPU runtime figure exists for Lai et al.'s network; the paper reports GPU FPS only. My 1–4 s/frame figure is
  an estimate.
- I did not fetch Bonneel et al. (SIGGRAPH Asia 2015) directly; the 0.25 FPS figure comes from Lai et al.'s
  comparison table, which is a reasonable but second-hand source.
- I found **no paper at all** on temporal consistency specifically for *identity-swap* (as opposed to face
  *enhancement* or general video-to-video) that offers a CPU-feasible post-process.
- arXiv's abstract pages were fetched via `curl` (the WebFetch tool could not resolve these hosts in this
  session); content is verbatim from arxiv.org.

---

## Q7. What the tools actually expose, and what users set

### Takeaway
No mainstream tool has a "temporal smoothing" slider. What they have is (a) **detection-gap filling with linear
geometric interpolation** (FaceFusion), (b) **mask shaping and edge softness** (all of them), and (c) **restore-
blend damping** (VisoMaster). Users fight flicker mainly by changing detector/mask settings, not by any temporal
control.

### FaceFusion — exact defaults from source
| Setting | Default | Range / choices | Source |
|---|---|---|---|
| `--face-detector-model` | `yolo_face` | incl. `retinaface`, `scrfd` | [program.py L100](https://github.com/facefusion/facefusion/blob/master/facefusion/program.py) |
| `--face-detector-score` | **0.5** | 0.0–1.0 step 0.05 | [program.py L106](https://github.com/facefusion/facefusion/blob/master/facefusion/program.py), [choices.py L164](https://github.com/facefusion/facefusion/blob/master/facefusion/choices.py) |
| `--face-detector-angles` | `0` | 0, 90, 180, 270 | program.py L105 |
| `--face-landmarker-model` | `2dfan4` | — | program.py L114 |
| `--face-landmarker-score` | **0.5** | 0.0–1.0 step 0.05 | program.py L115 |
| **`--face-tracker-score`** | **0.0 (off)** | **0.0–0.5 step 0.05** | [program.py L139](https://github.com/facefusion/facefusion/blob/master/facefusion/program.py), [choices.py L170](https://github.com/facefusion/facefusion/blob/master/facefusion/choices.py) |
| `--face-occluder-model` | `xseg_1` | — | program.py L147 |
| `--face-parser-model` | `bisenet_resnet_34` | — | program.py L148 |
| `--face-mask-types` | `box` | `box`, `occlusion`, `region`, `area` | program.py L149 |
| `--face-mask-blur` | **0.3** | 0.0–1.0 step 0.05 | program.py L152, choices.py L166 |
| `--face-mask-padding` | `0 0 0 0` | 0–100 each | program.py L153 |
| `--reference-face-distance` | **0.3** | — | program.py L130 |
| `--face-selector-mode` | `reference` | — | program.py L123 |
| `--face-swapper-pixel-boost` | (model-dependent) | `128x128`…`1024x1024` | facefusion.ini `[processors]` |

**What `face-tracker-score` actually does** (the most temporally-relevant option in any of these tools) — read the
source, because the name is misleading:
- `track_faces(vision_frames, score)` takes a **window of frames with the target at the centre index**
  (`target_index = len(vision_frames) // 2`) — so it is **non-causal / needs lookahead**.
- Tracks are formed by **bounding-box overlap** (`calculate_bounding_box_overlap`) against the last face in each
  track; a face joins a track if overlap `> score`. With the default `0.0` the tracker is disabled.
- `refill_faces()` then fills **only the gaps** — frames where no face was detected — by
  `average_face_geometry([anchor_prev, anchor_next], average_factor)` with
  `average_factor = (gap_index − prev) / (next − prev)`, i.e. **plain linear interpolation of the bounding box and
  of all four landmark sets**, and `estimate_face_angle()` recomputed from the interpolated landmarks.
- The **embedding, `embedding_norm` and `score_set` are copied from the nearer anchor**, not interpolated
  (`face_anchor = face_first if average_factor < 0.5 else face_middle`).
- **It does not smooth detections that exist.** FaceFusion has no landmark smoother.
— [face_tracker.py](https://github.com/facefusion/facefusion/blob/master/facefusion/face_tracker.py),
  [face_creator.py L121–161](https://github.com/facefusion/facefusion/blob/master/facefusion/face_creator.py)

Third-party FaceFusion guidance users actually follow: switch **FACE DETECTOR MODEL to retinaface** for difficult
scenes; reduce **FACE MASK BLUR to ~0.1** to sharpen borders; switch to **occlusion** mask mode when hands cross
the face; raise **FACE SWAPPER PIXEL BOOST to 512×512 or 1024×1024** for quality —
[FaceFusion 3.5.2 guide](https://note.com/fine_dog7291/n/n6c5ef47c416d?hl=en). *(Note: lowering mask blur to 0.1
is likely to make flicker **worse**, since a harder mask edge makes mask-shape jitter more visible. The guides are
optimising for sharpness, not stability. **[inference]**)*
One promotional article claims FaceFusion "uses temporal consistency algorithms to ensure the face doesn't flicker"
— [Global AI Force](https://globalaiforce.com/facefusion-how-to-install-and-set-up-2026-guide/) — **this is
contradicted by the source code**, which contains only the gap-filling interpolator described above.

### DeepFaceLab — exact merger parameters from source
From [merger/MergerConfig.py](https://github.com/iperov/DeepFaceLab/blob/master/merger/MergerConfig.py):
- `mode_dict = {0:'original', 1:'overlay', 2:'hist-match', 3:'seamless', 4:'seamless-hist-match', 5:'raw-rgb',
  6:'raw-predict'}` — default `overlay`
- `mask_mode_dict = {0:'full', 1:'dst', 2:'learned-prd', 3:'learned-dst', 4:'learned-prd*learned-dst',
  5:'learned-prd+learned-dst', 6:'XSeg-prd', 7:'XSeg-dst', 8:'XSeg-prd*XSeg-dst',
  9:'learned-prd*learned-dst*XSeg-prd*XSeg-dst'}` — default `4`
- `ctm_dict = {0:"None", 1:"rct", 2:"lct", 3:"mkl", 4:"mkl-m", 5:"idt", 6:"idt-m", 7:"sot-m", 8:"mix-m"}` —
  default `rct`
- `erode_mask_modifier`: clipped to **−400…400**; `blur_mask_modifier`: **0…400**;
  `motion_blur_power`: **0…100**; plus `super_resolution_power`, `image_denoise_power`, `bicubic_degrade_power`,
  `color_degrade_power`, `output_face_scale`, `hist_match_threshold` (default 238)
- `blursharpen_amount`: **−100…100**, with `sharpen_dict = {0:"None", 1:'box', 2:'gaussian'}`

Community/changelog claims (secondary sources, treat with care):
- `sot-m` colour transfer "reduced color flickering" but takes ~**5× longer**; a fix for "flickering in
  overlay+rct mode" is also logged — [DFL 2020 changelog summary](https://www.deepfaker.xyz/?page_id=1604)
- Guides recommend "try all [colour transfer] modes to find the best" and suggest the **denoise image sequence**
  option for face jittering in video — [DeepFaceLab 2.0 Guide, DeepfakeVFX](https://www.deepfakevfx.com/guides/deepfacelab-2-0-guide/),
  [DeepWiki user guides](https://deepwiki.com/iperov/DeepFaceLab/3-user-guides)
- `super_resolution_power` is a 0–100 setting, adjustable live with the **T** and **G** keys in interactive merge —
  [DeepWiki](https://deepwiki.com/iperov/DeepFaceLab/3-user-guides)
- An unresolved "Video output is shaking" issue with a full settings dump —
  [issue #5716](https://github.com/iperov/DeepFaceLab/issues/5716)

### Rope / VisoMaster (Rope lineage) — from the official manual
[VisoMaster-Fusion user manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md):
- **Strength** — "Runs additional swap iterations on the result… Amount slider goes up to **500 % (5× passes)**.
  **200 % is a common sweet spot.**" (More passes = more opportunity for jitter amplification. **[inference]**)
- **Pre-Swap Sharpness** — range **0.0–2.0, default 1.0**; "may interfere with Auto Face Restorer."
- **Profile Angle Mask** — "automatically fades the far side of the face when the head is turned in profile view":
  **Angle Threshold 0–90°**, **Fade Strength 0–100**. *Directly relevant to your side-view/kiss cases.*
- **Occlusion Mask** — **Occluder Size −100…100**; **Tongue/Mouth Priority** toggle "uses FaceParser to prevent the
  tongue or inner mouth from being accidentally erased when growing the mask"; shared **Occluder/DFL XSeg Blur**.
- **XSeg Mask** — **Size −20…20**, **Mouth/Lips Protection** toggle "prevents XSeg from masking out the inner
  mouth area (**useful for open mouths**)", plus an **XSeg Mouth** second pass with its own Size/Blur/grow sliders
  for Mouth, Upper Lip, Lower Lip. *Directly relevant to your `OpenMouth` symptom.*
- **Mouth-cavity handling** — "Repositions and scales the original mouth region to fit cleanly inside the swapped
  face"; **Use Original Mouth**, **Cavity Blur Amount**, **Cavity Shadow (Gamma)**, **Paste After Restorer**,
  **Smart Sharpen (USM)**, **Mouth Zoom 0.90–1.20**.
- **Restore Eyes / Restore Mouth** — blend the *original* eyes/mouth back in with Blend Amount, Feather Blend,
  Size Factor, X/Y Radius Factor, offsets. *A standard trick: the regions that flicker worst are the regions you
  can take from the footage instead.*
- **Blend Adjustments** — **Final Blend** toggle + **Final Blend Amount**, and **Overall Mask Blend Amount**
  ("combined blending distance for the active masks, excluding the border mask").
- **Mask View Selection** dropdown (`swap_mask`, `diff`, `texture`) — "lets you inspect the active composite mask in
  the preview… useful for diagnosing blending issues before committing to a full render." *A debugging affordance
  worth copying: render the mask as a video and look at it directly.*
- **Restorer controls** — see Q3 (Blend 0–100 %, Auto Restore, Adjust Sharpness −60…60, Sharpness Mask / Mask
  Adjust 0.00–1.00 default 1.00, Second Restorer / Apply at End, CodeFormer Fidelity Weight 0–1).
- **Denoiser Base Seed** — "Fixed random seed (1–999) for reproducible noise patterns **across all frames**."
- Rope-Pearl tutorial advice is to "fine-tune the blend ratio" and "enable strength and adjust size border
  distance to fix errors" — [Rope Pearl guide, Furkan Gözükara](https://medium.com/@furkangozukara/best-deepfake-open-source-app-rope-so-easy-to-use-full-hd-feceswap-deepface-tutorials-for-3ce91d5718bc)
- VisoMaster's only documented flicker-adjacent advice for crowd shots is to raise the **Similarity Threshold** so
  detection locks onto the assigned face — a *detection* fix, per
  [VisoMaster tutorial](https://visomaster.com/posts/visomaster-ai-face-swap-guide)

### Inferences
- Across all four tools, the mechanisms that exist are: **interpolate missing detections**, **soften/shape the
  mask**, **damp the restorer**, **fix the noise seed**, **blend original regions back in**. Nobody ships a
  temporal filter on the swapped pixels. If you implement the re-registered temporal blend from Q4, you are ahead
  of every tool listed. **[inference]**
- Two of VisoMaster's controls map 1:1 onto symptoms in your log and are worth copying verbatim:
  **Mouth/Lips Protection** (your `OpenMouth`) and **Profile Angle Mask** with an angle threshold and fade strength
  (your side-view/kiss `SteadyShape` cases). Your log already has a `SIDE-VIEW: outline mask used on 979
  face-frames (mean weight 0.80)` — so the mechanism exists; the missing piece is likely a *smooth* angle→weight
  ramp rather than a threshold, since a weight that switches state is a step.
- Your log's `REVERTS=0` is notable: you are not reverting, you are painting on 100 % of frames. So your flicker is
  **not** FaceFusion's class of flicker (face popping back to original). It is pixel-level instability within a
  continuously-painted face — which is exactly the alignment/mask/restore class, and exactly what Q2's measurements
  address.

### Gaps
- `facefusion/face_analyser.py` returns 404 on master (the module was reorganised into `face_creator.py`,
  `face_selector.py`, `face_tracker.py`); older guides referring to it are out of date.
- I could not retrieve FaceFusion's `translations/en.json` help strings, so the official one-line description of
  `face_tracker_score` is unquoted; the behaviour above is read directly from the implementation instead, which is
  stronger evidence anyway.
- No Rope-specific (as opposed to VisoMaster/Rope-Pearl) flicker setting found; Rope's own docs were not located.
- The window size FaceFusion passes to `track_faces` (how many lookahead frames) is set in the frame-processing
  layer, which I did not fetch; `--target-frame-amount` defaults to `2` in the `[frame_distribution]` group but I
  did not confirm it is the same quantity.

---

## Consolidated implementation priority (synthesis)

Ordered by measured impact per unit of CPU, for this specific pipeline:

1. **Smooth the alignment matrix, not just the keypoints** — One-Euro on `(tx, ty, log s, θ)` decomposed from the
   similarity transform, instead of (or in addition to) the 5 keypoints. Cost ~0. Addresses rank-1 cause; note the
   measured **gain 1.38 for scale and 1.18 for rotation** vs 1.0 for translation, so rotation deserves its own
   smoother alongside your existing scale EMA. **[measured here + inference]**
2. **Re-register and temporally blend the swapped crop** — `A = M_t · M_{t-1}⁻¹`, `warpAffine`, residual-gated
   `addWeighted` at w ≈ 0.30–0.35. **Cost ≈ 0.1 ms.** Measured to remove 30–74 % of inter-frame difference.
   **[measured here]**
3. **Stop hard-skipping restoration and low-pass its strength** — EMA α ≈ 0.10–0.15 or a ±0.02/frame clamp; better,
   one median strength per shot. Cost ~0. Your log shows 61 hard skips and per-frame-varying strength, the exact
   pattern VisoMaster ships a damper for. **[sourced principle, estimated constants]**
4. **Freeze the source latent per identity for the whole job.** Cost ~0; measured latent sensitivity is mild but a
   reference-face switch is a step change. **[measured here]**
5. **Make every mask weight a ramp, never a threshold** — side-view weight, occluder hold/release, mouth
   protection. A binary state change cannot be hidden by an α = 0.36 EMA (a step is only 63 % resolved after one
   frame). **[inference]**
6. **Do not add dense optical flow below ~3 px of motion** — measured to increase error 1.7×. Use DIS ULTRAFAST
   (0.10 ms at 128px) only as a *gate* / global motion estimate, and only warp densely above the threshold.
   **[measured here]**
7. **Do not pursue blind video temporal consistency as a post-process** — Lai et al. is GPU-only (418 FPS on Titan
   X, no ONNX export found), Deep Video Prior trains per video, and Bonneel et al. is documented at **0.25 FPS on
   CPU**. **[sourced]**
8. **Add a measurement harness**: inswapper is bit-exactly deterministic, so `mean|out_t − reregister(out_{t-1})|`
   is a clean, reproducible flicker metric you can log per frame and optimise against. **[measured here]**
