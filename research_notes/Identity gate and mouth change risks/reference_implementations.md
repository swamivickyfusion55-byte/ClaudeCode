# Reference Implementations We Can Port From (code archaeology)

**Method note.** Everything below marked "READ FIRST-HAND" was obtained by cloning the repository
and reading the file on disk, not from a description, a wiki, or a release note. Clones were taken
2026-12-26 at these commits (all line numbers and quotes are against these exact trees):

| Repo | Commit | Date | Licence (checked in-tree) |
|---|---|---|---|
| `VisoMasterFusion/VisoMaster-Fusion` (v3.12.3) | `f2d6f5ebe190b631ee5c8972332083cf7f8a3e72` | 2026-10-04 | **GPL-3.0** (`LICENSE` = GNU GPL v3) |
| `visomaster/VisoMaster` (upstream) | `18b5398b35cb7ebaa5f0f28d9025763da29b74c6` | 2025-03-09 | **GPL-3.0** |
| `hacksider/Deep-Live-Cam` | `b8ecb07079e4659ba186cd1a1b47b483b2081b94` | 2026-12-14 | **AGPL-3.0** |
| `facefusion/facefusion` | `816ece1dace81bb70ba670e35f5cc997dfb490a0` | 2026-12-19 | **OpenRAIL-AS** (see Licence section — *not* OSI, use-restricted) |
| `Hillobar/Rope` | `bf17d2305b127dde1c55ffe301c4ee0f32ae220b` | 2026-07-11 | **NO LICENCE FILE AT ALL** → all rights reserved |
| `rishabh4496/roop-ultimate` | `49d6528a494e091882bc8e8d4782083c6780f87e` | 2026-12-26 | **AGPL-3.0** |

**Blunt licence conclusion up front: not one of these repositories is safely copyable into a
closed/commercial project.** GPL-3.0 and AGPL-3.0 are both strong copyleft (AGPL additionally
triggers on network use). FaceFusion's `LICENSE.md` is three lines long — `OpenRAIL-AS license /
Copyright (c) 2026 Henry Ruhs` — with *no licence body in the repo*; OpenRAIL-AS is a
use-restricted licence, not an open-source one. Rope ships no licence at all. **Therefore: report
and re-implement ALGORITHMS from scratch; copy no source lines.** The quotes below exist so the
claims can be checked, not as a source to paste from.

---

## Priority 1 — the mouth decision, and how (or whether) it avoids painting over an object

### Takeaway

**VisoMaster-Fusion's "XSeg Mouth/Lips Protection" HAS the object-at-the-mouth problem. It has no
guard of any kind.** It is seven lines: take FaceParser classes 11/12/13 on the *swapped* crop,
dilate by 2 px, and force those pixels to "face" in the XSeg mask. No area limit, no brightness
test, no connectivity test, no occluder-certainty test, no lip-polygon bound beyond the parser
classes themselves. **However, the same repo contains two *other* features that solve exactly the
problem we have, with the opposite polarity — `OccluderTonguePriorityToggle` and
`XSegExcludeInnerObstaclesToggle` ("Face Obstacles Protection") — and the latter is the single most
portable idea found in this whole exercise.**

### Cited Findings

#### 1a. "Mouth/Lips Protection" — the mask is built (READ FIRST-HAND)

`app/processors/face_masks.py`, lines 783–791, inside `process_masks_and_masks()`
— [VisoMaster-Fusion @ f2d6f5e](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/f2d6f5ebe190b631ee5c8972332083cf7f8a3e72/app/processors/face_masks.py#L783):

```python
        # ---------- 1.5 XSEG MOUTH PROTECTION (NEW) ----------
        if need_xseg_mouth_protection and labels_swap is not None:
            # Class 11: Inner Mouth, 12: Upper Lip, 13: Lower Lip
            # We include lips to ensure XSeg doesn't cut into the lip boundaries.
            m = self._mask_from_labels_lut(labels_swap, [11, 12, 13])
            m = self._dilate_binary(m, 2, mode="conv")
            result["inner_mouth_protection"] = (
                resize_to_target(m.unsqueeze(0)).clamp(0, 1).squeeze()
            )
```

`labels_swap` comes from `self._faceparser_labels(swap_restorecalc)` (line 749) — i.e. the parser
is run on the **swapped (already face-swapped) 512×512 crop**, not on the original frame.

#### 1b. "Mouth/Lips Protection" — the mask is applied (READ FIRST-HAND)

`app/processors/face_masks.py`, lines 1442–1448, end of `apply_dfl_xseg()`:

```python
        if inner_mouth_mask is not None:
            # Mouth mask protection
            outpred = outpred * (1.0 - inner_mouth_mask)
            if outpred_noFP.dim() == 2:
                outpred_noFP = outpred_noFP.unsqueeze(0)
            outpred_noFP = outpred_noFP * (1.0 - inner_mouth_mask)
```

Polarity matters: inside `apply_dfl_xseg` the XSeg output has been inverted at line 1287
(`outpred = 1.0 - outpred  # Invert: Face becomes 0, Background/Obstacles become 1`). So
multiplying by `(1 - inner_mouth_mask)` drives the mouth region to **0 = FACE**, i.e. it *forcibly
disables occlusion detection inside the mouth*. This is precisely the failure mode described in the
brief.

Plumbing: `app/processors/workers/frame_worker_pipeline.py` lines 2455–2471 downsamples the 512
mask to 256 with `t256_near` (nearest) and passes it as `inner_mouth_mask=` to `apply_dfl_xseg`.

#### 1c. Does it have the object-at-the-mouth problem? — YES, and here is why

- The protection polygon is the FaceParser's classes 11/12/13 **on the swapper's output**. A
  face-swap network, given a crop where a cup or a kiss partner occludes the mouth, still
  hallucinates a complete mouth there; the parser then labels that hallucinated mouth as 11/12/13.
  So the protection activates exactly in the case we need it suppressed.
- There is **no second condition** anywhere. `grep -rn "XSegExcludeInnerMouthToggle"` over the whole
  tree returns only four sites: the UI definition, one `need_*` flag, one `need_any_parser` clause,
  and the 512→256 resize. No area cap, no darkness heuristic, no connectivity, no comparison against
  the occluder's own confidence.
- The UI help text is candid about the scope: `"Prevents XSeg from masking out the inner mouth area.
  Fixes artifacts where open mouths are mistaken for obstacles."` —
  `app/ui/widgets/swapper_layout_data.py:411-418`. Default is `False`, level 2, gated on
  `DFLXSegEnableToggle`.

**So: VisoMaster-Fusion does not solve our problem. It ships the same bug, defaulted off, with a
manual toggle.**

#### 1d. `OccluderTonguePriorityToggle` — "Tongue/Mouth Priority", the OPPOSITE polarity (READ FIRST-HAND)

This is the "parser option" the brief heard about, and it is *not* the same mechanism. In
`apply_occlusion()`, `app/processors/face_masks.py` lines 1145–1168:

```python
        protected_mouth_region = None

        if (
            parameters is not None
            and parameters.get("OccluderTonguePriorityToggle", False)
            and original_face_512 is not None
        ):
            # 1. Get FaceParser labels for original face
            labels = self._faceparser_labels(original_face_512)
            # 2. Extract Inner Mouth (Class 11)
            mouth_mask = self._mask_from_labels_lut(labels, [11])
            # 3. Resize to 256x256 to match occluder
            mouth_mask_input = mouth_mask.unsqueeze(0).unsqueeze(0)
            mouth_mask_256 = F.interpolate(
                mouth_mask_input, size=(256, 256), mode="nearest"
            ).squeeze(0)
            # 4. Identify "Obstacle in Mouth"
            protected_mouth_region = (outpred < 0.5) * (mouth_mask_256 > 0.5)
```

and at the end of the same function (lines 1205–1207), after the ±N-iteration 3×3 conv dilation:

```python
        # --- RESTORE PROTECTED REGION ---
        if protected_mouth_region is not None:
            # Explicit float cast to avoid boolean subtraction error
            outpred = outpred * (1.0 - protected_mouth_region.float())
```

Here `outpred` is **1 = face, 0 = occlusion** (un-inverted, see line 1140
`outpred = outpred > 0  # Binarize: True(1) = Face, False(0) = Occlusion`). So this forces the
region to **0 = OCCLUSION = keep the original pixels**.

Three differences from 1a/1b that matter enormously for our use case:
1. Parser is run on **`original_face_512`**, not the swapped crop.
2. Only **class 11** (inner mouth), not 11+12+13.
3. **It is an AND with the occluder's own detection**: `(outpred < 0.5) * (mouth_mask_256 > 0.5)`.
   It only acts where the occluder *already said* "obstacle". Its job is to stop the Occluder-Size
   dilation from back-filling a genuine in-mouth obstacle hole. UI help:
   `"Prevents the tongue or inner mouth objects from being erased when increasing the Occluder Size.
   Uses FaceParser to protect inner mouth area."` (`swapper_layout_data.py:395-402`, default False.)

**This is the conservative/safe polarity: an ice-cream, a cup or another person's lips at the mouth
survives, because the occluder's hole is re-asserted rather than filled.** It is not a solution to
"the occluder cuts an open mouth"; it is a solution to "the occluder's dilation eats an in-mouth
object". The two toggles are *opposites*, and VisoMaster-Fusion ships both and lets the user choose.

#### 1e. `XSegExcludeInnerObstaclesToggle` — convex-hull obstacle shield (READ FIRST-HAND) — **the best idea found**

`app/processors/face_masks.py` lines 1293–1372. On CPU via OpenCV:

```python
        needs_smart_expand_1 = (amount < 0) and exclude_obstacles
        ...
        if needs_smart_expand_1 or needs_smart_expand_2:
            # Re-invert temporarily to find the solid face contour (Face=1)
            face_mask = 1.0 - outpred
            mask_np_uint8 = (face_mask.squeeze() * 255).to(torch.uint8).cpu().numpy()
            contours, _ = cv2.findContours(
                mask_np_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            hull_mask_np = mask_np_uint8.copy()
            if len(contours) > 0:
                largest_contour = max(contours, key=cv2.contourArea)
                hull = cv2.convexHull(largest_contour)
                cv2.drawContours(hull_mask_np, [hull], -1, 255, thickness=cv2.FILLED)

            # Obstacles are the gaps exactly inside the face hull
            raw_obstacles_np = cv2.bitwise_and(
                hull_mask_np, cv2.bitwise_not(mask_np_uint8)
            )
            # Use morphological opening to remove thin boundary slivers (1-3px)
            kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            true_obstacles_np = cv2.morphologyEx(
                raw_obstacles_np, cv2.MORPH_OPEN, kernel_morph
            )
```

and the shield that limits dilation (lines 1350–1367):

```python
            if exclude_obstacles and true_obstacles is not None:
                # Shield only grows at 50% of the face expansion rate.
                shield_r = max(1, r // 2)
                shield_k = 2 * shield_r + 1
                face_mask = 1.0 - outpred
                dilated_face = F.max_pool2d(face_mask, kernel_size=k, stride=1, padding=r)
                shield = F.max_pool2d(true_obstacles, kernel_size=shield_k, stride=1, padding=shield_r)
                expanded_safe = torch.clamp(dilated_face - shield, 0.0, 1.0)
                final_face = torch.maximum(face_mask, expanded_safe)
                outpred = 1.0 - final_face
```

Exact parameters: `cv2.RETR_EXTERNAL` + `CHAIN_APPROX_SIMPLE`; largest contour by `contourArea`;
`cv2.convexHull`; `MORPH_OPEN` with an **ELLIPSE 5×5** structuring element; shield dilation radius =
`max(1, r // 2)` where `r` is the face-expansion radius (so the shield grows at exactly **50 %** of
the face-expansion rate); face recovered as `max(original_face, dilate(face) - dilate(shield))`.
UI help: `"Prevents XSeg from masking out the face obstacles that cover the face like glasses,
microphone, hand on face, etc. when using positive values."` (`swapper_layout_data.py:419-426`,
default `False`).

**This is a connectivity/topology test, not a certainty test** — the one thing that *does*
distinguish "hole inside the face hull" (an object) from "the model shrank the face outline". It is
pure OpenCV on a 256×256 uint8 mask, so it costs roughly a millisecond on CPU; it reuses the
existing 256×256 XSeg output and needs **no parser model at all**.

#### 1f. A brightness/darkness test DOES exist in the same file — but for teeth, not objects (READ FIRST-HAND)

`_build_upper_teeth_keep_mask()`, `app/processors/face_masks.py` lines 1068–1120. Load-bearing lines:

```python
        inner_swap = (labels_swap == 11).float()
        if inner_swap.sum() < 16:
            return None
        ...
        # Detect bright teeth core in top 35 % of inner-mouth.
        top_limit = y_min + int(max(2, mouth_h * 0.35))
        top_band = (y_grid <= top_limit).expand(H, labels_swap.shape[1])
        bright_map = swap_restorecalc.float().div(255.0).mean(dim=0)
        keep_core = ((inner_swap > 0.5) & top_band & (bright_map >= 0.50)).float()
        if keep_core.sum() == 0:
            return None
        widest_row = int(keep_core.sum(dim=1).argmax().item())
        gap_fill = ((inner_swap > 0.5) & (y_grid < widest_row).expand_as(inner_swap)).float()
        keep = torch.maximum(keep_core, gap_fill)
        keep = F.max_pool2d(keep.unsqueeze(0).unsqueeze(0), kernel_size=(5, 1), stride=1, padding=(2, 0))...
        keep = torch.minimum(keep, inner_swap)
```

Exact numbers worth stealing: **minimum area guard `inner_swap.sum() < 16` pixels**; **top 35 % of
the inner-mouth bounding box**; **brightness threshold 0.50 on the mean of the RGB channels in
[0,1]**; vertical-only dilation with a `(5,1)` max-pool (±2 rows); final `minimum()` clip back to
the parser class so it can never bleed outside. Exposed as `AutoMouthExcludeUpperTeethToggle`
(default `False`).

Separately, `RestoreTongueToggle` (`face_masks.py` ~475–530) has width and depth gates on the
tongue candidate — the in-code comments read `"Narrow enough to be a standard tongue"` and
`'"Deep Override": So deep it physically must be a tongue, ignoring width limits'` — i.e. there IS a
geometric plausibility test in this codebase, but it is applied to tongue restoration, not to the
XSeg mouth protection.

#### 1g. Upstream VisoMaster (GPL-3.0, v0.1.x, Mar 2025) does NOT have any of this (READ FIRST-HAND)

`grep -rn -i "tongue"` over `visomaster/VisoMaster @ 18b5398` returns exactly one hit, a UI help
string. There is no `XSegExcludeInnerMouthToggle`, no `OccluderTonguePriorityToggle`, no
`mouth_action_detector.py`, no `mouth_openness.py`. **All the mouth work is in the Fusion fork.**

#### 1h. Deep-Live-Cam `create_lower_mouth_mask` / `apply_mouth_area` (READ FIRST-HAND) — **AGPL-3.0, algorithm only**

`modules/processors/frame/face_swapper.py` lines 1357–1486 and 1548–1640. It is a pure landmark
polygon with **no occluder interaction and no object guard whatsoever**, but note the direction:
`mouth_cutout = frame[min_y:max_y, min_x:max_x].copy()` is taken from the **original** frame and
pasted back over the swap. So an object at the mouth is preserved by construction — the feature can
never paint over a cup, because it never paints anything synthetic there.

Exact algorithm:
- Landmarks: insightface `landmark_2d_106`, indices `list(range(52, 64))` (12 points, the outer lip
  outline). The in-code comment is itself a bug-history document worth reading:
  `"This is the last shipped, known-good landmark set; range(52,72) (the regression) added the inner-lip
  points and made the path self-intersect"`.
- Expansion from a 0–100 slider: `s = mouth_mask_size / 100.0`;
  `expansion_factor = 1.0 + s * 2.0` (1.0×→3.0×); `chin_bias = 1.0 + s * 2.0`; points **below** the
  centroid get `expansion_factor * chin_bias` in y, points above get `expansion_factor`.
- `padding_ratio = 0.1` of the bbox, applied after the min/max.
- Mask blur kernel default **15**, forced odd.
- Feather in `apply_mouth_area`: `feather_amount = max(1, min(30, min(box_width, box_height) // 8))`,
  `kernel_size = 2 * feather_amount + 1`, Gaussian with sigma 0.

#### 1i. Rope (READ FIRST-HAND) — nothing usable, and **no licence**

`rope/VideoManager.py:2160-2190` `apply_face_parser(img, FaceAmount, MouthAmount)`: the mouth is
just parser class `[11]` with `int(-MouthAmount)` iterations of dilation/erosion. No object guard,
no occluder interaction, no polygon. The repo contains **no LICENSE file and no licence statement in
its README** — treat it as all-rights-reserved; do not copy, and prefer not to study it line-by-line
for a commercial product.

#### 1j. The Mouth Action Detector and its hysteresis (READ FIRST-HAND) — full numbers

Two separate things in VisoMaster-Fusion, and the brief conflated them.

**(i) What is measured.** `app/processors/mouth_action_detector.py` (187 lines). It is **not** a
landmark ratio — it is a **TensorFlow frozen-graph object detector**:

```python
_MODEL_DIR = os.path.join(_PROJECT_ROOT, "model_assets", "mouth_action_detector")
_MODEL_PATH = os.path.join(_MODEL_DIR, "model.pb")
# Label index for the mouth action class of interest ("oral" in the source labels)
_TRIGGER_LABEL_INDEX: int = 1
# Detection input size expected by the model (width, height)
_DETECTION_INPUT_SIZE: tuple[int, int] = (320, 320)
```
Tensors: `image_tensor:0` → `detected_boxes:0`, `detected_scores:0`, `detected_classes:0`.
`score()` returns the highest confidence for label index 1, or 0.0.

The crop fed to it (`frame_worker_pipeline.py:1457-1540`) is the face bbox at **2× scale**:
`half_w, half_h = x2 - x1, y2 - y1` then `crop = frame[cy-half_h : cy+half_h, cx-half_w : cx+half_w]`,
clamped to the frame. `raw_score if raw_score > 0.0 else None` — a zero score is reported as *no
detection*, which is what drives the occlusion grace period.

**(ii) The landmark ratios also exist, as library functions** — `app/processors/mouth_openness.py`:
```python
MIN_MOUTH_SPAN_PX: float = 4.0        # lowered from 8.0
def compute_lip_open_ratio_203(kps):   # vertical kps[90]↔kps[102] / horizontal kps[48]↔kps[66]
def compute_lip_open_ratio_68(kps):    # vertical kps[62]↔kps[66]  / horizontal kps[48]↔kps[54]
```
Both return `vert / (span + 1e-6)`, and `None` when `span < MIN_MOUTH_SPAN_PX`.
(These are the same pairs as `faceutil.calc_lip_close_ratio`.)

**(iii) The hysteresis state machine** — `MouthOpennessState.update()`, `mouth_openness.py:53-150`.
Docstring states the rules verbatim:
```
      1. ratio >= threshold AND not yet active → activate immediately (no cold-start ramp)
      2. ratio is None → stay in current state; increment occlusion counter; after
         OCCLUSION_TIMEOUT_FRAMES decay EMA until it drops below the deactivate threshold
      3. ratio >= threshold (already active) → keep active; update EMA normally
      4. ratio < deactivate_threshold (= threshold * 0.75) → deactivate  (hysteresis band)
```
Load-bearing code:
```python
        deactivate_threshold = threshold * 0.75
        ...
                if self.active:
                    self.none_streak += 1
                    if self.none_streak > OCCLUSION_TIMEOUT_FRAMES:
                        # Slow EMA decay so the feature fades out instead of snapping off
                        self.ema *= 0.92
                        if self.ema < deactivate_threshold:
                            self.active = False
                            self.none_streak = 0
        ...
            if not self.active and ratio >= threshold:
                self.ema = ratio
                self.active = True
                return True, self.ema
            self.ema = alpha * ratio + (1.0 - alpha) * self.ema
            if not self.active and self.ema >= threshold:
                self.active = True
            elif self.active and self.ema < deactivate_threshold:
                self.active = False
```

**Every number, in one place:**

| Quantity | Value | Where |
|---|---|---|
| Activation threshold | **0.50** (slider range 0.01–0.99) | `AutoMouthOpenThresholdDecimalSlider`, `common_layout_data.py:935-946` |
| Deactivate threshold | **threshold × 0.75** = 0.375 at default | `mouth_openness.py` (hard-coded, not a slider) |
| EMA alpha | **0.40** (slider range 0.05–1.00, step 0.05) | `AutoMouthEMAAlphaDecimalSlider`, `common_layout_data.py:954-965` |
| EMA alpha fallback in code | 0.65 | `params.get("AutoMouthEMAAlphaDecimalSlider", 0.65)`, `frame_worker_pipeline.py:1562` — **inconsistent with the 0.40 UI default; flagging as a discrepancy in the source, not a judgement about which is right** |
| Dwell / grace period | **45 frames** (~1.5 s @ 30 fps) of *no detection* before decay starts | `OCCLUSION_TIMEOUT_FRAMES`, `mouth_openness.py:14` |
| Decay per frame after that | **×0.92** | `mouth_openness.py` |
| Min mouth span to trust ratio | **4.0 px** | `MIN_MOUTH_SPAN_PX` |
| Post-activation strength ramp | `_ramp_range = max(threshold * 0.5, 0.04)`; `_proportion = clip((ema - threshold) / _ramp_range, 0, 1)`; skip entirely if `strength < 0.01` | `frame_worker_pipeline.py:1593-1607` |
| Single-frame (paused preview) mode | None-ratios do **not** accrue the occlusion penalty | `single_frame_mode` kwarg |

There is a unit-test file for this: `tests/unit/processors/test_mouth_openness.py` — useful as a
specification if we re-implement.

**Note on the dwell direction.** The hysteresis is *asymmetric in a specific way*: activation is
instantaneous on the very first qualifying frame (`"activate immediately (no cold-start ramp)"`),
and only de-activation is damped. For our use case that is the wrong way round — we want the
*protection* to be slow to turn on, not slow to turn off.

### Inferences

- The reason VisoMaster-Fusion gets away with 1a/1b is that it is a manual, default-off toggle in a
  desktop GUI where the operator sees the preview and turns it off for the shots with a cup in them.
  That is not available to an automatic pipeline.
- The three mechanisms in 1d, 1e and 1f together suggest the shape of a fix for our pipeline, and
  none of them needs a 512×512 parser:
  1. **Connectivity/topology (1e)** — is the "occluded" blob a *hole strictly inside the face hull*
     (object) or a *bite out of the outline* (open mouth at the lip line)? An open mouth cut by the
     occluder is typically contiguous with the inner-lip region and roughly lip-shaped; a cup or a
     second face is a hull-internal blob that *extends past* the lip polygon. `findContours` +
     `convexHull` + `MORPH_OPEN(ELLIPSE,5×5)` on the existing 256×256 XSeg/occluder output is the
     cheap test.
  2. **Containment/area (1f)** — require the protected region to be ≥ some minimum (16 px in their
     teeth code) AND to lie substantially *inside* the lip polygon. The failure case in the brief
     (cup, ice cream, another face) is precisely a blob whose support **leaks outside** the inner-lip
     polygon; an open mouth's does not. An "overflow fraction" test — `area(occluded ∩ ¬lip_polygon
     ∩ face_hull) / area(occluded ∩ lip_polygon)` — is computable from masks we already have.
  3. **Polarity (1d)** — when in doubt, prefer the Tongue-Priority polarity (re-assert the hole,
     keep the original pixels). Keeping an original open mouth unswapped is a mild artefact; painting
     a face over an ice cream is a catastrophic one. The asymmetry argues for failing closed.
- Deep-Live-Cam's design (1h) is the degenerate safe case: if the mouth region is always *restored
  from the original*, no object can ever be painted over. Worth considering as the fallback branch
  when the object test is uncertain.

### Gaps

- **No implementation found anywhere that separates "empty open mouth" from "solid object at the
  mouth" using the occluder's score.** The brief's observation (0.05 vs 0.00) is correct that
  certainty alone cannot do it, and no repo examined attempts it. The only discriminators found in
  shipped code are geometric (hull topology, area, vertical banding) and photometric (brightness
  ≥ 0.50 for teeth).
- `gortk/VisoMaster-Lite` (GPL-3.0, pushed 2026-12-25, described as a fork *of* Fusion) and
  `gortk/Visomaster-Lite-Extensions-Repo` were identified via the GitHub search API but **not
  cloned or read** — budget. If anyone has improved on 1a/1b it would most likely be there.
- `VisoMasterFusion/VisoMaster-Fusion` has a `dev` branch (`3548afcdd830...`) and a
  `test-custom-kernels` branch that were **not** examined; `main` was. The repo's `pushed_at` was
  2026-12-25 while `main`'s HEAD is 2026-10-04, so there is newer work on `dev` that this note does
  not cover.
- I did **not** locate a VisoMaster "v2.0.0" release that matches the brief's description. The
  upstream repo's last commit is March 2025 and the Fusion fork is on its own `version.json` scheme
  (`3.12.3`). The features described in the brief as "VisoMaster v2.0.0" all live in the Fusion fork.
  Treat the "v2.0.0" attribution as unverified.

---

## Priority 2 — damping a per-frame-varying face-restorer strength

### Takeaway

**There is no temporal damping. None.** VisoMaster-Fusion's "Auto Restore" recomputes the blend from
scratch every frame by a 7-step binary search, with no EMA, no rate limit, and no memory of the
previous frame's alpha. The "Sharpness Mask → Mask Adjust" slider the brief asks about is a
**spatial** per-pixel modulation, not a temporal damper. The only things that incidentally reduce
frame-to-frame jitter are the binary search's early-exit tolerance and its coarse quantisation.

### Cited Findings

All from `app/processors/workers/frame_worker_pipeline.py`, `face_restorer_auto()` lines 3792–3925
(READ FIRST-HAND).

**How sharpness is measured** — `sharpness_score()`, lines 3933–4001. Three metrics on the image
scaled to [0,1]:
```python
        image = image / 255.0
        gray = image.mean(dim=0, keepdim=True).unsqueeze(0)
        L = F.conv2d(gray, self.kernel_lap, padding=1).squeeze()
        ...
        var_lap = (mean_L2 - mean_L.pow(2)).clamp(min=0.0)
        Gx = F.conv2d(gray, self.kernel_sobel_x, padding=1).squeeze()
        Gy = F.conv2d(gray, self.kernel_sobel_y, padding=1).squeeze()
        G = (Gx.pow(2) + Gy.pow(2)).sqrt()
        strong = (G > tenengrad_thresh).float().sum()
        ttengrad = strong / total
        combined = comb_weight * var_lap + (1 - comb_weight) * ttengrad
```
Defaults: `tenengrad_thresh = 0.05`, `comb_weight = 0.5`. So **combined = 0.5 × variance-of-Laplacian
+ 0.5 × (fraction of pixels whose Sobel magnitude exceeds 0.05)**. 3×3 Laplacian and Sobel kernels,
pre-allocated once (`kernel_lap`, `kernel_sobel_x`, `kernel_sobel_y`).

**How the blend is derived** — a binary search on alpha to make the composite's sharpness *match the
original's*:
```python
        scores_original = self.sharpness_score(original_face_512)
        score_new_original = (
            scores_original["combined"].item() * 100 + adjust_sharpness / 10.0
        )
        alpha = 1.0
        max_iterations = 7
        alpha_min, alpha_max = 0.0, 1.0
        tolerance = 0.5
        min_alpha_change = 0.05
        ...
        while iteration < max_iterations:
            swap2 = swap * alpha + swap_original * (1 - alpha)
            scores_swap = self.sharpness_score(swap2_masked)
            score_new_swap = scores_swap["combined"].item() * 100
            sharpness_diff = score_new_swap - score_new_original
            if abs(sharpness_diff) < tolerance:
                break
            if sharpness_diff < 0:
                alpha_min = alpha; alpha = (alpha + alpha_max) / 2.0
            else:
                alpha_max = alpha; alpha = (alpha + alpha_min) / 2.0
```
with the early exits
```python
            if abs(prev_alpha - alpha) < min_alpha_change:
                prev_alpha = (prev_alpha + alpha) / 2.0
                if abs(prev_alpha) <= 0.05:
                    prev_alpha = 0.0
                break
```
and a blur fallback when the restorer is *still* too sharp at alpha < 0.07: it sweeps Gaussian blur
strength `bs` over `range(0, 11)` on `swap_original`, kernel `2*bs+1`, sigma `max(bs, 1e-6)`, and
takes the first `bs` where the blurred original drops below the target.

**Exact numbers:** `max_iterations = 7`; `alpha` search bracket `[0.0, 1.0]` starting at 1.0;
`tolerance = 0.5` (on the ×100 combined score); `min_alpha_change = 0.05`; alpha snapped to 0 below
0.05; blur-fallback trigger `alpha < 0.07`; `max_blur_strength = 10`. The user's "Adjust Sharpness"
slider is **−60…+60, default 0**, and enters as `adjust_sharpness / 10.0` added to the ×100 baseline
— i.e. a ±6.0 offset on a score whose matching tolerance is 0.5
(`FaceRestorerAutoSharpAdjustSlider`, `common_layout_data.py:77-88`).

**The "Mask Adjust" slider is spatial.** `FaceRestorerAutoSharpMaskAdjustDecimalSlider`:
`min 0.00, max 1.00, default 1.00, step 0.05`, help text `"Adjust Min/Max Blend value change from
base auto Blend value"` (`common_layout_data.py:97-109`). It arrives as `alpha_map_strength`:
```python
            s_map = self.sharpness_map(swap_final, mask=swap_mask,
                                       tenengrad_thresh=0.05, comb_weight=0.5,
                                       smooth_kernel=alpha_map_blur ...)
            mu = (s_map * m).sum() / denom          # mean sharpness inside the mask
            dev = (s_map - mu).clamp(-1.0, 1.0)
            alpha_map = prev_alpha * (1.0 + alpha_map_strength * dev)
            alpha_map = alpha_map.clamp(0.0, 1.0)
            alpha_map = alpha_map * m + prev_alpha * (1.0 - m)
```
So: `alpha(x,y) = clip( alpha_scalar · (1 + strength · clip(sharpness(x,y) − mean_sharpness, −1, 1)), 0, 1 )`,
reverting to the scalar outside the face mask. `alpha_map_blur` is hard-coded to **2** at the call
site (`frame_worker_pipeline.py:2558: automaskblur = 2`), and `sharpness_map` then forces it odd and
≥ 3, so effectively a 3×3 Gaussian with sigma `max(1, k//2)`. `sharpness_map` normalises each of the
Laplacian-abs and gradient channels by the **5th and 95th percentiles inside the mask**
(`torch.quantile(sel, 0.05)` / `0.95`), falling back to the whole image when fewer than 16 masked
pixels.

**Grep evidence for the absence of temporal damping:** no `prev_alpha` is carried between frames —
`prev_alpha` is a local initialised to `alpha = 1.0` at the top of every call; `face_restorer_auto`
takes the UI blend as an argument and the docstring parameter list says `alpha, # initial scalar
alpha (ignored; we binary search below)`. There is no per-face restorer-alpha state anywhere
(`_color_stats_ema` exists for colour transfer, but nothing equivalent for the restorer).

### Inferences

- Frame-to-frame alpha variation is bounded only incidentally: with `tolerance = 0.5` the search
  stops as soon as the composite is within 0.5 of the target, and `min_alpha_change = 0.05` stops it
  bisecting below a 0.05 step, so the alpha is effectively quantised to a grid of roughly 1/16 ≈
  0.0625 at 7 iterations (2⁻⁷ = 0.0078 in principle, but the two early exits usually fire first).
  That is quantisation, not damping — the alpha can still jump a full bisection step between frames
  if the content changes slightly.
- If we want damping, we have to add it: the obvious minimal change is to keep `prev_alpha` per
  track and apply `alpha_t = β·alpha_raw + (1−β)·alpha_{t−1}` plus a per-frame rate clamp. There is
  no reference implementation to copy, so the constants would be ours to choose. The nearest
  precedent in any repo read is roop-ultimate's `AdaptiveLandmarkSmoother`
  (`BETA_SLOW = 0.35`, `BETA_FAST = 0.90`, velocity threshold 0.02 of face size, band 0.01) applied
  to landmarks — a two-regime EMA with a velocity-driven switch.

### Gaps

- The brief's parenthetical "(0.00-1.00, default 1.00)" for Mask Adjust is **confirmed exactly**, but
  the accompanying description — "narrow the adjustment range for subtler automatic variation" —
  describes it as if it damped *temporal* variation. In the code it narrows the *spatial* deviation
  around the frame's own mean. Whatever source said otherwise is wrong, or is describing a different
  build. I found no release note or doc file in the repo that uses that wording
  (`fusion/docs/` contains only `alphaface.md`, `lsfg_preview.md`, `macos.md`, `quickstart.md`,
  `user_manual.md`).
- CPU cost not measured. `face_restorer_auto` calls `sharpness_score` up to **8 times** per face per
  pass (1 baseline + up to 7 search steps), each being three 3×3 convolutions over 512×512, plus up
  to 11 more in the blur fallback, plus a `sharpness_map` with two `torch.quantile` calls if the mask
  is on. On 2 vCPU that is very likely outside a 0.1–0.3 s budget — flagging it, but I did not
  benchmark it.

---

## Priority 3 — ready-made pieces for the other open items

### 3a. Track-level identity binding with a best-vs-second-best MARGIN rule

#### Takeaway

**Found, shipped, and documented in unusual depth — but in `rishabh4496/roop-ultimate`, which is
AGPL-3.0. Algorithm only; the code must not be copied.** It has exactly the margin rule described in
the brief (`_TRACK_VETO_MARGIN = 0.15`), plus a separate assignment margin
(`_TRACK_ASSIGN_MARGIN = 0.15`), plus a hysteresis state machine for creating and breaking bindings
(`identity_lock.py`). **VisoMaster-Fusion's "Swap Input Face only once" / SwapOnlyBestMatch is NOT
this** — it is a plain argmax with an absolute threshold and no margin.

#### Cited Findings — VisoMaster-Fusion's SwapOnlyBestMatch (GPL-3.0) (READ FIRST-HAND)

`"SwapOnlyBestMatchEnableToggle"`, `app/ui/widgets/settings_layout_data.py:342-347`:
`label: "Swap Input Face only once"`, `default: False`,
`help: "only swap highest face match per face (not every match above treshold)"`.

The matcher, `app/helpers/miscellaneous.py:426-459`:
```python
        sim = function_worker.findCosineDistance(detected_embedding, target_embedding)
        if sim >= current_params_pd["SimilarityThresholdSlider"] and sim > highest_sim:
            highest_sim = sim
            best_target = target_face
            best_params_pd = current_params_pd
```
`SimilarityThresholdSlider`: **min 1, max 100, default 60** (`swapper_layout_data.py:147-155`).
The "only once" branch (`frame_worker_standard.py:389-432`) iterates target faces and, for each,
picks the single detected face with the highest score ≥ threshold — i.e. a greedy 1:1 argmax.
**No second-best comparison, no margin, no persistent binding.**

There IS a temporal escape hatch: `is_sequentially_tracked` forces the threshold to 0.0
(`frame_worker.py:600-608`, `"FW-ARCH-FIX: Trust the Sequential Detector / If the face was already
rescued temporally, we bypass the UI threshold"`), and ByteTrack-based tracking is available
(`FaceTrackingEnableToggle`, default `False`; `ByteTrackTrackThreshSlider` default **40**/100,
`ByteTrackMatchThreshSlider` default **80**/100 IoU, `ByteTrackTrackBufferSlider` default **30**
frames; `settings_layout_data.py:602-650`). Track-level score smoothing exists:
`self.lambda_s = 0.3` (`face_detectors.py:93`) applied as
`cum_score = lambda_s * t.score + (1 - lambda_s) * prev_score` (`face_detectors.py:671-676`) — but
this smooths the *detection* score for UI stability, not the identity decision.

#### Cited Findings — roop-ultimate's margin rules (AGPL-3.0 — **ALGORITHM ONLY, DO NOT COPY**) (READ FIRST-HAND)

All constants live in `app/roop/procmgr_runtime.py` and are env-overridable:

| Constant | Default | Env var | Meaning (from the in-code comment) |
|---|---|---|---|
| `_TRACK_VETO_MARGIN` | **0.15** | `ROOP_TRACK_VETO_MARGIN` | `"Reject when a DIFFERENT selected person explains the face this much better."` |
| `_TRACK_VETO_DIST` | **0.85** | `ROOP_TRACK_VETO` | Absolute veto; multi-person only |
| `_TRACK_VETO_SINGLE` | **0** (off) | `ROOP_TRACK_VETO_SINGLE` | Absolute veto for the lone-subject case; off by default, suggested ~1.0 |
| `_TRACK_EMB_MAX` | **0.7** | `ROOP_TRACK_EMB_MAX` | Appearance gate for track association |
| `_TRACK_ASSIGN_MARGIN` | **0.15** | `ROOP_TRACK_ASSIGN_MARGIN` | A person's first (closest) accepted track sets an anchor; later tracks must land within this of it |
| `_TRACK_INHERIT_MAX` | **0.6** | `ROOP_TRACK_INHERIT_MAX` | Absolute bar for a refused track inheriting a binding |
| `_TRACK_INHERIT_GAIN` | **0.15** | `ROOP_TRACK_INHERIT_GAIN` | Track-vs-photo gain required to inherit |
| `_TRACK_INHERIT_MARGIN` | **0.25** | `ROOP_TRACK_INHERIT_MARGIN` | Between-person track-to-track margin; requires ≥2 selected people |

Distances are **scipy cosine distance on the range 0..2** (not similarity).

**The exact comparison**, `app/roop/ProcessMgr.py:5205-5208`:
```python
                            elif (d_own is not None and d_other is not None
                                    and d_other + _ada.scale(_TRACK_VETO_MARGIN, threshold) < d_own):
                                veto = f'another person fits better ({d_other:.2f} vs {d_own:.2f})'
                                veto_kind = VETO_OTHER_FITS
```
where `d_own = _dist_to_source(face, src_index)` and
`d_other = min(_dist_to_source(face, r2) for r2 in rank_to_tis if r2 != src_index)`.
So: **veto iff `d_second_best + 0.15 < d_assigned`.**

**Withholding, not reassignment.** The comment block at `ProcessMgr.py:5118-5130` states the design:
`"A rejected face falls through to per-frame matching below, which is threshold-gated and strictly
1:1 — so it either gets its OWN person's source or stays unswapped. The gate is deliberately looser
than the match threshold: it is a veto on clear mismatches, not a re-selection, so a blurred/turned
frame of the right person still swaps."` There is an audit bucket `AUDIT_WITHHELD`.

**Bypass conditions (what disables the veto):** `src_index in claimed_sources_in_frame` (one source
per face per frame); `dirty or carried or (frozen and exact is not None)` (contaminated/shared crops
— `"on a shared crop it reliably says the person is whoever they are leaning into. Left in, it
vetoes both faces of a couple on the frames they touch"`); a user pin
(`tid in self._pinned_tracks`); and `single_person` for the absolute test.

**The measured separation that justifies the numbers** (`procmgr_runtime.py:780-785`) — this is the
most valuable paragraph in the whole repo for our purposes:
```
#   same person, different shot     0.11 - 0.68     (track to track)
#   different people                0.85 - 1.08
#   the same tracks against the PHOTO   0.17 - 1.05  — straddling the 0.60 gate
```
and at line 219: `"Same-person frames measured up to ~0.66 on a hard clip while different people sat
at ~0.93-1.07, so 0.85 separates them."` `"The smallest correct margin (this person's nearest track
versus the nearest track of anyone else) was 0.32; 0.25 sits under that."`

**How a binding is created and broken** — `app/roop/identity_lock.py` (399 lines), `TrackLock`:
```python
@dataclass(frozen=True)
class LockConfig:
    margin: float = 0.08        # extra cosine-distance advantage a challenger needs, beyond the veto's own
    hold: int = 3               # a challenge burst of up to this many frames is absorbed; the veto lands on the next
    settle: int = 3             # unchallenged frames before an identity counts as established
    release: int = 2            # unchallenged frames to leave the CHALLENGED phase
    traj_iou: float = 0.45      # IoU with the predicted box above which the body is "the same one"
    traj_bonus: float = 0.10    # extra margin an incumbent on a continuous trajectory is owed
    max_gap: int = 6            # a jump of more than this many frames (or backwards) resets the track
    max_defend: int = 12        # ceiling: no run of vetoes is defended longer than this, whatever the bar says

NEW, SETTLED, CHALLENGED = "new", "settled", "challenged"
```
The update rule (`identity_lock.py:134-194`):
```python
        counts = bool(instant_veto) and float(excess) >= cfg.margin + (cfg.traj_bonus if continuous else 0.0)
        st.veto_run = st.veto_run + 1 if instant_veto else 0
        ...
        if st.phase == NEW and st.clean_run >= cfg.settle:
            st.phase = SETTLED
        elif st.phase == SETTLED and (st.challenge_run > cfg.hold or st.veto_run > cfg.max_defend):
            st.phase = CHALLENGED
        elif st.phase == CHALLENGED and st.clean_run >= cfg.release:
            st.phase = SETTLED
```
`excess` is `(d_own - d_other) - veto_margin` for the relative test, `d_own - gate` for the absolute
one, never negative (`ProcessMgr.py:5230-5231`). So a challenger must beat the incumbent by
**0.15 (veto) + 0.08 (lock margin) + 0.10 (trajectory bonus, when IoU with the predicted box ≥ 0.45)
= up to 0.33 cosine distance**, sustained for **more than 3 consecutive frames**, before a settled
binding breaks. A `max_defend = 12` ceiling prevents the lock from turning "delay" into "forbid".

**Frames that may not vote at all** (`identity_lock.py:62-78`):
```python
MAX_OVERLAP = 0.05          # share of the face that lies inside another one
MIN_ANCHORS = 0.70          # share of the tracked points that is visible
MIN_BLUR_RATIO = 0.60       # sharpness against this face's usual one
MAX_YAW = 55.0              # degrees
def verification_frozen(overlap, anchors, blur, yaw):
    """Is this frame's embedding a reading of the cover, the blur or the profile instead of the person?"""
```
**This is directly relevant to Priority 1 too**: it is a shipped precedent for "an occluded frame
neither verifies nor vetoes", with concrete thresholds.

**Ordering discipline:** state is per-worker (`LockBank`) and `"any non-monotonic or gappy frame
sequence RESETS a track's state to 'new'"` — because `read_frames_thread` dispatches frames
round-robin (`_thr = num_frame % num_threads`), so no worker sees adjacent frames under the default
dispatch. Worth noting if our pipeline is multi-threaded.

#### Inferences

- The roop-ultimate numbers are empirically grounded on real clips and the comments say which clip
  and which fixture. For our purposes the transferable facts are: **(i) a margin of ~0.15 in
  0..2 cosine-distance space is what separated "ambiguous" from "decided" on real footage; (ii) the
  same-person/different-person distributions overlap badly against a *photo* reference and separate
  cleanly against a *track mean* reference** — which argues for building a running track-mean
  embedding rather than comparing every frame to the enrolment photo.
- The "withhold, don't reassign" rule is the right failure mode for us as well, and costs nothing to
  implement.

#### Gaps

- `app/roop/temporal_smoother.py` references `roop/one_euro.py` `KpsStabilizer`/`MaskStabilizer` and
  `roop/occlusion_mask.py` flow-warping — I read the docstrings but not the implementations.
- roop-ultimate is a large, idiosyncratic single-maintainer repo (`"Independent project, AGPL-3.0.
  Public source, no support."`). I verified the constants and the use site, but have not verified
  that the identity lock is **on by default** — the docstring says `"Off by default; preview has no
  frame order."`

---

### 3b. Re-registering the previous swapped crop by `M_t · M_{t-1}^{-1}` and blending it

#### Takeaway

**Nobody has shipped the affine-re-registration version, and one project tried a close variant and
rejected it with a written reason.** What *has* shipped is the simpler thing — temporally blending
the previous **aligned** crop with no motion compensation at all (roop-ultimate's
`EnhancerStabilizer`, AGPL-3.0) — plus a *flow*-warped high-frequency-only variant. The relevant
finding is the negative one.

#### Cited Findings (READ FIRST-HAND)

`app/roop/one_euro.py:534-574`, `class EnhancerStabilizer` docstring:

> `"Reduces per-frame enhancer texture flicker (GFPGAN/GPEN/Codeformer shimmer) by temporally
> blending the *aligned* enhanced crop with a motion-adaptive blend factor (One Euro logic, but the
> speed is a single scalar — head motion — applied uniformly to the whole crop, NOT per-pixel: a
> per-pixel derivative would treat the flicker itself as 'motion' and refuse to smooth it)."`

**The explicit rejection of warping the history** (same docstring, lines 570–573):

> `"Warping the history instead was tried and rejected: one global shift lined up the hair and moved
> the face further off, and DIS flow returned ~15 px of noise on flat skin. Texture shimmer during
> motion is left to the flow-gated HF texture stabiliser."`

**Blend weight and parameters** (`one_euro.py:576-612`):
```python
    def __init__(self, strength=0.5, max_missing=8, match_scale=0.6, motion_beta=8.0,
                 release_floor=0.01, release_knee=0.02, release_sigma=1.5, release_size=64,
                 shift_size=256, shift_floor_px=0.3, shift_beta=0.4, stats=None,
                 freq_split=False):
        self.strength = float(min(max(strength, 0.0), 1.0))
        # strength 0 → light (base_cutoff 0.42), strength 1 → heavy (0.02)
        self.base_cutoff = 0.4 * (1.0 - self.strength) + 0.02
```
So the blend factor is a One-Euro alpha with `cutoff = base_cutoff + motion_beta·speed`, where
`base_cutoff` ranges 0.42 (light) to 0.02 (heavy) and `motion_beta = 8.0`. The speed term is the kps
**centroid** step, and the docstring records that this failed on a head turning in place
(`"a third of each output face was the face from three frames earlier, which showed as a second nose
edge and a smeared lip line"`), so two corrections were added:
- **Per-region release**: compare current crop against history at a coarse scale (`release_size = 64`
  px, Gaussian `release_sigma = 1.5`); where the difference exceeds `release_floor = 0.01` of full
  scale, the blend factor ramps toward 1 over `release_knee = 0.02`, **per region**.
- **Crop-wobble backoff**: sub-pixel **phase correlation** between consecutive input crops at
  `shift_size = 256` grey (`"0.02 px on shimmer-only frames, within 10% on a real 1.5 px shift"`);
  above `shift_floor_px = 0.3` it raises the cutoff by `shift_beta = 0.4` per crop pixel. Measured
  drift that motivated it: `"the aligned crop drifts ~1.4 px a frame (median, s7 at |yaw| 75+;
  0.6 px frontal)"` while the centroid reads "still".

**The contiguity guard — the most important practical caveat** (`temporal_smoother.py:54-68`):
> `"ProcessMgr.read_frames_thread dispatches frames strict round-robin (_thr = num_frame %
> num_threads), so at N workers NO worker sees two adjacent frames. Every 'previous frame' here is
> therefore checked to be frame_index - 1 for that track before it is used. Without that check a
> 'temporal' filter blends content from up to N frames away and calls it anti-flicker — the trap
> that made UltraMax's anchor cache warp a face from 0.67 s away over the current one."`

A crop-aware forward/backward flow-confidence reference implementation does exist —
`app/roop/engine3d/flow_confidence.py`, which carries `crop_prev` / `crop_cur` 3×3 homographies and
composes `np.linalg.inv(A_prev)` to measure consistency **in full-frame pixels** so that
`"different crop transforms cannot masquerade as motion"`. **It is dead code**: `grep -rn
"flow_confidence"` over `app/roop` returns no callers outside the module itself. Same for
`app/roop/engine3d/blender_temporal.py`, whose own docstring says
`"This module is an isolated numerical reference."` (it implements a One-Euro filter over SO(3)/track
state: `min_cutoff = 1.0, beta = 0.0, derivative_cutoff = 1.0, max_cutoff = 30.0`).

Nothing comparable exists in VisoMaster-Fusion, Deep-Live-Cam, FaceFusion or Rope:
`grep -rniE "prev_crop|previous_crop|prev_result|last_swap|prev_swapped|temporal_blend|motion_compensat"`
across all five trees returns only roop-ultimate hits and unrelated names.

#### Inferences

- The rejection reason is specific and should be taken seriously before we build this: a **single
  global transform** (which `M_t · M_{t-1}^{-1}` is) aligns the dominant structure — in their case
  the hair — and *increases* misregistration on the face, because the face and the head outline do
  not move with the same affine. An affine derived from the 5-point alignment is a better transform
  than their "one global shift" (it is the actual crop transform, not a phase correlation), so the
  objection is not fatal, but their measurement that the **aligned crop itself drifts ~1.4 px/frame
  at |yaw| > 75°** means `M_t · M_{t-1}^{-1}` would carry that drift straight into the blend.
- Their working compromise is instructive: blend heavily when the crop is demonstrably still
  (phase-correlation shift < 0.3 px), back off per-region where coarse-scale structure has changed
  (> 0.01 of full scale), and leave motion-time shimmer to a flow-gated high-frequency-only path.

#### Gaps

- I did not read the body of `EnhancerStabilizer.apply()` or
  `FrequencySplitEnhancerStabiliser.update_numpy()`, only the constructor and docstring; the exact
  alpha arithmetic (`_alpha(1.0, base_cutoff)`, `w = (1 - a) / (1 - fs.alpha)`) is quoted from the
  `_freq_blend` helper but the main path is unverified.
- No measurement anywhere of how much frame-to-frame variation the **swapper network itself**
  contributes versus the restorer. All the shipped work targets the restorer's texture hallucination.

---

### 3c. Combining several face masks by per-pixel minimum plus a soft threshold

#### Takeaway

**Confirmed exactly, verbatim, in FaceFusion — but the repo's licence is `OpenRAIL-AS`, a
use-restricted licence whose body is not even present in the repository.** Treat as
algorithm-only. The algorithm is three lines and trivially re-implementable; it is also arguably not
copyrightable expression, but the safe course is to re-derive it.

#### Cited Findings (READ FIRST-HAND)

`facefusion/face_masker.py:203-223`, `create_occlusion_mask()`:
```python
	if state_manager.get_item('face_occluder_model') == 'many':
		model_names = [ 'xseg_1', 'xseg_2', 'xseg_3' ]
	else:
		model_names = [ state_manager.get_item('face_occluder_model') ]

	for model_name in model_names:
		model_size = create_static_model_set('full').get(model_name).get('size')
		prepare_vision_frame = cv2.resize(crop_vision_frame, model_size)
		prepare_vision_frame = numpy.expand_dims(prepare_vision_frame, axis = 0).astype(numpy.float32) / 255.0
		...
		temp_mask = temp_mask.transpose(0, 1, 2).clip(0, 1).astype(numpy.float32)
		temp_mask = cv2.resize(temp_mask, crop_vision_frame.shape[:2][::-1])
		temp_masks.append(temp_mask)

	occlusion_mask = numpy.minimum.reduce(temp_masks)
	occlusion_mask = (cv2.GaussianBlur(occlusion_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5) * 2
```
The identical post-processing line appears three times — also at line 237 in `create_area_mask()`
and line 253 in `create_region_mask()`:
```python
	area_mask   = (cv2.GaussianBlur(area_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5) * 2
	region_mask = (cv2.GaussianBlur(region_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5) * 2
```
`cv2.GaussianBlur(..., (0, 0), 5)` = kernel size derived from **sigma = 5**. The
`.clip(0.5,1) → −0.5 → ×2` step discards the lower half of the ramp and rescales, i.e. **a soft
threshold at 0.5 that keeps only the inner half of the feather** — it makes the mask shrink slightly
and the edge twice as steep.

**Where it sits in the pipeline** — `facefusion/processors/modules/face_swapper/core.py:631-666`,
inside `swap_face()`. Order matters:
1. `box_mask` and `occlusion_mask` are computed **on the pre-swap crop**, before inference;
2. the swap runs (with pixel-boost implode/explode);
3. `area_mask` and `region_mask` are computed **on the post-swap crop**;
4. `crop_mask = numpy.minimum.reduce(crop_masks).clip(0, 1)`;
5. `paste_vision_frame = paste_back(temp_vision_frame, crop_vision_frame, crop_mask, affine_matrix)`.

Same four-way `minimum.reduce` pattern in `face_enhancer/core.py:395`, `deep_swapper/core.py:364`,
and `lip_syncer/core.py:213` (the lip-syncer's is the only one **without** the `.clip(0,1)`).

Parser class ids (`facefusion/choices.py:32-44`) are the standard BiSeNet 19-class set and match
VisoMaster's: `'mouth': 11, 'upper-lip': 12, 'lower-lip': 13`, `'glasses': 6`, `'nose': 10`.

Of interest for Priority 1: the lip-syncer composes `create_area_mask(crop, landmark_68,
['lower-face'])` from a **`cv2.convexHull` of selected 68-point landmarks**, filled with
`cv2.fillConvexPoly`, then the same sigma-5 soft threshold (`face_masker.py:226-239`). That is the
cheapest available "lip polygon" bound — landmark-only, no model.

#### Inferences

- `minimum.reduce` is a hard AND over masks, so **any one mask can veto a pixel**. If we adopt it,
  a mouth-protection mask must be applied as a `maximum` on a specific mask *before* the reduce, or
  it will simply be overridden by whichever mask is most conservative. This is exactly the structural
  reason VisoMaster-Fusion had to inject `inner_mouth_protection` *inside* `apply_dfl_xseg` rather
  than at the combination step.
- The `blur(σ=5) → clip(0.5,1) → ×2` idiom is cheap on CPU at 256×256 and gives a deterministic,
  mask-shape-independent feather width — a better default than an erode+Gaussian (roop-ultimate's
  `temporal_smoother.py` docstring makes the same criticism of erode+Gaussian:
  `"A Gaussian of a binary region is not a distance ramp: its width collapses wherever the matte is
  locally thin or convex"`, and recommends a distance transform instead).

#### Gaps

- `docs.facefusion.io` was not attempted (prior sessions report it does not resolve from here); all
  FaceFusion claims above are from source.
- FaceFusion's `LICENSE.md` contains **only** `OpenRAIL-AS license / Copyright (c) 2026 Henry Ruhs` —
  the licence text itself is not in the repo and the README has no licence section. The actual terms
  would have to be obtained from the OpenRAIL-AS licence family externally before relying on them.

---

## CPU-budget flags (2 vCPU, 0.1–0.3 s per face per frame)

Read from the code, not benchmarked:

| Mechanism | Needs a parser at 512×512? | Notes |
|---|---|---|
| **XSeg Mouth/Lips Protection** (1a/1b) | **YES** — `_faceparser_labels(swap_restorecalc)` runs BiSeNet at `(1, 19, 512, 512)` (`face_masks.py:60-90`) | Also normalises with ImageNet stats. **Too slow for our budget.** And it is the mechanism that causes the bug. |
| **Tongue/Mouth Priority** (1d) | **YES** — `_faceparser_labels(original_face_512)` at 512 | Same cost. Could be re-derived from a 68/106-landmark lip polygon instead at near-zero cost. |
| **Face Obstacles Protection** (1e) | **NO** | Pure OpenCV on the existing **256×256** mask: `findContours` + `convexHull` + one `MORPH_OPEN(5×5)` + two `max_pool2d`. Sub-millisecond. **This is the one to port.** |
| **Upper-teeth brightness mask** (1f) | Yes, as written (uses `labels_swap`) | But the *idea* — area ≥ 16 px, top 35 % band, brightness ≥ 0.50 — needs only a lip polygon and the crop, so it is portable to a landmark-only bound. |
| **Mouth Action Detector** (1j) | N/A — but it is a **TensorFlow frozen graph at 320×320 object detection**, plus a TF runtime dependency | Almost certainly outside budget on 2 vCPU, and the model is a special-purpose NSFW action detector. The landmark ratios in the same module (`compute_lip_open_ratio_68/203`) are free. |
| **Auto Restore** (P2) | No parser, but **up to 8 × (3 convs over 512×512)** per face, +11 more in the blur fallback, +2 `torch.quantile` for the alpha map | Flagging as very likely over budget. |
| **FaceFusion mask combine** (3c) | `create_region_mask` does (parser at the model's own size); `minimum.reduce` + σ=5 blur does not | The combine step itself is negligible. |
| **Margin identity rule** (3a) | No | One extra cosine distance per (face × enrolled person) per frame. Negligible. |
| **Prev-crop temporal blend** (3b) | No, but phase correlation at 256×256 per face per frame is not free | Their own flow variant uses RAFT/DIS — out of budget. |

---

## Consolidated licence table (mandatory)

| Implementation | Repo | Licence | Can we copy code? | Can we re-implement the algorithm? |
|---|---|---|---|---|
| XSeg Mouth/Lips Protection; Tongue/Mouth Priority; Face Obstacles Protection; upper-teeth brightness mask; MouthOpennessState hysteresis; Auto Restore / sharpness | VisoMaster-Fusion | **GPL-3.0** (strong copyleft) | **NO** | Yes — ideas and parameter values are not licensable, but do not transcribe the code |
| (upstream baseline, lacks all of the above) | VisoMaster | **GPL-3.0** | **NO** | n/a |
| `create_lower_mouth_mask` / `apply_mouth_area` | Deep-Live-Cam | **AGPL-3.0** (copyleft + network clause) | **NO** | Yes, algorithm only |
| `minimum.reduce` + σ=5 soft threshold; `create_box/occlusion/area/region_mask` | FaceFusion | **OpenRAIL-AS** — use-restricted, non-OSI, licence body absent from the repo | **NO** (and check the use restrictions before relying on the behaviour at all) | Yes, algorithm only; the idiom is three lines of arithmetic |
| `apply_face_parser` mouth dilation | Rope | **NO LICENCE** → all rights reserved | **NO** | Nothing worth re-implementing |
| `_TRACK_VETO_MARGIN` / `_TRACK_ASSIGN_MARGIN` / `TrackLock` / `EnhancerStabilizer` | roop-ultimate | **AGPL-3.0** | **NO** | Yes, algorithm only. Its *measured distance distributions* are empirical facts, freely usable |

Models, not just code, carry their own terms (InsightFace `inswapper_128`, GFPGAN/CodeFormer/GPEN,
the DFL XSeg weights, and the TF `mouth_action_detector/model.pb` which is not in the repo and is
downloaded separately). **I did not audit model licences — that is a separate exercise and at least
one model in this space is flagged non-commercial.**
