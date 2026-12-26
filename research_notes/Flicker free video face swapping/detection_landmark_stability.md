# Stable, reliable face detection and landmarks for every frame (CPU-only face-swap pipeline)

Scope note: all findings below are sourced inline. Where I reason from the pipeline's own log numbers or from
model architecture rather than from a cited source, the item is placed under **Inferences** and marked
"my estimate" / "my inference". Several primary sources (arxiv.org, ar5iv.arxiv.org, ibug.doc.ic.ac.uk) **did not
resolve from this session's network**, so the SCRFD paper and the DeepSORT/ByteTrack/OC-SORT PDFs were only
reachable through search-engine extraction of their text, not direct fetch. That is flagged in Gaps.

---

## Q1. SCRFD / InsightFace detection recall: input size, det_thresh, image preparation. Is 640x640 right for 720p/1080p?

### Takeaway
640x640 is InsightFace's own default and is "generally good" per the maintainer, but there is a documented,
unfixed failure mode that matches this pipeline exactly: the `*_bnkps` SCRFD models (the keypoint models
`buffalo_l` / `scrfd_10g_bnkps` / `scrfd_2.5g_bnkps` ship) **lose large faces** — faces occupying more than ~40% of
the frame — and score them *higher at smaller det_size*. For two-person close-up/kissing footage, the fix is a
multi-size detection cascade (640 → 480 → 384/256) and/or letterbox padding, not a lower `det_thresh`.

### Cited Findings
- InsightFace issue #1518: SCRFD `scrfd_10g_bnkps` / `scrfd_2.5g_bnkps` miss or badly under-score faces occupying
  more than about 40% of the image, especially in square images without padding. On one 1200x1200 image the
  confidence was **0.38 at det_size 640x640, 0.86 at 480x480, and 0.07 at 736x736** — i.e. monotonically worse as
  input size grows — [InsightFace #1518](https://github.com/deepinsight/insightface/issues/1518)
- Maintainer `nttstar` in the same thread: the behaviour "depends on the anchor design", **640 is generally good**;
  for single-face images he recommends "input size of 384/256 (even 128) without padding"; for the pretrained
  models he suggests **either 512, or a combination of 640 and 256 inputs** — [InsightFace #1518](https://github.com/deepinsight/insightface/issues/1518)
- The same thread: the defect appears **only with the `*_bnkps` (BatchNorm + keypoint) models**. Retraining
  `scrfd_2.5g` with GroupNorm (`norm_cfg=dict(type='GN', num_groups=16)`, `cls_reg_share=True`,
  `strides_share=False`) largely fixed large-face detection at a small AP cost (WIDER hard 77.13 → 76.08) —
  [InsightFace #1518](https://github.com/deepinsight/insightface/issues/1518)
- Retrained WIDER FACE Easy/Medium/Hard reported in that thread: **10g 95.51 / 94.12 / 82.14**,
  **2.5g 93.57 / 91.70 / 76.08**, **500m 88.70 / 86.11 / 63.57** (these are a contributor's retrained models, not
  the official paper table) — [InsightFace #1518](https://github.com/deepinsight/insightface/issues/1518)
- Issue thread, 2023 comment: the default training scale augmentation range (0.3 … 2.0) "could make tons of tiny
  faces be negative samples by using ATSS", i.e. small-face recall is limited by *training*, not only by inference
  settings — [InsightFace #1518](https://github.com/deepinsight/insightface/issues/1518)
- A 2025 commenter reports `buffalo_l` failing on large-face selfies and asks how to pick det_size for dynamic
  image sizes; **the thread has no answer and the issue is still open with no official fix for large faces** —
  [InsightFace #1518](https://github.com/deepinsight/insightface/issues/1518)
- Scale of the small-face problem SCRFD was designed for: at a 640-pixel long edge, **78.93% of WIDER FACE hard
  faces are smaller than 32x32, 51.85% smaller than 16x16, 13.36% smaller than 8x8** — SCRFD paper, via search
  extraction — [SCRFD, arXiv 2105.04714](https://arxiv.org/pdf/2105.04714)
- `det_thresh` is a plain confidence cutoff: detections with confidence below the threshold are discarded
  (documented in the Medusa SCRFD wrapper) — [Medusa SCRFD API](https://schynslab.github.io/medusa/api/python/detect/scrfd/index.html)
- `det_size`: larger input is more accurate but slower in the same wrapper's docs (its default is a small
  224x224) — [Medusa SCRFD API](https://schynslab.github.io/medusa/api/python/detect/scrfd/index.html)
- A community wrapper retries detection at progressively **lower** det_size until faces are found ("try detect
  faces, if no faces detected, lower det_size until it does detection") — i.e. the multi-size fallback is an
  existing community workaround — [face_utils.py (HF Space)](https://huggingface.co/spaces/waloneai/WalOPhotoSt/raw/main/face_utils.py)
- FaceFusion's image preparation for SCRFD/RetinaFace/YOLOFace: the frame is resized **keeping aspect ratio** to fit
  the detector size, then copied into the **top-left of a zero-filled canvas** (letterbox); boxes and landmarks are
  mapped back by width/height ratios. Normalization is `(pixel - 127.5) / 128.0`, CHW, float32, **no BGR→RGB
  conversion**. Because the zero canvas is created *before* normalization, the padded region becomes about
  **-0.996**, not 0 — [FaceFusion face_detector.py (mirror)](https://huggingface.co/spaces/camikz/fusionface/blob/main/facefusion/face_detector.py)
- FaceFusion applies the score threshold as `>=` for RetinaFace and SCRFD but `>` for YOLOFace, and
  `face_detector.py` itself contains **no NMS** (NMS is applied downstream) — [FaceFusion face_detector.py (mirror)](https://huggingface.co/spaces/camikz/fusionface/blob/main/facefusion/face_detector.py)
- FaceFusion exposes a `face_detector_model` setting with `many | retinaface | scrfd | yoloface | yunet`, where
  `many` runs several detectors together and concatenates their boxes/scores/landmarks **without cross-detector
  dedup** in that file; model files are `retinaface_10g.onnx`, `scrfd_2.5g.onnx`, `yoloface_8n.onnx`,
  `yunet_2023mar.onnx` — [FaceFusion face_analyser.py (mirror)](https://huggingface.co/spaces/salominavina/chihaja/blob/main/facefusion/face_analyser.py); [face_detector.py (mirror)](https://huggingface.co/spaces/camikz/fusionface/blob/main/facefusion/face_detector.py)
- FaceFusion tests set **SCRFD and YOLOFace to 640x640 and RetinaFace to 320x320** — [FaceFusion test_face_analyser.py (mirror)](https://huggingface.co/spaces/salominavina/chihaja/blob/main/tests/test_face_analyser.py)
- FaceFusion also has a `detect_rotated_faces` wrapper that runs `detect_faces` on rotated inputs and maps results
  back — i.e. rotation augmentation at inference is a shipped production technique for non-upright faces —
  [FaceFusion face_detector.py (mirror)](https://huggingface.co/spaces/camikz/fusionface/blob/main/facefusion/face_detector.py)

### Inferences
- **The reported `det_faces_avg=0.58` is almost certainly a large-face / close-contact failure, not a small-face
  one (my inference).** The log's own TIMELINE (`bbbbbbbbbbbbbbbb#########`, 2 s/char) says one person is alone for
  the first ~32 s and both are present for the last ~18 s, and `UNPAINTED person 1: 965 frames 0-959` agrees. So
  the *expected* faces-per-pass is roughly `(960*1 + 490*2)/1450 ≈ 1.34`. Observed 0.58 is ~43% of expected: on
  something like half the frames the detector returns **nothing at all** for a face that is plainly there. In
  720p/1080p two-person intimate footage the faces are large (often >40% of frame width), which is exactly the
  #1518 `bnkps` regime.
- **Concrete recommendation (my synthesis of #1518 + the community fallback pattern):** replace the single
  640x640 pass with a cascade, stopping at the first pass that returns the expected number of faces:
  1. 640x640 letterboxed (current behaviour), `det_thresh` 0.28 — keeps small/distant recall;
  2. if faces found < expected, re-run at **480x480**, then **384x384**, then **256x256** — the #1518 data shows
     large-face score rising 0.38 → 0.86 going 640 → 480;
  3. if still short, run a **crop pass**: expand the previous frame's box by 2.0–2.5x, resize that crop so the face
     is ~96–160 px on the long edge, and detect at **256x256** or **320x320**.
  Cost estimate (mine): SCRFD-10g at 640x640 on 2 vCPU is the dominant cost; the log's `detector_avg=671 ms`
  implies the 640 pass alone is ~0.67 s. A 480x480 pass is ~(480/640)^2 = 0.56x ≈ 375 ms; 320x320 ≈ 170 ms;
  256x256 ≈ 110 ms. So **640 + 480 fallback ≈ 1.05 s/frame** — that exceeds the stated 0.1–0.3 s/face extra budget
  unless the fallback only fires on frames where the first pass came up short (which is the point: fire it on the
  ~40% of frames that currently return nothing, giving ~+150 ms amortised). A **crop pass at 256x256 (~110 ms)**
  fits the budget comfortably and should be the default second stage.
- **Switch model family if possible (my inference from #1518):** since the defect is specific to `*_bnkps`
  BatchNorm keypoint models and a GroupNorm retrain fixed it at ~1 AP cost, the highest-leverage single change is
  to use a non-`bnkps`/GN SCRFD build (or the ModelScope large-face model mentioned in the thread) for the
  close-up passes, keeping `bnkps` only where you need its 5 keypoints. The thread does not publish a ready ONNX,
  so this may require conversion work.
- **`det_thresh=0.28` is already low; lowering it further is the wrong lever here (my inference).** A face scoring
  0.07 at the wrong input size (the #1518 measurement) is not recoverable by any sane threshold, while dropping
  below ~0.25 mostly buys false positives that then burn ArcFace embedding time and corrupt the tracker. The log's
  `embeds=1325` for `raw_faces=1960` (0.68/face) and `kps_rejected=361` suggest ~32% of raw detections are already
  being discarded downstream — consistent with low-threshold junk, not with a threshold that is too high.
- **Check the colour-channel and padding details (my inference).** FaceFusion does `(x-127.5)/128` with **no
  BGR→RGB swap** and pads with a value that becomes ≈ -0.996 after normalisation. If this pipeline pads with
  neutral grey *after* normalisation, or converts to RGB when the ONNX graph expects BGR, recall drops silently
  across the board. This is cheap to verify: detect the same frame with and without the swap and compare scores.
- **Upscaling the full frame is not worth it for this footage (my estimate).** 1080p→640 long edge is a 3x
  downscale; a face 400 px wide in source is still 133 px at the detector, far above SCRFD's stride-8/anchor-16
  floor. Tiling likewise targets the opposite problem (many tiny faces). Crop-around-previous-box is the one
  "zoom" technique that helps here, and it helps because it *changes the face-to-frame ratio into SCRFD's good
  range*, not because it adds pixels.

### Gaps
- The official SCRFD paper table (per-variant Easy/Medium/Hard AP, GFLOPs, and the exact GPU latency figures) could
  not be fetched: **arxiv.org, ar5iv.arxiv.org and ibug.doc.ic.ac.uk all failed DNS in this session** and would
  need to be allowed in the session's network settings. Only the tiny-face size statistics survived via search
  extraction.
- No source gives SCRFD CPU latency at 640x640 on a 2-vCPU machine; the 671 ms figure is the user's own log.
- No source quantifies recall-vs-det_size as a curve (only the three single-image data points in #1518).
- I found no official InsightFace guidance on `det_thresh` values for video.

---

## Q2. Motion blur: detector recall, preprocessing, and better CPU detectors for 720p video

### Takeaway
Deblurring measurably helps detection in the one study that measured it (MTCNN failure rate ~6.6–7.4% after
GAN deblurring on 1,000 synthetically blurred images), but every such method is a GAN or U-Net that will not fit
a 2-vCPU budget. The CPU-realistic answers are (a) **YuNet**, which is ~1.6 ms/frame at 320x320 on a desktop CPU
with WIDER hard AP ~0.71–0.75, but which OpenCV documents as detecting faces only from **about 10x10 to 300x300
pixels** — a hard constraint for close-ups; and (b) running a *second, different* detector on frames the first one
misses, which is exactly what FaceFusion's `many` mode does.

### Cited Findings
- GAN-based face deblurring improved MTCNN detection on 1,000 blurred test images: **7.36% detection failure rate
  (GAN) and 6.61% (LSGAN)** after processing, with higher detection confidence, versus the un-deblurred baseline;
  the authors state the processor "helps MTCNN detect faces and the location of key-points" —
  [Deblurring Processor for Motion-Blurred Faces (arXiv 2103.02121)](https://arxiv.org/pdf/2103.02121)
- A 2018 face-deblurring paper trained on blur synthesised by **averaging video frames** and evaluated the
  deblurred output on landmark localisation and face verification —
  [Motion deblurring of faces (arXiv 1803.03330)](https://arxiv.org/pdf/1803.03330)
- Contrary view: an older book chapter argues restoration is "an unnecessary and expensive step" for face
  recognition and proposes classifying blurred faces directly —
  [Cambridge book part](https://www.cambridge.org/core/product/identifier/CBO9781107360181A092/type/BOOK_PART)
- **FAB (ICCV 2019)** is the landmark-specific answer to motion blur: a structure predictor estimates facial
  geometry *temporally* and feeds it as a geometry prior to a structure-aware deblurring network, with a
  **replaceable landmark detector** as the third module; it reports gains on Blurred-300VW, a new Realworld Motion
  Blur (RWMB) benchmark and 300VW — [FAB (arXiv 1910.12100)](https://arxiv.org/pdf/1910.12100);
  [FAB code](https://github.com/KeqiangSun/FAB)
- FAB's framing of the chicken-and-egg: "facial landmark detection in motion-blurred videos requires deblurred
  images, while face deblurring tends to rely on face structure like facial landmarks" —
  [FAB (arXiv 1910.12100)](https://arxiv.org/pdf/1910.12100)
- FAB's released code is **Python 2 + TensorFlow**, so it is dated — [FAB code](https://github.com/KeqiangSun/FAB)
- **YuNet speed/accuracy (paper):** 81.1% mAP single-scale on WIDER FACE validation **hard**, at **1.6 ms per
  frame at 320x320 on an Intel i7-12700K**; anchor-free, designed for edge devices —
  [YuNet, Machine Intelligence Research 2023](https://link.springer.com/content/pdf/10.1007/s11633-023-1423-y.pdf)
- **YuNet accuracy (OpenCV Zoo model card)** disagrees with the paper: the intro text gives
  **0.834 / 0.824 / 0.708** (easy/medium/hard) while the accuracy table in the same card gives
  **0.8844 / 0.8656 / 0.7503** for fp32, **0.8845 / 0.8652 / 0.7504** block-quantised int8, and
  **0.8810 / 0.8629 / 0.7503** quantised; the card does not explain the discrepancy —
  [OpenCV YuNet model card](https://huggingface.co/opencv/face_detection_yunet/blob/main/README.md)
- **Critical YuNet constraint:** the ONNX model has a fixed input shape but OpenCV DNN infers on the exact shape of
  the input image, and the card states it **"can detect faces from about 10x10 to 300x300 pixels"** —
  [OpenCV YuNet model card](https://huggingface.co/opencv/face_detection_yunet/blob/main/README.md)
- A 2024 practitioner benchmark on the author's own video: YuNet "performed a lot better than I expected for a CPU
  model, but it does struggle a bit with smaller ones and produced some false positives" —
  [What's the Best Face Detector? (Medium)](https://medium.com/pythons-gurus/what-is-the-best-face-detector-ab650d8c1225)
- Third-party benchmark table: **SCRFD-2.5GF scored slightly below YOLO-V5l on easy and medium and well ahead of
  RetinaFace at similar computational cost** — [Real-Time Face Recognition System (arXiv 2204.08978)](https://arxiv.org/pdf/2204.08978)
- Model/filename inventory actually shipped by a production swap tool (useful as an availability list of CPU ONNX
  detectors): `retinaface_10g.onnx`, `scrfd_2.5g.onnx`, `yoloface_8n.onnx`, `yunet_2023mar.onnx` —
  [FaceFusion face_detector.py (mirror)](https://huggingface.co/spaces/camikz/fusionface/blob/main/facefusion/face_detector.py)

### Inferences
- **Do not run a deblurring network on 2 vCPU (my estimate).** The cited deblurring gains come from GANs/U-Nets;
  on 2 vCPU a 256x256 GAN pass is of the order of 0.5–2 s per crop, i.e. 2–20x over the stated budget. The
  reported benefit (failure rate dropping to ~7%) is also on *synthetic* blur on LFW, which is the easy case.
- **Cheap preprocessing that is defensible:** unsharp mask / mild CLAHE on the detector input costs ~2–5 ms at
  640x640 on 2 vCPU (my estimate) and is worth an A/B on your own footage, but no cited source measures
  contrast/gamma preprocessing for *face detection* recall specifically — treat it as a tuning experiment, not a
  known win. The log already reports only 11 of 1313 faces as dark (mean luma 78/255), so **illumination is not
  this video's problem** and gamma/CLAHE should not be expected to move the number.
- **YuNet's ~300 px upper bound makes it a poor primary detector for close-ups, but an excellent cheap second
  opinion (my inference).** Feed it a frame downscaled so the expected face is 100–250 px (e.g. 1080p → 480p) and
  it costs single-digit to low-tens of ms on 2 vCPU by scaling the paper's 1.6 ms/320x320 figure — an order of
  magnitude cheaper than the 671 ms SCRFD pass. Running YuNet on *every* frame and SCRFD only when YuNet's count
  disagrees with the track is the one architecture here that is both within budget and increases per-frame recall.
- **A "many"-detector union (FaceFusion's approach) is the pragmatic answer to blur (my inference):** different
  architectures fail on different blur, and FaceFusion ships the union without cross-detector dedup, which means
  the consumer must do IoU-based dedup itself. On 2 vCPU, a union of YuNet (cheap) + SCRFD-2.5g at 320 (cheap) is
  affordable; a union including RetinaFace-10g or SCRFD-10g at 640 is not.
- **FAB's real lesson is architectural, not a model to install (my inference):** its result is that *temporal
  structure priors* beat per-frame landmarking under blur. In a CPU pipeline that translates to the Q4
  recommendation — propagate landmarks with optical flow and let the detector correct, rather than re-detecting
  blind each frame.

### Gaps
- **No source gives CPU latency on 2 vCPU for any of these detectors.** The only hard CPU number found is YuNet's
  1.6 ms at 320x320 on an i7-12700K (a 12-core desktop part); scaling that to 2 vCPU is my estimate, not a measured
  figure. The OpenCV model card reports **no** millisecond benchmarks.
- No source found that measures SCRFD, YuNet, YOLOv8-face or BlazeFace recall **on motion-blurred faces** as a
  controlled comparison. The blur evidence is all MTCNN-era and uses synthetic blur.
- BlazeFace and YOLOv8-face: no quantitative CPU recall/speed source was found in this research; YOLOv8-face is
  present only as the `yoloface_8n.onnx` file FaceFusion ships.
- The YuNet hard-subset AP conflict (0.811 paper vs 0.708–0.750 OpenCV Zoo) is **unresolved**; the likely cause is
  differing evaluation setup/scale/model version but neither source confirms it. Use the OpenCV numbers for an
  OpenCV deployment.
- The OpenCV `cv2.FaceDetectorYN` API parameters (`score_threshold`, `nms_threshold`, `top_k`) are **not documented
  on the model card** I fetched; defaults would need to be read from OpenCV's own docs or source.

---

## Q3. Detect-every-frame vs detect-every-N + track; which trackers bridge a detector miss

### Takeaway
Modern production practice is tracking-by-detection with detection on **every** frame, and the single most
transferable idea for this pipeline is ByteTrack's: **do not throw low-confidence detections away** — associate
high-score boxes first, then match the *leftover tracks* against the low-score boxes, and discard only the
low-score boxes that matched nothing. That recovers exactly the occluded/blurred faces this pipeline is currently
losing, at near-zero CPU cost.

### Cited Findings
- ByteTrack's core method: earlier trackers discard detections below a score threshold; ByteTrack keeps them and
  uses them to recover occluded objects. Matching is two rounds — "first associates track IDs to objects with high
  confidence detection results, and then associates the remaining track IDs to low confidence detections" —
  [ByteTrack, ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf)
- ByteTrack's handling of junk: low-score boxes matched to a tracklet's **motion-model predicted box** recover the
  object, while "the background box is removed since it has no matched tracklet" —
  [ByteTrack, ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf)
- Why round two uses motion, not appearance: low-score detections in the second association cascade "are usually
  occluded and have poor appearance descriptors" —
  [Deep Learning-Based Multi-Object Tracking survey (arXiv 2506.13457)](https://arxiv.org/pdf/2506.13457)
- **OC-SORT's thesis:** a stronger motion model can track through occlusion and non-linear motion *without* an
  appearance model — [OC-SORT (arXiv 2110.06864)](https://arxiv.org/abs/2110.06864v2)
- One third-party evaluation reports ByteTrack "significantly outperformed OC-SORT and was slightly more stable
  than StrongSORT" — single application context —
  [Dynamic-Dark SLAM (arXiv 2503.12768)](https://arxiv.org/pdf/2503.12768)
- ByteTrack's fixed score threshold has been criticised: one paper proposes an **adaptive confidence threshold**
  for ByteTrack rather than a constant — [Adaptive Confidence Threshold for ByteTrack (arXiv 2312.01650)](https://arxiv.org/pdf/2312.01650)
- A production patent describes **skipping the expensive landmark network when optical-flow error is low** and
  stabilising the detected points with the flow results, while warning that flow error **accumulates over time so
  periodic re-detection is needed** — [US 12,632,896](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12632896)
- Lucas-Kanade propagation for landmarks: predict each landmark's next position by adding the estimated motion
  vector to its current location; **image pyramids** let the method handle large motion —
  [Stabilized Facial Landmark Detection in Real Time Video](https://github.com/mayankvik2/Stabilized-Facial-Landmark-Detection-in-Real-Time-Video)

### Inferences
- **Adopt ByteTrack's two-round association with a two-tier threshold (my synthesis, concrete values are my
  recommendation):** keep `det_thresh` low for *retrieval* — e.g. run SCRFD at `det_thresh = 0.15` — then split the
  output at `high = 0.45`. Round 1: Hungarian/greedy IoU match tracks ↔ high boxes. Round 2: match the still-unmatched
  tracks ↔ boxes in [0.15, 0.45) using IoU against the Kalman-predicted box only, with a loose IoU gate (~0.2–0.3,
  since blurred/occluded boxes are sloppy). Drop any remaining low box. Expected effect on this job (my estimate):
  a meaningful share of the 361 `kps_rejected` and the gap between `raw_faces=1960` and `embeds=1325` becomes
  usable geometry instead of carried/interpolated geometry.
- **Run ArcFace only on round-1 matches (my inference, direct from the survey finding).** Low-score boxes have poor
  appearance descriptors, so embedding them wastes the most expensive per-face step and pollutes the identity gate.
  The log's `rel_below_floor` of 300/344 suggests the identity gate is already being asked to judge embeddings it
  should never have been given.
- **Detect every frame, but not with the same detector every frame (my recommendation).** Pure detect-every-N is
  the wrong trade here because the misses are *not* periodic — they correlate with pose and contact. A cheap
  per-frame detector (YuNet at ≤480p, or SCRFD-2.5g at 320) plus an expensive confirmation pass only when the cheap
  pass disagrees with the track gives per-frame measurements inside budget.
- **OpenCV's single-object trackers (KCF, CSRT, MOSSE) are the wrong tool here (my inference).** They are
  appearance-template trackers: MOSSE is the fastest but drifts; CSRT is the most accurate and is roughly an order
  of magnitude slower than KCF; and none of them produce landmarks — you would still need a landmark pass on the
  tracked box. For two faces in contact, template trackers are specifically prone to locking onto the *other*
  face. Kalman/alpha-beta + IoU (which the pipeline already has) plus pyramidal LK point tracking is the better
  pairing. I found **no source measuring KCF/CSRT/MOSSE CPU cost for faces**, so the relative ordering above is my
  general knowledge, not a cited benchmark.
- **Budget for pyramidal LK (my estimate):** `cv2.calcOpticalFlowPyrLK` on 106 points with a 15x15 window and 3
  pyramid levels, restricted to the face crop, costs roughly 3–10 ms per face on 2 vCPU — well inside the 0.1–0.3 s
  budget, and ~100x cheaper than the 671 ms detector pass.

### Gaps
- The ByteTrack/OC-SORT/DeepSORT PDFs could only be read through search extraction (arxiv.org unresolvable here);
  ECVA's copy of ByteTrack is a usable primary citation, but I could not fetch OC-SORT's method section to describe
  its Observation-Centric Re-Update / Observation-Centric Momentum concretely.
- No source gives per-frame CPU cost for SORT/ByteTrack/OC-SORT association itself. (It is negligible — Hungarian
  on ≤3 tracks — but that is my assessment.)
- No face-specific tracking benchmark was found; all the MOT numbers are pedestrian datasets (MOT17/20,
  CrowdHuman), and face tracking differs in that identity can be checked with ArcFace.

---

## Q4. Landmark stability: re-detect per frame vs optical-flow tracking; One-Euro and Kalman parameters

### Takeaway
The published consensus is **fusion, not either/or**: propagate landmarks with pyramidal Lucas-Kanade between
detections, re-detect periodically because flow error accumulates, and filter the result. For One-Euro, the
authors' own tuning recipe is to start at `mincutoff ≈ 1 Hz, beta = 0`, then raise `beta` until fast motion stops
lagging and lower `mincutoff` until slow-motion jitter stops — and `beta`'s magnitude is unit-dependent, which is
the single biggest source of mis-tuning.

### Cited Findings
- **Original authors' tuning procedure:** start with `beta = 0` and `mincutoff` around **1 Hz**, then raise `beta`
  while moving quickly to cut lag; "if high speed lag is a problem, increase beta; if slow speed jitter is a
  problem, decrease fcmin" (the paper's name for `mincutoff`) —
  [1€ Filter, Casiez et al.](https://cristal.univ-lille.fr/~casiez/1euro)
- **`beta` is unit-dependent:** its useful magnitude depends on the data's units; one source suggests starting at
  **0.001 or 0.0001** and adjusting by factors of ten — this matters because normalised (0–1) coordinates are
  ~3 orders of magnitude smaller than pixel coordinates —
  [1eurofilter (npm)](https://www.npmjs.com/package/1eurofilter)
- **Typical range:** "a typical range is 0.0001 to 1 for min cutoff, with a default of 1"; `beta` is a speed
  coefficient that makes the filter respond faster to quick movements "but may introduce more jitter" —
  [1eurofilter (npm)](https://www.npmjs.com/package/1eurofilter)
- **A working facial configuration:** a MediaPipe-oriented gist uses **`mincutoff = 0.05`, `beta = 80.0` at 30 fps**
  — note this is tied to that code's object-scale normalisation and does not transfer directly —
  [One-Euro gist](https://gist.github.com/igorbasko01/c51980df0ce9a516c8bcc4ff8e039eb7)
- MediaPipe itself applies One-Euro smoothing to landmarks, and practitioners discuss stacking a Butterworth
  filter after it for pose landmarks —
  [MediaPipe group thread](https://groups.google.com/g/mediapipe/c/3Xkewnq4_gU)
- Practitioner statement of the underlying problem: "Mediapipe as a tool for inferring facial keypoints is nice but
  it suffers from jittering (shakiness)" —
  [FreeFaceMoCap: filters for stability](https://mohamedalirashad.github.io/FreeFaceMoCap/2021-12-25-filters-for-stability)
- **Supervision-by-Registration (CMU)** builds a **differentiable Lucas-Kanade** operation into *training* so the
  detector itself becomes temporally coherent, and reports "significant reduction of jittering in video
  detections" — [Supervision-by-Registration, CMU](https://www.ri.cmu.edu/app/uploads/2020/01/proceeding-1.pdf)
- A **"Jitter loss"** paper uses temporal information to penalise landmarks that wobble around the ground truth and
  introduces two metrics for judging video jitter — [arXiv 2010.09501v2](https://arxiv.org/pdf/2010.09501v2)
- An IEEE Access (2021) paper pairs a lightweight U-Net with a **dynamic optical flow** stage and reports the
  stabiliser "can improve the robustness of landmark prediction" on both static images and video —
  [IEEE Access via DOAJ](https://doaj.org/article/37766ec168a34fc7b23f0e230dc6c1d3)
- There is a granted patent specifically on **temporal stabilisation of landmark localisation** —
  [US 11,640,676](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11640676)
- Production pipeline practice (patent): skip the landmark network when optical-flow error is low, stabilise
  detected points with the flow result, and **re-detect periodically because error accumulates** —
  [US 12,632,896](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12632896)
- LK with **image pyramids** is what makes flow propagation survive large motion —
  [Stabilized Facial Landmark Detection in Real Time Video](https://github.com/mayankvik2/Stabilized-Facial-Landmark-Detection-in-Real-Time-Video)
- **StableFace** analyses and improves motion stability specifically for talking-face generation, i.e. instability
  in the *driving* landmarks is a recognised failure mode in face synthesis, not only in tracking —
  [StableFace (arXiv 2208.13717)](https://arxiv.org/pdf/2208.13717)

### Inferences
- **Recommended concrete design (my synthesis):**
  1. Run 2d106det on the detector's box each frame it is available (the model is cheap relative to SCRFD).
  2. Also propagate the previous frame's 106 points with `cv2.calcOpticalFlowPyrLK` on the **grey face crop**, with
     `winSize=(15,15)`, `maxLevel=3`, `criteria=(COUNT|EPS, 30, 0.01)`, and a **forward-backward check**: run flow
     t→t+1 and back t+1→t and reject any point whose round-trip error exceeds ~1.0–1.5 px (values are my
     recommendation; the FB-check itself is standard LK practice).
  3. Fuse per point: `p = w*p_detected + (1-w)*p_flow`, with `w` driven by detector confidence and by how many
     points survived the FB check — lean on flow when the detection is weak or occluded, on the detector when it is
     confident. This is the CPU analogue of the detector+flow fusions in the IEEE Access and patent sources.
  4. Hard-reset to the detector whenever ArcFace identity is confirmed, to stop the accumulating drift the patent
     warns about. A reset cadence of every ~10–15 frames, or on any confident detection, is my recommendation.
- **One-Euro values for 5 ArcFace keypoints in *pixel* units at ~25–30 fps (my recommendation, derived from the
  authors' procedure):** `freq = fps`, `mincutoff = 1.0 Hz`, `beta = 0.007`, `dcutoff = 1.0`. Then: if the swap lags
  behind fast head turns, raise `beta` to 0.02 → 0.05; if the face shivers when nearly still, lower `mincutoff` to
  0.5 → 0.3. If you normalise keypoints by inter-ocular distance instead of pixels, `beta` must be scaled by the
  same factor (this is the unit dependence the npm source warns about, and it explains how the MediaPipe gist ends
  up at `beta = 80`).
- **Smooth in a normalised face frame, not in image pixels (my recommendation).** Filtering raw pixel coordinates
  couples head translation into landmark smoothing, so a fast-moving head either lags or jitters whatever you pick.
  Estimate a similarity transform (translation, scale, in-plane rotation) from the 5 keypoints, filter the
  *transform* with One-Euro at low `mincutoff`, and filter the residual landmark offsets in the normalised frame
  with a higher `mincutoff`. This directly addresses the reported "rapid movements" symptom.
- **Per-point Kalman is usually overkill versus One-Euro for landmarks (my assessment).** 106 independent 2-state
  Kalmans is ~212 states of bookkeeping with no shared structure, whereas One-Euro is 2 floats per coordinate and
  adapts its cutoff to speed by construction — which is the property you want for "fast motion must not lag". If
  you do want a Kalman, put it on the *similarity transform* (6–8 states), not on the points.
- **Supervision-by-Registration and Jitter-loss are training-time methods (my inference):** they cannot be applied
  to a frozen 2d106det ONNX. They are cited here as evidence that temporal coherence must be *imposed*, since
  per-frame landmarkers do not have it — not as something to install.

### Gaps
- No source gives One-Euro parameter values validated specifically for InsightFace's 5 ArcFace keypoints or for
  2d106det. The 1.0/0.007 starting point above is my derivation from the authors' procedure, not a published value.
- The IEEE Access dynamic-optical-flow paper was only reachable as a DOAJ record; I could not read its method or
  its quantitative stabilisation gain.
- No source quantifies the CPU cost of 2d106det itself, nor of LK on 106 points.
- I found no published measurement of how much landmark jitter translates into *perceived* flicker in a swap — the
  StableFace paper is the closest, and it is about generation, not swapping.

---

## Q5. Two faces touching: how detectors fail and what fixes it

### Takeaway
There is a real literature on crowded-scene NMS (Soft-NMS, Adaptive-NMS, one-proposal-multiple-predictions) and a
clear statement of the threshold trade-off — too high leaves duplicates, too low merges true neighbours — but **I
found no study that evaluates any of it on *faces* specifically**, and none at all on two faces in physical
contact. The implementable fixes are therefore: a per-face crop re-detection pass, identity-based (ArcFace)
assignment rather than geometric assignment, and raising the NMS IoU threshold for faces only.

### Cited Findings
- The NMS threshold trade-off, stated plainly: "If the IoU threshold is set too high, the suppression may not be
  sufficient, some unnecessary predicted bounding-boxes may still be kept. If the IoU threshold is set too low,
  multiple true positives may be merged together" —
  [Springer, Neural Computing & Applications](https://link.springer.com/article/10.1007/s00521-022-07469-x)
- **Soft-NMS** does not delete overlapping neighbours; it decays their scores as a function of overlap, so no box is
  removed outright, at **the same computational complexity as traditional NMS** —
  [Soft-NMS, ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.pdf)
- The Gaussian decay variant penalises high-overlap boxes more strongly than the linear one —
  [Soft-NMS, ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.pdf)
- On **CrowdHuman**, Soft-NMS improved on baseline NMS at IoU 0.5, though it still trailed a hashing-based method;
  that paper states "NMS is clearly not suitable for crowded detection" —
  [Learning Pairwise Relationship for Multi-object Detection in Crowded Scenes (arXiv 1901.03796)](https://arxiv.org/pdf/1901.03796)
- On the dense **PETS** dataset Soft-NMS underperformed a pairwise method; the authors suspect "both of the VOC2007
  and COCO dataset used by Soft-NMS is relative sparse and contains very few crowded cases" —
  [arXiv 1901.03796](https://arxiv.org/pdf/1901.03796)
- **Adaptive-NMS** varies the threshold with local density: "In densely crowded places, the NMS threshold is larger
  to obtain higher Recall, and where the crowd is sparse, NMS chooses a small threshold" —
  [Adaptive NMS (arXiv 1904-era, via search)](https://arxiv.org/abs/1704.04503v2)
- **One proposal, multiple predictions** is the crowd-detection alternative that sidesteps NMS by letting a single
  proposal emit several boxes —
  [Detection in Crowded Scenes (arXiv 2003.09163)](https://arxiv.org/pdf/2003.09163)
- There is a face-specific NMS variant: **Inverted NMS** "for more accurate and neater face detection" —
  [Inverted NMS (arXiv 2305.10593)](https://arxiv.org/pdf/2305.10593)
- Relevant mechanics from this pipeline's own ecosystem: FaceFusion's `face_detector.py` performs **no NMS at all**
  and, in `many` mode, concatenates multiple detectors' boxes **without cross-detector dedup** — so a union
  strategy will produce duplicate boxes on touching faces unless the consumer dedups —
  [FaceFusion face_detector.py (mirror)](https://huggingface.co/spaces/camikz/fusionface/blob/main/facefusion/face_detector.py)

### Inferences
- **Raise the face NMS IoU threshold and verify the suppression path (my recommendation).** Two kissing faces can
  genuinely have box IoU of 0.3–0.5. With the common 0.4 NMS IoU, the lower-scoring face is deleted outright —
  which is one mechanism that produces `det_faces_avg` below 1.0 on the contact frames. Set face NMS IoU to
  **0.55–0.65**, and accept the duplicate boxes that follow, because you have ArcFace to resolve them. If you prefer
  not to raise it, use **Soft-NMS with Gaussian decay (sigma ≈ 0.5)** — the ICCV source states it costs the same as
  hard NMS, so this is free on CPU.
- **The log supports a touching-faces failure (my inference).** `ID-WHY refusals per slot` is dominated by
  `not_touching` (298 and 314) and `reads_nobody_else`, and `occ_cut=191/1935` with OCCLUSION-NET firing on 1078 of
  1935 face-frames. Combined with `max=3` detected faces (a merged/ghost box between two real ones is a classic
  crowded-NMS artefact), the contact segment is where geometry is most often being carried rather than measured.
- **Per-face crop re-detection is the strongest fix and fits the budget (my recommendation).** On any frame where
  the full-frame pass yields fewer faces than there are live tracks, for each unmatched track crop the
  Kalman-predicted box expanded 2.0x, resize to 256x256, and run SCRFD on that crop with NMS effectively disabled
  (`top_k=1`, take the highest-scoring box whose centre lies in the inner half of the crop). Two advantages: the
  other face is largely cropped away so it cannot suppress this one, and the face-to-frame ratio lands in the range
  the #1518 data says SCRFD-bnkps handles well. Cost ≈ 110 ms per unmatched track at 256x256 (my estimate, scaled
  from the 671 ms/640x640 figure in the log) — inside the 0.1–0.3 s/face budget.
- **Assign by identity, not by geometry, during contact (my recommendation).** When box IoU between candidates
  exceeds ~0.3, do not let IoU/Hungarian decide the assignment; compute ArcFace embeddings for both candidates and
  assign by cosine similarity to each track's gallery, requiring a margin (e.g. best − second-best ≥ 0.08) before
  committing. This is the only mechanism that prevents the "keypoints from one face landing on the other" failure,
  because geometrically the two hypotheses are near-indistinguishable. The pipeline already has a gallery, so this
  is a routing change rather than new compute.
- **Guard against cross-face landmark contamination (my recommendation):** after 2d106det, reject the result if the
  landmark centroid has moved more than ~0.4x the inter-ocular distance relative to the track's prediction, or if
  the landmark bounding box overlaps the *other* track's box by more than ~0.5. Re-run on a tighter crop instead of
  accepting.

### Gaps
- **No source evaluates NMS variants on faces in contact.** CrowdHuman/PETS are pedestrians; the face-specific
  Inverted-NMS paper was not fetched, so I cannot report its numbers or whether it addresses overlap at all.
- I found **no published NMS IoU threshold recommendation for face detection**; 0.55–0.65 above is my
  recommendation derived from the stated trade-off, not a sourced value.
- SCRFD's own NMS IoU threshold (as used for WIDER FACE evaluation) could not be read, because the paper was
  unfetchable from this session.
- No source found on keypoint cross-assignment between touching faces.

---

## Q6. When a detection's keypoints disagree with the track: reject or blend?

### Takeaway
Hard rejection is the classical approach and is what DeepSORT does — it gates associations at a **95% chi-square
confidence level, threshold 9.4877 for a 4-dimensional measurement** — but that gate exists to prevent *wrong
associations*, not to discard the *geometry* of a correctly associated face. For this pipeline, rejecting 16% of
keypoint sets and painting from carried geometry is converting a measurement problem into a flicker problem;
robust down-weighting is the better fit.

### Cited Findings
- DeepSORT gates the Mahalanobis distance "at a 95% confidence interval computed from the inverse χ²
  distribution"; "for our four dimensional measurement space the corresponding Mahalanobis threshold is
  t(1)=9.4877" — [DeepSORT (arXiv 1703.07402)](https://arxiv.org/pdf/1703.07402)
- The gate is a binary admissibility indicator, `b_{i,j}^{(1)} = 1[d^{(1)}(i,j) ≤ t^{(1)}]`, and motion **and**
  appearance gates must both pass, with the final cost a weighted sum of the two metrics —
  [DeepSORT (arXiv 1703.07402)](https://arxiv.org/pdf/1703.07402)
- ByteTrack's design is the explicit counter-argument to discarding weak measurements: keeping low-confidence boxes
  and matching them against the motion prediction "correctly recovered" occluded objects that a thresholding
  tracker loses — [ByteTrack, ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf)
- Fixed thresholds in this role are known to be brittle: an adaptive-confidence-threshold variant of ByteTrack
  exists precisely because a constant cut is suboptimal —
  [arXiv 2312.01650](https://arxiv.org/pdf/2312.01650)
- A production landmark pipeline uses flow error as a *continuous* quality signal (skip the network when flow error
  is low) rather than a binary accept/reject —
  [US 12,632,896](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12632896)
- OC-SORT's position is that a better motion model, not measurement rejection, is what carries a track through
  occlusion and non-linear motion — [OC-SORT (arXiv 2110.06864)](https://arxiv.org/abs/2110.06864v2)

### Inferences
- **Separate the two decisions (my core recommendation).** "Is this detection the same person as this track?" is an
  *association* question and deserves a hard gate (Mahalanobis / chi-square, as DeepSORT does). "Should I use this
  detection's keypoints to paint this frame?" is a *fusion* question and should almost never be answered with a
  hard reject, because the fallback — carried/interpolated geometry — is itself the flicker source the user is
  reporting. The current `kps_rejected=361` (16%) is the second question being answered with the first question's
  tool.
- **Use robust (Huber) weighting instead of veto (my recommendation, with concrete values).** Compute the
  normalised innovation `d = sqrt((z - Hx)^T S^-1 (z - Hx))`. With 2 keypoints' worth of coordinates (4 dof) the
  95% chi-square quantile is 9.49 (√ = 3.08) and the 99% quantile is 13.28 (√ = 3.64) — the 9.4877 figure is
  DeepSORT's own and the 4-dof identification is stated in that paper. Then:
  - `d ≤ 3.1`: accept the measurement at full weight.
  - `3.1 < d ≤ 6.0`: accept with Huber down-weighting `w = 3.1 / d` (inflate the measurement covariance by
    `(d/3.1)^2`). The face still moves toward the measurement, just less far — no frame is painted from pure
    extrapolation.
  - `d > 6.0`: treat as an association failure (likely the *other* face), do not fuse, and trigger a crop
    re-detection for that track.
  The 3.1 / 6.0 split and the Huber form are my recommendation; Huber-robust Kalman updating is standard practice
  but I did not find a face-tracking source that publishes these cut points.
- **Gate per keypoint, not per detection (my recommendation).** Rejecting all 5 keypoints because one is wrong
  throws away good information — which is what happens when a hand covers one eye. Compute per-point innovations,
  down-weight only the offending points, and require ≥3 of 5 surviving before fitting the alignment transform.
- **Make the veto's consequence cheap (my recommendation).** Today a veto means painting from carried geometry.
  Change it so a veto means "spend 110 ms on a crop re-detection" (Q5) and only fall back to carried geometry if
  that also fails — and when you do carry, hold the *previous frame's painted result* rather than re-painting from
  extrapolated geometry, since a held frame reads as stillness and an extrapolated paint reads as a jump.
- **ByteTrack's lesson applies directly to the veto (my inference):** the pipeline's `kps_rejected` and the gap
  between `raw_faces=1960` and `embeds=1325` are the same class of discarded evidence ByteTrack showed is worth
  keeping. Pass weak measurements through a motion-prediction match before discarding them.

### Gaps
- I found **no paper on measurement rejection vs robust fusion for facial keypoints specifically**; the robust-Kalman
  / Huber-gating material above is general estimation practice applied by me to this problem, and the only sourced
  numeric gating threshold is DeepSORT's 9.4877 at 4 dof.
- No source quantifies how often a chi-square gate at 95% rejects *valid* face measurements during rapid motion
  (i.e. the false-reject rate that produces 16% `kps_rejected`).
- Mahalanobis gating assumes a calibrated innovation covariance `S`; no source gives measurement-noise values for
  SCRFD keypoints (e.g. in pixels or in units of inter-ocular distance), so `S` must be estimated empirically from
  your own footage. That calibration is the prerequisite for any of the thresholds above to mean what they say.

---

## Cross-cutting gap: network restrictions during this research
`arxiv.org`, `www.arxiv.org`, `ar5iv.arxiv.org`, `ar5iv.labs.arxiv.org` and `ibug.doc.ic.ac.uk` **all failed DNS
resolution** from this session, so the SCRFD, DeepSORT, OC-SORT, FAB and Jitter-loss papers could only be read via
search-engine text extraction, not direct fetch. Quotations attributed to those arXiv URLs above come from that
extraction and should be re-verified against the PDFs before being treated as exact. `openaccess.thecvf.com`,
`ecva.net`, `link.springer.com`, `github.com`, `huggingface.co` and `cristal.univ-lille.fr` were reachable, and
findings cited to those hosts are from fetched or search-extracted text on reachable primary pages.
