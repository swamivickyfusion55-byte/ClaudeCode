# Reliability and failure modes of track-level identity binding in a two-person face-swap pipeline

**Provenance note for the report writer.** Pages I fetched and read directly: the
VisoMaster-Fusion user manual, the visomaster-mcp `face-matching.md`, the
`yelaman1x9/face-biometrics` README, roop-ultimate PR #9 and PR #23, and the DanceTrack
arXiv abstract. Figures marked *(search summary)* come from search-result extraction where
the underlying page was a binary PDF I could not read as text, or a host that does not
resolve from this session. Hosts that did **not** resolve and would need to be allowed in
the session network settings if the writer wants them verified:
`tsapps.nist.gov`, `dancetrack.github.io`, `trackers.roboflow.com`, `repository.fit.edu`,
`www.semanticscholar.org`. Where a number is my own estimate it is labelled
**[my estimate]**.

---

## Q1. Identity switches in multi-object tracking: how often, and when?

### Takeaway
Appearance-based association degrades catastrophically — not gracefully — exactly in the
regime this pipeline lives in (similar-looking, heavily interacting, non-rigidly moving
subjects). The best single transferable number is the DanceTrack-vs-MOT17 gap: the same
trackers drop from IDF1 ≈ 0.79 on MOT17 pedestrians to IDF1 ≈ 0.44–0.55 on DanceTrack,
and the DanceTrack authors attribute the drop to association, not detection. ID switches are
concentrated at occlusion and crossing, which is the kissing/cheek-to-cheek case.

### Cited Findings
- DanceTrack was built specifically from "group dance videos with similar-looking humans,
  diverse motion and extreme articulation", and the authors report a "significant
  performance drop on DanceTrack" relative to existing benchmarks for several
  state-of-the-art trackers — [DanceTrack abstract (arXiv 2111.14690v2)](https://arxiv.org/abs/2111.14690v2)
- The DanceTrack paper's framing is that detection is not the bottleneck: the drop is in
  association (HOTA, IDF1 and AssA all fall), and the dataset is deliberately designed so
  that trackers must "rely less on visual discrimination and more on motion analysis" —
  [DanceTrack abstract](https://arxiv.org/abs/2111.14690v2); results tables *(search summary of the PDF, which I could not read as text)* — [DanceTrack PDF](https://arxiv.org/pdf/2111.14690)
- DanceTrack **test** set, original paper, shared YOLOX detections: ByteTrack 47.7 HOTA /
  53.9 IDF1; OC-SORT 55.1 HOTA / 54.6 IDF1 *(search summary)* — [DanceTrack PDF](https://arxiv.org/pdf/2111.14690)
- DanceTrack **validation**, Roboflow `trackers` library PR: ByteTrack 50.5 HOTA,
  OC-SORT 52.3 HOTA, BoT-SORT (without camera motion compensation) 54.0 HOTA; IDF1
  OC-SORT 52.0, BoT-SORT 53.6 *(search summary)* — [roboflow/trackers PR #608](https://github.com/roboflow/trackers/pull/608)
- A separate Ultralytics benchmark on a DanceTrack split: BoT-SORT 44.35 IDF1 / 46.89 HOTA;
  ByteTrack 41.15 IDF1 / 40.33 HOTA; OC-SORT 42.30 IDF1 / 40.64 HOTA *(search summary; split not clearly labelled)*
  — [ultralytics PR #27617](https://github.com/ultralytics/ultralytics/pull/27617)
- For contrast, BoT-SORT on **MOT17** is reported at ≈64.6 HOTA / 79.5 IDF1 in a
  comparison table *(search summary; the snippet-level sources mixed MOT17 and DanceTrack
  columns, so treat the exact figure as indicative)* — [OA-SORT (arXiv 2603.06034)](https://arxiv.org/pdf/2603.06034)
- Raw ID-switch counts on MOT17 **test**, public detections: StrongSORT++ ≈ 770 IDSw
  *(search summary)* — [OccluTrack (arXiv 2309.10360)](https://arxiv.org/pdf/2309.10360)
- On the MOT17 **ablation/validation** split, a baseline StrongSORT is reported at 296 IDSW,
  reduced to 206 by an occlusion-aware appearance-template update *(search summary)* —
  [Adaptive Appearance Template Updating, Electronics 2025](https://www.mdpi.com/2079-9292/15/14/3151)
- Other MOT17 StrongSORT IDSW figures in the literature range ≈ 243–647 depending on split,
  detector and condition, i.e. the same tracker is reported across a ~3× range *(search summary)*
  — [ReSORT, Applied Sciences](https://www.mdpi.com/2076-3417/16/22/11445/pdf)
- Occlusion is named as the mechanism: sources describe StrongSORT's embeddings as "often
  fail[ing] under heavy occlusion, leading to increased identity switch errors" *(search summary)*
  — [OccluTrack](https://arxiv.org/pdf/2309.10360)
- A 2026 generative-tracker preprint states that appearance-based association "fails by
  design" on DanceTrack and that failure concentrates with crowd density: IDF1 0.18–0.33 for
  videos with 14–25 people vs 0.40–0.86 for 4–9 people *(preprint, unreviewed)* —
  [arXiv 2607.17120](https://arxiv.org/html/2607.17120v1)
- A generic ReID encoder is reported to stay *below* plain BoT-SORT on DanceTrack, and
  seed-to-seed variance on DanceTrack reached 1.54 HOTA *(search summary; host
  `trackers.roboflow.com` does not resolve from this session)* — [Roboflow trackers ReID guide](https://trackers.roboflow.com/latest/guides/reid/)

### Inferences
- The MOT17 → DanceTrack IDF1 drop (≈0.79 → ≈0.44–0.55) is the single most honest proxy
  available for "two people in contact, similar framing, fast non-rigid motion". It says
  that in this regime roughly **a third to a half of identity-consistent association is lost**
  relative to easy pedestrian footage. **[my estimate]** For two faces in contact, the
  per-contact-event switch risk is better modelled as "double-digit percent per crossing"
  than as "a few switches per thousand frames".
- Transferability caveat in the pipeline's favour: DanceTrack has 4–25 subjects; this
  pipeline has exactly two, with a known gender difference and a built gallery. The
  combinatorics are far smaller, so the absolute switch rate should be much lower than
  DanceTrack's. Transferability *against* the pipeline: DanceTrack tracks whole bodies,
  which carry clothing colour as a cue; a tight face crop during a kiss has almost no
  appearance cue left, and the two boxes can overlap heavily.
- IDSW counts are not portable. Any threshold or acceptance criterion derived from a
  published IDSW number is only meaningful alongside its split and detector; the 3× spread
  in StrongSORT MOT17 figures makes that concrete.

### Gaps
- **No source measures ID switches for two faces in physical contact.** I found no face-level
  (as opposed to body-level) tracking benchmark with occlusion/crossing breakdowns.
- I could not find a published breakdown of *what fraction* of ID switches occur during
  occlusion or crossing versus other causes. Sources assert the mechanism qualitatively; none
  I could read quantifies the split.
- The DanceTrack results tables could not be read directly (binary PDF); the HOTA/IDF1
  figures above are search-extracted and should be re-verified against the paper or the
  leaderboard before being printed as primary numbers.

---

## Q2. The catastrophic case: two similar-looking people (impostor distribution)

### Takeaway
For exactly this stack — SCRFD `det_10g` + ArcFace `w600k_r50`, i.e. `buffalo_l` — a
measured 55-million-pair impostor study puts cosine **0.257 at FMR 1e-4** and **0.203 at
FMR 1e-3**. A 0.40 floor is therefore *far* out in the impostor tail (better than 1e-5,
which sits at 0.314), and a 0.28 floor is roughly a 1-in-10,000 impostor acceptance rate.
But the tail is heavy and non-Gaussian: 121 impostor pairs out of 55M exceeded cosine 0.510,
with the highest genuine-impostor score at 0.961 — so no threshold makes a true
doppelgänger safe.

### Cited Findings
- Measured on the exact stack (`SCRFD det_10g` + `ArcFace w600k_r50`, both from InsightFace
  `buffalo_l`), LFW, 14,497 genuine pairs and **54,926,906 impostor pairs**:
  | FMR target | cosine ≥ | FRR | TAR | impostor pairs above |
  |---|---|---|---|---|
  | 1e-2 | 0.145 | 0.06% | 99.94% | 549,270 |
  | 1e-3 | 0.203 | 0.08% | 99.92% | 54,927 |
  | 1e-4 | 0.257 | 0.12% | 99.88% | 5,493 |
  | 1e-5 | 0.314 | 0.21% | 99.79% | 550 |
  | 1e-6 | 0.618 | 26.30% | 73.70% | 55 |
  EER 0.083% at cosine 0.207 — [yelaman1x9/face-biometrics](https://github.com/yelaman1x9/face-biometrics)
- The same study reports the **impostor tail**: 121 impostor pairs scored above cosine 0.510
  (the score 95% of genuine pairs beat), arising from only 43 identity pairs; two pairs
  scored exactly 1.000 (duplicate images); the highest non-duplicate impostor scores were
  **0.961, 0.817, 0.813, 0.805** — [face-biometrics](https://github.com/yelaman1x9/face-biometrics)
- The study sets its "certifiable" FAR floor at 1e-5 and refuses to certify a threshold below
  that — i.e. the author considers a cosine beyond ≈0.314 to be unmeasurable with 55M pairs —
  [face-biometrics](https://github.com/yelaman1x9/face-biometrics)
- **Alignment matters more than the threshold.** Same detector and recogniser, landmark-aligned
  crop vs bare bounding-box crop: EER 0.08% vs 1.47%; TAR@FMR 1e-3 99.92% vs 95.93%;
  TAR@FMR 1e-5 99.79% vs **82.52%** — [face-biometrics](https://github.com/yelaman1x9/face-biometrics)
- **Face selection matters too**: choosing the largest face in frame gives EER 4.53%; choosing
  the face nearest the centre gives 0.083% — [face-biometrics](https://github.com/yelaman1x9/face-biometrics)
- **Open-set penalty**: reusing the 1:1 threshold (0.2573) against a 4,000-identity gallery
  gives 28.68% FPIR; a threshold solved for the gallery size gives 3.38%. A 998-identity
  gallery requires 0.3138 where 1:1 required 0.2573 —
  [face-biometrics](https://github.com/yelaman1x9/face-biometrics)
- Independent calibration on CASIA-WebFace gives ArcFace cosine thresholds of
  0.1989 ± 0.0002 @ FMR 1e-3, **0.2539 ± 0.0004 @ 1e-4**, 0.3108 ± 0.0011 @ 1e-5,
  0.5483 ± 0.0166 @ 1e-6 — agreeing with the LFW figures above to within ~0.005 at 1e-3/1e-4
  — [arXiv 2612.38662](https://arxiv.org/html/2612.38662)
- A third calibration, following Frontex guidance, sets ArcFace cosine **0.25 at FMR = 0.1%**
  on LFW — [On the Applicability of Synthetic Data for Face Recognition (arXiv 2104.02815)](https://arxiv.org/html/2104.02815)
- NIST tested twins specifically (FRVT Part 9A / NIST IR 8439): many algorithms "produce high
  false match rates when comparing images of identical and same-sex fraternal twins", measured
  at a threshold tuned to 1-in-10,000 FMR for unrelated people; NIST's stated goal is a twin
  FMR that is only a small multiple of the unrelated rate *(search summary; `tsapps.nist.gov`
  does not resolve from this session)* — [NIST IR 8439](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=934912);
  ongoing programme at [NIST FRTE Twins Demonstration](https://pages.nist.gov/frvt/html/frvt_twins_demonstration.html)
- A secondary blog citing NIST's twins table reports that across 981 algorithms a median
  identical twin was accepted as the same person 99.3% of the time and a same-sex fraternal
  twin 74.3% of the time at the 1-in-10,000 setting. **This is a blog, not NIST, and I could
  not verify it against the report** — [fotobee blog](https://fotobee.in/blog/how-accurate-is-face-recognition)
- **What the gender gate buys:** impostor pairs in which one image is gender-misclassified
  "have a better impostor distribution than pairs in which both images are classified
  correctly, and so are less likely to generate a false match error"; such pairs are
  "less than 2%" of all impostor pairs *(search summary)* —
  [Does Face Recognition Error Echo Gender Classification Error? (arXiv 2104.13803v1)](https://arxiv.org/abs/2104.13803v1)
- **Counter-evidence on the gender gate:** a follow-up thesis finds that for all demographic
  groups except African-American male, non-mated pairs containing a gender-misclassified image
  have a *higher* FMR against their **ground-truth** gender than against the wrongly assigned
  gender *(search summary; `repository.fit.edu` does not resolve)* —
  [Vela Achu thesis, FIT](https://repository.fit.edu/etd/879/)
- Impostor distributions are demographically non-uniform: the female impostor distribution is
  reported as shifted toward higher similarity scores than the male one, so a fixed global
  threshold yields different FMRs per group *(search summary; I did not open the PDF)* —
  [Gendered Differences in Face Recognition Accuracy (arXiv 2112.14656)](https://arxiv.org/pdf/2112.14656);
  see also [Exploring Causes of Demographic Variations (arXiv 2304.07175)](https://arxiv.org/pdf/2304.07175)

### Inferences
- Mapping to the pipeline's thresholds, using the measured `buffalo_l` curve:
  **0.40 ≈ between FMR 1e-5 and 1e-6** — i.e. stricter than NIST's usual 1e-4 operating point.
  **0.28 ≈ FMR 1e-4 to 3e-5.** **0.18 ≈ FMR 2e-3 to 5e-3** **[my estimate, interpolated between
  the 0.145/1e-2 and 0.203/1e-3 rows]**. So the current picker floor of 0.18 is roughly a
  1-in-300 impostor acceptance rate per comparison and the gallery floor of 0.40 is roughly
  1-in-100,000 — a ~300× gap between the two gates in the same pipeline.
- **The gallery floor of 0.40 is the likely cause of the observed refusals, not an impostor
  risk.** At 0.40 the LFW genuine FRR is between 0.21% and 26.3%; on *frontal, well-lit,
  high-quality* LFW pairs. A kissing/profile/motion-blurred face is far off-distribution from
  LFW, so the effective genuine rejection rate at 0.40 on these frames is plausibly tens of
  percent — consistent with the reported 300 and 344 frames rejected by the relative-similarity
  floor. **[my estimate]**
- **The gender gate is worth much less than it looks.** The only directly relevant source
  (2104.13803) says cross-gender-*error* impostor pairs are a small fraction and *less* likely
  to false-match, and the follow-up thesis partly contradicts even that. Critically, the
  pipeline's gender gate is a *gender classifier* decision, and on a kissing/profile/blurred
  frame the gender classifier is itself unreliable, so the gate is weakest precisely when it
  is most needed. **[my estimate]** For two opposite-gender adults, a *correctly* applied
  gender gate probably removes most of the lookalike-impostor mass, but it provides no
  protection at all against the real failure mode here, which is not "impostor similarity is
  high" but "the box/track moved onto the other face".
- The alignment figures (TAR@1e-5 dropping 99.79% → 82.52% with a bad crop) and the face-selection
  figures (EER 0.083% → 4.53%) say the dominant controllable error source in this stack is
  **crop/landmark quality, not the threshold**. During a kiss, landmark quality is exactly what
  degrades. This argues that a per-frame identity *veto* evaluated on a degraded crop is
  measuring crop quality more than identity.
- Opposite-gender adults are not twins. The NIST twins numbers are the worst case and do **not**
  apply; they are useful only to establish that thresholds cannot solve genuine lookalikes.

### Gaps
- **No ArcFace impostor figures split by same-gender vs cross-gender pairs.** The face-biometrics
  study explicitly declines to measure demographics because "LFW carries no reliable attributes".
  The gender-gate literature I found measures gender-*misclassification* pairs, which is a
  different (and rarer) population than "two correctly-classified people of different genders".
  So I cannot quantify how much the gender gate actually buys.
- No impostor mean/standard deviation reported — only the quantile/threshold table and the tail
  counts — so I cannot give a parametric estimate of FMR at arbitrary thresholds.
- The NIST twins report itself could not be fetched; all twins numbers here are second-hand.
- `face-biometrics` is a single-author GitHub project, not peer-reviewed. Its methodology
  (LFW, 10 images/identity cap) is stated and its numbers agree closely with the independent
  CASIA calibration at 1e-3/1e-4, which raises confidence, but it should be labelled as such.

---

## Q3. Safeguards used in production to stop a wrong-identity paint

### Takeaway
The shipped tools do **not** use a high per-frame similarity floor as the primary safeguard.
The two designs I could read in detail (VisoMaster-Fusion and the roop-ultimate fork) both use
a *permissive* floor plus a **margin/best-match rule** — a face is painted only if this target
is the best claimant for it and no rival contests it — and both then add tracking for identity
persistence and an explicit "withhold and leave the original" path. The margin rule is the
single highest-value safeguard and costs no extra ArcFace passes.

### Cited Findings
- **VisoMaster-Fusion** (read directly): similarity threshold is a 1–100 filter, **default 60**,
  "higher values are stricter, so only very close matches are swapped". Detection and matching
  run **on each frame**. A `Recognition Model` is used during matching to decide which detected
  face corresponds to which source card. `Swap Input Face only once` limits each input face to
  its **best match**; the alternative swaps "every match above the threshold". Tips recommend
  **80 or higher** when only one face should be swapped. `Scan for Issues` flags frames where
  detection or matching fails, with Prev/Next Issue stepping —
  [VisoMaster-Fusion user manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- VisoMaster-Fusion ships **ByteTrack** to give each face "a consistent ID across frames, so the
  correct card settings stay with the same person through brief exits and overlaps", with
  tunable `Track Threshold` (min detection score to start a track), `Match Threshold` (how
  closely a detection must match an existing track) and `Track Buffer (Frames)` (how long a
  track survives after the face disappears). The manual does **not** give default values for
  these — [VisoMaster-Fusion user manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- **The scale conversion** (read directly): Fusion scores a match as `50 + 50 × cosine`, so the
  default slider 60 is **cosine 0.20**, and slider 75 is **cosine 0.50** —
  [visomaster-mcp face-matching.md](https://github.com/jrajasekera/visomaster-mcp/blob/main/docs/explanation/face-matching.md)
- **Measured effect of the margin rule** (read directly): `SwapOnlyBestMatch` swaps, for each
  target, only the highest-scoring face among those whose *best* match is that target and which
  meet the threshold. On a two-person test clip it "removed every non-target swap at threshold
  60 while keeping the target swapped on **every frame**". Raising the threshold to 75
  (cosine 0.50) gave the same result, "but best match achieves it without requiring the target
  itself to reach a higher score". The adapter **enables it by default** —
  [visomaster-mcp face-matching.md](https://github.com/jrajasekera/visomaster-mcp/blob/main/docs/explanation/face-matching.md)
- The same page states the limit of the margin rule: "Best match cannot stop a look-alike from
  being swapped in frames where the target does not appear", and the only remedy offered there
  is raising the threshold —
  [visomaster-mcp face-matching.md](https://github.com/jrajasekera/visomaster-mcp/blob/main/docs/explanation/face-matching.md)
- **FaceFusion**: `--reference-face-distance` defaults to **0.6** (i.e. cosine acceptance 0.40),
  described as the similarity measure between the reference face and target faces, normalized
  to a 0–1 range in the changelog *(docs mirror)* — [FaceFusion docs mirror](https://docingest.com/docs/docs.facefusion.io);
  the default is confirmed in mirrored copies of `program.py` *(unofficial forks)* —
  [HF mirror of facefusion/program.py](https://huggingface.co/spaces/wsj1995/facefusion/blob/main/facefusion/program.py)
- FaceFusion third-party guidance: wrong-face swapping in multi-person media is a known issue,
  traced to "selector mode, ordering, or reference identity"; a face index beyond the detected
  list is **clamped to the last face** in 3.9.0; reference distance "controls matching
  tolerance, not face quality" and should be changed in small steps with the reference frame
  held fixed *(third-party blogs, not official)* —
  [magichour guide](https://magichour.ai/blog/how-to-use-facefusion); [facefusion.co guide](https://www.facefusion.co/how-to-install-and-use-facefusion)
- **Deep-Live-Cam** had a video-path bug where each frame was swapped using face detection from
  a *different* frame, on the default path (without `--map-faces` / `--many-faces`) —
  [Deep-Live-Cam PR #1999](https://github.com/hacksider/Deep-Live-Cam/pull/1999)
- **roop-ultimate PR #9** (single-author fork; read directly) ships, by its own description:
  per-frame track binding; "a match with no rival binds"; "contested matches stay withheld" and
  "rivals whose track is bound to someone else count against a match"; "a look-alike never takes
  the source on a single closer frame" with near-ties listed for review; "overlapping faces that
  each read as the other's track swap back to their own"; a track bound to an unselected person
  cannot take a selected person's source; a detected **cut or backwards seek clears the live
  face tracker**; "when identity is uncertain, the face is not swapped — its original pixels are
  restored, and a receipt is published for each unpainted face"; disjoint boxes never count as a
  match; hidden heads are refused as swap-eligible; the render is refused if the recogniser
  changes after matching —
  [roop-ultimate PR #9](https://github.com/rishabh4496/roop-ultimate/pull/9)
- **roop-ultimate PR #23** (read directly) adds an output-sanity gate rather than an identity
  gate: NaN/Inf output, all-black face, or wrong-size output cause the **original face to be
  kept** instead of raising; a broken model mask is dropped but the good swap is still pasted.
  Validation cost is **0.16 ms per 256 px face versus ~22 ms for the swap itself** —
  [roop-ultimate PR #23](https://github.com/rishabh4496/roop-ultimate/pull/23)

### Inferences
- **Mapping these safeguards onto the question the reader is deciding:**
  | Safeguard | Shipped by | Numbers | Extra ArcFace passes |
  |---|---|---|---|
  | Permissive floor + margin ("best match") | VisoMaster-Fusion (`Swap Input Face only once`), visomaster-mcp (default on), roop-ultimate ("no rival binds") | floor cosine 0.20 default; margin removed *all* non-target swaps on a 2-person clip | **zero** — both faces are already embedded for matching |
  | High floor instead of margin | FaceFusion (0.40), VisoMaster tip (slider 80 ≈ cosine 0.60) | 0.40 ≈ FMR <1e-5 on `buffalo_l` | zero, but costs recall |
  | Track-level ID persistence | VisoMaster-Fusion (ByteTrack), roop-ultimate | thresholds not documented | zero |
  | Reset binding at cuts / backward seeks | roop-ultimate | — | zero |
  | Withhold on contest → leave original | roop-ultimate | — | zero |
  | Output sanity gate (NaN/black/size) | roop-ultimate | 0.16 ms/face | zero |
  | Per-frame full re-authorisation (current pipeline) | *no tool I found does this* | — | 1 per face per frame ≈ 200 ms |
- The margin rule is strictly better than a floor for the two-person case and is **free on
  CPU**: both faces must be embedded anyway to decide who is who, so "is A closer to person-1
  than B is?" and "does person-2 claim this face more strongly?" add no forward passes. By
  contrast the pipeline's *relative-similarity floor* is a floor, not a margin, and it is the
  gate reported as rejecting 300 and 344 frames.
- **No tool I examined re-authorises identity per frame as a veto.** VisoMaster does run
  recognition per frame, but it uses it to *assign*, resolved by best-match — appearance creates
  the binding, it does not refuse it. This is consistent with the prior round's BoT-SORT finding
  (`dists = min(iou, emb)`), reached independently from product code.
- `Track Buffer (Frames)` is the knob that directly controls the blast radius of a wrong binding
  (see Q4) and VisoMaster exposes it without documenting a default — a sign that even shipped
  tools treat this as unspecified.
- roop-ultimate's self-reported 1,347/1,347 faces swapped with no wrong source was obtained on
  eight **synthetic scenes made by moving still photographs**, and the PR itself lists "how often
  the look-alike rule leaves a real person unswapped on long clips" as *not verified*. That is
  precisely the failure the reader is looking at. The number should not be read as a field result.

### Gaps
- **No published false-paint rate for any face-swap tool.** No tool ships a measured
  "wrong-identity paint per 1,000 frames" figure; the closest is roop-ultimate's self-reported
  zero on synthetic data.
- VisoMaster's ByteTrack `Track Threshold` / `Match Threshold` / `Track Buffer` **defaults are
  not documented** in the manual, and I did not read the source.
- I found **no evidence** of hysteresis (different thresholds for binding vs breaking) being an
  explicit, documented feature in any face-swap tool. roop-ultimate's "a look-alike never takes
  the source on a single closer frame" is the nearest thing, and no number is given.
- I found **no evidence** of any face-swap tool explicitly suspending identity re-evaluation
  during contact/overlap. roop-ultimate's "overlapping faces that each read as the other's track
  swap back to their own" is a *correction* at overlap, not a suspension.
- I could not confirm whether FaceFusion's official docs recommend a different distance for
  multi-person video; the official docs host served only through a mirror.

---

## Q4. What coasting costs when the track itself is wrong

### Takeaway
I found **no source that measures how long a wrong-identity binding persists in a face-swap
pipeline**. The structural answer is that the duration is bounded by the track-buffer /
`max_age` parameter plus however long the drifted track keeps matching by IoU — i.e. in the
pipeline's own terms, a single bad binding during a kiss can paint the wrong face for the
remainder of the track, and the community bug reports show that box drift during close contact
is a real, reported phenomenon rather than a theoretical one.

### Cited Findings
- A roop-unleashed bug report: when two target faces are **very close together**, only the left
  face is swapped, "sometimes as a blend of two source faces", and the right face is left
  unchanged; the reporter notes the problem "occurs only when the target faces are very close
  together. Multiple face swapping works correctly when they are farther apart" —
  [Pinokio bug report](https://pinokio.co/apps/github-com-adutchguy-roop-unleashed-wip)
- A face-selection bug in `sd-webui-roop`: "it always chooses the face closest to the left no
  matter what number I put" — i.e. the index-based routing silently binds the wrong person —
  [sd-webui-roop issue #44](https://github.com/s0md3v/sd-webui-roop/issues/44)
- A different project's report of the same class of error: "running the scripts would swap on
  only 1 person's face and in this case, it was the wrong person" —
  [MarekKowalski/FaceSwap issue #26](https://github.com/MarekKowalski/FaceSwap/issues/26)
- Deep-Live-Cam's default video path applied detections from the wrong frame, a whole-render
  class of mis-binding rather than a per-frame one —
  [Deep-Live-Cam PR #1999](https://github.com/hacksider/Deep-Live-Cam/pull/1999)
- Mechanisms that shipped tools use to *bound* the damage: `Track Buffer (Frames)`, which sets
  "how long a track survives after the face disappears"
  — [VisoMaster-Fusion manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md);
  cut and backwards-seek clearing of the live tracker, and the rule that "overlapping faces that
  each read as the other's track swap back to their own"
  — [roop-ultimate PR #9](https://github.com/rishabh4496/roop-ultimate/pull/9)
- Occlusion-aware MOT work exists precisely because appearance templates get poisoned during
  occlusion: an occlusion-aware appearance-template update cut StrongSORT's MOT17 ablation-split
  IDSW from 296 to 206 *(search summary)* —
  [Adaptive Appearance Template Updating](https://www.mdpi.com/2079-9292/15/14/3151)
- A secondary write-up frames the design choice explicitly: "there's an inherent trade-off
  between false positives (swapping the wrong face) and false negatives (missing frames where
  the target appears)" *(secondary commentary)* —
  [starlog on roop](https://starlog.is/articles/developer-tools/s0md3v-roop)

### Inferences
- **The asymmetry the reader should price in.** An unswapped frame is a 1-frame defect that is
  independent across frames. A wrong binding is a *correlated* defect whose length is set by the
  tracker, not by the frame. With DeepSORT-class defaults from the prior round
  (`max_age=30`), a mis-binding survives at least ~30 frames of non-detection and
  indefinitely while IoU keeps matching. On a 1,450-frame clip at ~25 fps **[my estimate]** a
  single mis-binding at a kiss could easily paint 50–300 wrong frames (2–12 s), versus the
  current 298+30 unswapped frames spread thinly across the clip. Measured by *visible defect
  seconds* these are comparable; measured by *noticeability* they are not (see Q6).
- The appearance-template EMA from the prior round (alpha 0.9) is the poisoning channel: if the
  template is updated while the box is on the other person's face, the binding becomes
  self-reinforcing. **[my estimate]** The cheapest guard is to freeze template updates whenever
  the two boxes overlap above some IoU — this costs nothing and is the direct analogue of the
  occlusion-aware template work above.
- The detectors that are cheap and do **not** need an ArcFace pass: IoU between the two tracks,
  box-size ratio and centre displacement per frame, and "both tracks claim the same detection".
  The ones that do need a pass are appearance re-checks. Given ~200 ms per pass on 2 vCPU, a
  re-check on *every* frame for *both* faces is ~400 ms/frame; a re-check only on
  **overlap-exit events** is a handful of passes per clip.

### Gaps
- **No measured persistence distribution.** I found no source reporting how many frames a
  wrong-identity swap typically lasts, in any tool or paper. This is the biggest evidentiary hole
  in the whole assessment.
- No source quantifies box drift during face-to-face contact for SCRFD or any face detector.
- No source gives a false-paint rate as a function of track-buffer length.

---

## Q5. Is there a middle design?

### Takeaway
Yes, and it is already shipped: **VisoMaster-Fusion is exactly the middle design** — ByteTrack
for identity persistence *plus* per-frame recognition that assigns rather than vetoes, resolved
by a best-match margin with a deliberately permissive floor (cosine 0.20). The margin-based
veto ("veto only when the other identity wins") has direct, measured precedent. The
"fade out rather than hard refuse" idea has **no precedent I could find** in any shipped
face-swap tool, and there is a specific reason to distrust confidence-weighted blending.

### Cited Findings
- VisoMaster-Fusion runs "detection and matching ... on each frame" *and* offers ByteTrack so
  "the correct card settings stay with the same person through brief exits and overlaps" — the
  two mechanisms coexist; tracking carries settings, recognition does assignment —
  [VisoMaster-Fusion manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- The margin-only design is measured: with `SwapOnlyBestMatch` at threshold 60 (cosine 0.20),
  "it removed every non-target swap ... while keeping the target swapped on every frame",
  whereas without it "any face above the threshold gets swapped, which caused intermittent swaps
  of the other person". Raising the floor to cosine 0.50 achieved the same correctness but
  required the target to clear a higher bar —
  [visomaster-mcp face-matching.md](https://github.com/jrajasekera/visomaster-mcp/blob/main/docs/explanation/face-matching.md)
- roop-ultimate implements a contest-based veto rather than a floor: "a match with no rival
  binds"; "contested matches stay withheld"; "rivals whose track is bound to someone else count
  against a match"; "a look-alike never takes the source on a single closer frame" —
  [roop-ultimate PR #9](https://github.com/rishabh4496/roop-ultimate/pull/9)
- The nearest thing to a graded/faded paint in the literature is DiffFace, where the mask
  strength "rises gradually rather than staying hard", but this is tied to the diffusion
  timestep — a **schedule, not a confidence signal** —
  [DiffFace (arXiv 2212.13344)](https://arxiv.org/pdf/2212.13344)
- **A specific reason not to use ArcFace similarity as a blend weight**: BlendFace reports that
  "ArcFace underestimates the similarity for swapped images", which "over-guides the
  face-swapping process" — i.e. the identity score on an already-painted or partially-painted
  face is biased low — [BlendFace (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/papers/Shiohara_BlendFace_Re-designing_Identity_Encoders_for_Face-Swapping_ICCV_2023_paper.pdf), [project page](https://mapooon.github.io/BlendFacePage/)
- Simple alpha blending is reported as insufficient on its own because the swapped face must
  also match target lighting and resolution —
  [FaceShifter / Advancing High Fidelity Identity Swapping (CVPR 2020)](https://openaccess.thecvf.com/content_CVPR_2020/papers/Li_Advancing_High_Fidelity_Identity_Swapping_for_Forgery_Detection_CVPR_2020_paper.pdf)
- A cheap non-identity gate has shipped precedent and a measured cost: roop-ultimate's
  `_accept_swap(raw)` output check runs at **0.16 ms per 256 px face** against ~22 ms for the
  swap — [roop-ultimate PR #23](https://github.com/rishabh4496/roop-ultimate/pull/23)

### Inferences
- **The concrete middle design the evidence supports**, with CPU costs:
  1. Bind at track level after confirmation (prior round: DeepSORT `n_init=3`). Zero extra passes.
  2. Replace the 0.18/0.40 *floors* with a **margin**: paint only if this person's gallery
     distance is better than the other person's by a margin; veto only when the other identity
     wins. Zero extra ArcFace passes — the embeddings needed are the same ones. **[my estimate]**
     a margin of ~0.05–0.10 cosine is a reasonable starting point given the 55M-pair curve puts
     0.203→0.257 as a full decade of FMR; this needs tuning on the pipeline's own data, not
     borrowing.
  3. Keep a **cheap continuous veto that is not identity**: IoU between the two tracks, box-size
     ratio, centre displacement. Zero extra passes.
  4. **Freeze appearance-template EMA updates while the two boxes overlap**, so contact cannot
     poison the binding. Zero extra passes.
  5. **Re-verify on events, not on a cadence**: on overlap-exit, on a detected cut, on
     track-recreation. **[my estimate]** on a 1,450-frame two-person clip this is of the order
     of 10–40 ArcFace passes (2–8 s total at 200 ms) rather than ~2,900 passes (~10 min).
     A fixed cadence of every N frames is strictly worse than event-triggered re-verification for
     the same budget, because the risk is concentrated at events.
  6. Keep the output-sanity gate (NaN / black / wrong size) — it is nearly free and catches a
     different failure class.
- **"Fade out rather than hard refuse" has no precedent I could find and is probably a bad idea
  on identity grounds**: a half-painted face during a kiss is a *visible blend of two people*,
  which is the very artefact the roop-unleashed bug report describes as a defect ("sometimes as
  a blend of two source faces"). A short cross-fade is defensible as a *temporal* smoother at
  binding/unbinding boundaries — to avoid a one-frame pop — but not as an expression of identity
  uncertainty. **[my estimate]**
- Because ArcFace scores painted faces as less similar (BlendFace), any re-verification cadence
  must run on the **pre-paint** crop, not on the composited output. Otherwise the safeguard will
  systematically vote to unbind correct bindings.

### Gaps
- **No published design re-verifies identity every N frames with a stated N** in any
  face-swap tool. I found no such cadence documented anywhere.
- **No evidence found** of confidence-weighted alpha fading on identity uncertainty in any
  face-swap paper or tool. A clear negative.
- The margin value used by VisoMaster's `SwapOnlyBestMatch` is "strictly greater than" (pure
  arg-max), not a numeric margin; no tool I found uses an explicit margin threshold.
- I could not read Rope's source; no per-frame threshold details for Rope were found.

---

## Q6. The honest comparison: which failure does the audience notice more?

### Takeaway
I found **no user-facing guidance, tool documentation or community consensus that states which
error is more noticeable**. What the evidence *does* show is which way the tools' defaults err:
every shipped default I found is set for **recall** (permissive floor, cosine 0.20–0.40) with
wrong-paint prevented by a margin rule rather than by a high floor — and all tuning advice is
reactive ("if the wrong person is picked up, raise it"), which presumes the operator is watching.

### Cited Findings
- The trade-off is stated explicitly, though only in secondary commentary: "there's an inherent
  trade-off between false positives (swapping the wrong face) and false negatives (missing
  frames where the target appears)" — [starlog on roop](https://starlog.is/articles/developer-tools/s0md3v-roop)
- **Tool defaults err toward painting.** VisoMaster-Fusion default similarity threshold 60 =
  cosine **0.20**, which on the measured `buffalo_l` curve is only ≈FMR 1e-3 —
  [manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md),
  [scale](https://github.com/jrajasekera/visomaster-mcp/blob/main/docs/explanation/face-matching.md),
  [curve](https://github.com/yelaman1x9/face-biometrics). FaceFusion default reference distance
  0.6 = cosine **0.40** — [FaceFusion docs mirror](https://docingest.com/docs/docs.facefusion.io)
- **Tuning advice is symmetric and reactive**, in both directions: "if a face is not being
  matched, lower Similarity Threshold cautiously; if the wrong person is being picked up, raise
  it" *(search summary of VisoMaster guides)* — [VisoMaster guide](https://visomaster.com/posts/visomaster-ai-face-swap-guide);
  FaceFusion guidance to change reference distance "in small steps ... and inspect both people
  each time" — [facefusion.co guide](https://www.facefusion.co/how-to-install-and-use-facefusion)
- **Tools ship operator review rather than an automatic answer**: VisoMaster's `Scan for Issues`
  flags frames where detection or matching fails and lets the operator step through them
  — [manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md);
  roop-ultimate publishes "a receipt ... for each unpainted face", lists near-ties for review,
  and exposes possibly-missed faces at `/api/quality/exceptions`
  — [PR #9](https://github.com/rishabh4496/roop-ultimate/pull/9)
- Guidance for crowded scenes is to sidestep the decision entirely: "process one face at a time:
  remove the other detections, record, then run the output back through for the next face" —
  [VisoMaster-Fusion manual](https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/user_manual.md)
- When output is broken, roop-ultimate's shipped choice is to **keep the original** rather than
  paint something wrong — [PR #23](https://github.com/rishabh4496/roop-ultimate/pull/23)
- A third-party guide notes that live sessions match faces continuously by similarity rather
  than from a pre-analysed file, making assignment "less stable than a mapped video render"
  *(search summary, unconfirmed for Deep-Live-Cam specifically)* —
  [deepface.cam guide](https://deepface.cam/blog/multiple-face-swap-video-locally/)

### Inferences
- The defaults tell a consistent story that supports the reader's direction of travel: **no tool
  defends against wrong-paint with a strict identity floor.** They default permissive and defend
  with a margin plus operator review. The pipeline's 0.40 gallery floor is stricter than
  FaceFusion's *acceptance* threshold and twice VisoMaster's default — so the current gate is an
  outlier among shipped tools, and the two-thirds-unswapped outcome is the predictable result.
- **[my estimate]** On noticeability: an unswapped face reads as "the effect dropped out" — the
  viewer sees the real person for a moment and the illusion breaks, recoverably. A wrong paint
  reads as a *different* defect: person A's face on person B's head, held for seconds, which is
  both more conspicuous and, in a two-person kissing shot, actively confusing about who is who.
  Because the wrong paint is correlated over time while the unswapped frames are scattered, I
  judge wrong-paint to be the worse defect per *second of defect*. But this is my judgement,
  not a sourced finding, and it is the product call the reader must own.
- Because the correlated-vs-scattered asymmetry is the crux, the decisive mitigation is not the
  threshold at all but **bounding the blast radius**: a short track buffer, a cut/overlap reset,
  and event-triggered re-verification. Those turn a seconds-long wrong paint into a frames-long
  one, at which point the recall gain from dropping the per-frame veto is close to free.

### Gaps
- **No source ranks the two failure modes by viewer noticeability.** No user study, no tool
  documentation, no community poll. A clear "no evidence found".
- No face-swap tool I examined publishes a stated policy ("we prefer to miss rather than
  mis-paint", or the reverse); the closest is roop-ultimate's broken-output behaviour, which is
  about malformed tensors, not identity.
- I found no issue-tracker thread in which users *compare* the annoyance of unswapped frames
  against wrong-person frames, so I cannot report a community consensus.
