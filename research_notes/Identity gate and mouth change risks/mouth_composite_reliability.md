# Reliability and failure modes of compositing the target video's own mouth interior over a swapped face ("mouth mask")

Scope note: this round deliberately did **not** re-derive the algorithms (DLC indices 52–63, `1+2s`, feather `2f+1`; FaceFusion region ids 11/12/13 and the `GaussianBlur(5) -> clip(0.5,1) -> (x-0.5)*2` post-process; BiSeNet class order). Those were established previously and are taken as given. Everything below is about *whether it works*.

**Network limitation:** three promising hosts could not be resolved from this session and must be added to the session's allowed network domains before they can be read: `docs.facefusion.io` (official FaceFusion face-masker docs), `deepwiki.com` (VisoMaster parameter reference), `www.deepfakevfx.com` (the main DeepFaceLab 2.0 guide/XSeg tutorial). Findings attributed to those two sites below come only from search-result extracts, not from the full pages, and are marked as such.

---

## Q1. Does it break the illusion? What do users and maintainers say it fixes and breaks? On or off by default?

### Takeaway
Every shipped implementation is **off by default** and is documented as a fix for *lip-sync credibility*, never for identity; and I found **no independent before/after comparison, review or measurement showing the result looks good** — only promotional/self-descriptive claims from the projects themselves plus a long trail of bug reports that the feature is frequently broken in practice. Treat "it is shipped" and "it looks right" as separate claims; only the first is established.

### Cited Findings
- Deep-Live-Cam default is **off**, verified in source: `mouth_mask: bool = False  # Enable mouth area masking/pasting`, `show_mouth_mask_box: bool = False  # Visualize the mouth mask area (for debugging)`, `mouth_mask_size: float = 0.0  # Mouth mask size (0-100; 0=off, 100=mouth to chin)` — [modules/globals.py](https://raw.githubusercontent.com/hacksider/Deep-Live-Cam/main/modules/globals.py); CLI `--mouth-mask ... action='store_true', default=False` — [modules/core.py](https://raw.githubusercontent.com/hacksider/Deep-Live-Cam/main/modules/core.py)
- Deep-Live-Cam's own README states the purpose in one line only: "**Retain your original mouth for accurate movement using Mouth Mask**", and the CLI help is `--mouth-mask  mask the mouth region`. No quality claim, no guidance, no recommended value — [Deep-Live-Cam README](https://raw.githubusercontent.com/hacksider/Deep-Live-Cam/main/README.md)
- FaceFusion default is **`face_mask_types = box`** — i.e. neither the occluder nor the BiSeNet region mask (the only route to mouth preservation) is on by default: `--face-mask-types ... default = config.get_str_value('face_masker', 'face_mask_types', 'box')` — [facefusion/program.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/program.py)
- A third-party FaceFusion wrapper's documentation warns that region masks are **semantic predictions, not geometry**: "Region masks are semantic predictions: check the actual result around hands, teeth, tongues and piercings," and suggests a region mask of skin + nose + eyes when you want the original mouth, noting that mouth preservation "keeps more of the target identity around the lips" — [hartmark/Facefusion_comfyui](https://github.com/hartmark/Facefusion_comfyui) (search-result extract; unofficial wrapper, not upstream FaceFusion)
- A FaceFusion fork adds an explicit "**Keep original mouth inside**" option to its face-parser mask and ships it **off by default**, described as keeping "the inside of the mouth (teeth, tongue, food) ... as filmed" — [sanjoyingti PR #1, FaceFusion Mobile 0.9.41](https://github.com/sanjoyingti/githubfacefuse/pull/1) (a fork's own PR description — promotional/self-reported, not independent)
- VisoMaster-Fusion ships the equivalent as **"Restore Mouth": "Blends the original mouth back into the swapped face, similar in structure to Restore Eyes"**, via "a configurable elliptical mask" (the wording given for Restore Eyes) with Mouth Blend Amount / Size Factor / Feather Blend / X-Y Radius Factor / X-Y Offset. The manual gives **no numeric ranges, no defaults, no warnings about artifacts or occlusion, and no guidance on when to disable it** — [VisoMaster-Fusion user_manual.md §4.5.9, §4.5.8](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- A community "troubleshooting" guide for VisoMaster advises restoring the target mouth / using parser regions, enabling tongue restoration, and "Mouth Fit & Align or Paste After Restorer if the mouth looks synthetic" — [SECourses Patreon post](https://www.patreon.com/SECourses/posts/visomaster-and-0-121570322?l=en-GB) (**paywalled, promotional**: the author sells the installer; treat as a vendor recommendation, not independent evidence)
- One user-impressions blog notes the feature "increases the computational load, so you might experience a drop in frame rate if your GPU is weak" — [note.com / MyTH](https://note.com/myth_ai/n/nbbc847132dcf?hl=en) (search-result extract)
- A deepfake-*detection* site claims Deep-Live-Cam output shows teeth as "a uniform white strip with no individual dental definition during continuous speech" — [sealedrose.com](https://sealedrose.com/detect/deep-live-cam). This is a detection heuristic about the **swapper's** teeth (the motivation for the feature), not about the composite; the site is low-authority SEO content and I would not rely on the specific wording.

### Inferences
- All three projects ship it off by default and describe it only as a *motion/lip-sync* fix. The consistent framing "retain your original mouth for accurate movement" implies the maintainers consider it a trade of identity fidelity for motion fidelity, not a free win — but **no maintainer anywhere states a view on when to use it**, so this is reading between the lines.
- The absence of any default-on implementation across three independent projects is the single strongest available signal that the technique is not reliably safe.

### Gaps
- **No independent before/after comparison, review, video or image pair demonstrating the mouth composite looks better than the plain swap.** I searched GitHub issues, general web and Reddit-targeted queries and found none. Every positive statement traces to a project's own README/release notes/PR, a fork author, or a paywalled vendor guide.
- No maintainer statement in any of the three repos on *when* to enable it or what it costs.
- No Reddit or forum thread comparing settings was found (one targeted search returned nothing relevant); r/faceswap-style communities may hold such threads but did not surface.
- Could not read the official FaceFusion face-masker docs (DNS blocked) to confirm whether upstream gives any mouth guidance.

---

## Q2. Teeth that do not match — colour, size, alignment, count. Partial blending?

### Takeaway
No source quantifies how noticeable mismatched teeth are, but **three independent shipped features exist specifically to tame the composited teeth/cavity**, which is indirect evidence that full replacement looks wrong often enough to need mitigation: a continuous partial-blend slider, a brightness-based "exclude upper teeth" trim, and a darkening/blur of the artificial cavity.

### Cited Findings
- **Partial blend is shipped and defaults to zero.** VisoMaster-Fusion v3.7.0/v3.8.0: "`MouthOriginalCavityBlendingDecimalSlider` (0.0–1.0, **default 0.0**) blends between the artificial cavity shadow…" and "Mouth cavity blending (new): a Mouth Original Cavity Blending control (0.0–1.0) blends between the artificial cavity shadow" and the original mouth texture — [VisoMaster-Fusion releases](https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases)
- **"Mouth Blend Amount" exists as a user control** in VisoMaster-Fusion Restore Mouth, alongside "Eyes / Mouth Blend Amount ... Balances original and swapped features" (no range or default published) — [user_manual.md §4.5.9](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- **Brightness-based teeth exclusion.** VisoMaster-Fusion v3.4.1 / v3.0.1: "Auto Mouth upgrades — **Exclude Upper Teeth toggle (keeps swapped upper teeth visible by brightness-trimming** …)" and "feat: Auto Mouth — Exclude Upper Teeth (**brightness-based inner-mouth mask trim**) and Show Mouth Outline debug overlay" — [releases](https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases). Same release lowered `AutoMouthLowerLipParserSlider` default from 17 to 8.
- **Cavity is darkened and blurred rather than shown raw.** "Cavity Blur Amount and Cavity Shadow (Gamma) soften and darken the artificial cavity when the original mouth is used" — [user_manual.md §4.5.6 Mouth Fit & Align](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- **Edge-aware sharpening is applied to teeth specifically**: "Smart Sharpen (USM) is edge-aware unsharp masking to sharpen teeth and lip edges without adding noise to surrounding skin" — [user_manual.md §4.5.6](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- **DeepFaceLab guidance tells you to keep the front teeth in the swap, not the target's.** Community guides advise, when labelling DST faces, excluding the dark interior and tongue when the mouth is open but "keeping the front teeth included"; and that the model "often can't correctly train a tongue and back teeth," which is why excluding the mouth cavity is optional — [DeepFaceLab 2.0 Guide](https://www.deepfakevfx.com/guides/deepfacelab-2-0-guide/) and [XSeg tutorial](https://www.deepfakevfx.com/tutorials/deepfacelab-2-0-xseg-tutorial/) (**search-result extracts only — the pages themselves could not be fetched**; community guides roughly four years old)

### Inferences
- The shipped mitigations partition the mouth interior into three zones with different treatment: **front/upper teeth → keep the SWAP's**, **dark cavity and tongue → keep the TARGET's (darkened, blurred, optionally only partially blended)**, **lips → keep the SWAP's**. That is the opposite of the naive "composite the whole mouth interior" and is the most actionable design guidance I found. Marked as my synthesis across DFL guidance + VisoMaster feature set, not a single source's statement.
- A brightness threshold is a cheap proxy for "this pixel is a tooth": teeth are the brightest thing inside the lip contour. A plausible CPU implementation for a 128px crop is to composite original pixels only where the original crop's luma inside the inner-lip polygon is below roughly the 60th percentile of that polygon's luma (my estimate; no source gives a threshold).
- Colour-matching the composited region to the swapped face: **no source recommends or implements it.** VisoMaster instead gamma-darkens the cavity, which is a cruder, more robust substitute. My inference is that per-frame colour statistics over a ~30×20 px region are too noisy to match stably and would themselves flicker.

### Gaps
- **No measurement, user study, or even a user report quantifying how noticeable mismatched teeth colour/size/alignment/count is.** Nothing found.
- No default value published for Mouth Blend Amount; only Mouth Original Cavity Blending has a published default (0.0, i.e. the artificial cavity, not the original).
- No source states whether anyone uses ~50% blending in practice; the slider exists but usage is undocumented.

---

## Q3. Where should the seam sit — inner lip contour, outer lip contour, or between?

### Takeaway
Shipped tools disagree: DeepFaceLab guidance says put the boundary **inside the teeth with a deliberate gap** and names the failure of getting it wrong — **"double teeth"**; FaceFusion's semantic route cuts at the BiSeNet class boundary (mouth 11 vs lips 12/13, so the inner lip contour) while its landmark route uses the **full 48–67 outer-lip set** as a convex hull; VisoMaster uses a tunable **ellipse**, not a contour at all.

### Cited Findings
- **"Double teeth" is the named failure mode and the reason for a gap.** DeepFaceLab guidance: if teeth aren't visible, "mark it to where the lips are"; if teeth are visible, "leave a gap between the label and the teeth to prevent double teeth after blurring the mask during merging." And on blur: "on low blur the excluded area won't show the real teeth, but with high blur the DST teeth start to show and can look bad, with double teeth" — [DeepFaceLab 2.0 Guide](https://www.deepfakevfx.com/guides/deepfacelab-2-0-guide/) (**search-result extract only**)
- **Barely-open mouths should not be labelled at all**: "Don't mark out tongues or insides of the mouth if it's barely open" — same source.
- **FaceFusion's landmark area mask uses the whole mouth landmark set, outer lip included**: `'mouth': [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67]`, built as `cv2.convexHull(face_landmark_68[landmark_points]) -> fillConvexPoly -> GaussianBlur(sigma=5) -> clip(0.5,1) -> (x-0.5)*2` — [facefusion/choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py), [facefusion/face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- **FaceFusion's semantic route separates cavity from lips**: regions `'mouth': 11, 'upper-lip': 12, 'lower-lip': 13` are independently selectable, so the seam can be placed exactly at the inner lip contour by excluding 11 while keeping 12 and 13 — [facefusion/choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py)
- **VisoMaster separates lips from cavity with independent grow sliders**: Face Parser Mask regions are "Mouth" (inner mouth and tongue), Upper Lip and Lower Lip, each with an independent grow slider **0–30**; plus a "**Mouth Inside**" option that "keeps the parse inside the mouth boundary" — [user_manual.md §4.5.7](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- **VisoMaster's Restore Mouth seam is an ellipse, not a contour**: Mouth Size Factor, X/Y Mouth Radius Factor ("from circular to oval"), X/Y Mouth Offset ("precise positioning"), Mouth Feather Blend, shared Eyes/Mouth Blur — [user_manual.md §4.5.9, §4.5.8](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- **Deep-Live-Cam ships a debug overlay for exactly this** (`show_mouth_mask_box`), and users notice when it disappears: "green lines previously shown while adjusting the mask no longer appear" — [globals.py](https://raw.githubusercontent.com/hacksider/Deep-Live-Cam/main/modules/globals.py); [issue #1827](https://github.com/hacksider/Deep-Live-Cam/issues/1827)

### Inferences
- The three seam choices and their failures, synthesised (my reasoning, grounded in the DFL "double teeth" quote):
  - **Outer lip contour** → the replacement's lip vermilion is lost; the target's lip colour and shape reappear, which is the single most identity-carrying part of the lower face. Worst for identity.
  - **Inner lip contour exactly** → the seam lands on the highest-contrast edge in the whole crop (dark cavity vs bright lip), so any feather or any 1–2 px landmark error produces a visible ring or a doubled lip line. Worst for artefacts.
  - **Inside the inner contour, eroded by a margin** → what DFL's "leave a gap" prescribes. The seam sits in dark cavity on both sides, so a mismatch is hidden by darkness. **This is the choice I would recommend.** For a 128 px ArcFace crop I estimate an erosion of 2–3 px (roughly 8–12% of a typical 25 px open-mouth height) with a feather of about the same size; derived from the already-established DLC feather formula `f = max(1, min(30, min(box_w,box_h)//8))`, which for a ~40×25 px mouth box at 128 px gives f = 3, kernel 7×7. **These numbers are my estimates, not from a source.**
- FaceFusion's area mask cannot be used to *exclude* the mouth: it is a positive convex hull, and `lower-face` (jaw points 3–13 plus 31–35) already has a hull that contains the entire mouth, so dropping `'mouth'` from `--face-mask-areas` changes nothing about mouth coverage. Only the BiSeNet region mask can exclude the mouth in FaceFusion. (My reading of the code; no source states this.)
- Note the index-topology hazard for your pipeline: the figures above are 68-point indices in FaceFusion and 106-point indices in Deep-Live-Cam. I could **not verify from an authoritative source this round** which of `landmark_2d_106` 52–63 is outer vs inner lip; do not assume 52–63 is the inner contour without checking against a rendered overlay.

### Gaps
- No source gives a numeric erosion margin or states the reasoning for a specific seam position beyond the qualitative "leave a gap."
- Could not fetch the DeepFaceLab guide pages themselves to get the surrounding context and exact wording.

---

## Q4. When the mouth mask is WRONG — enumerated failure cases

### Takeaway
The implementation itself is the most documented failure mode: **Deep-Live-Cam's mouth mask has been reported broken five separate times in five months**, including one open report that the mask is geometrically "crooked" and "very noticeable" when speaking. And the occluder interaction is real and acknowledged upstream — VisoMaster ships "the swapped mouth can now inherit occlusion from the original frame" **as a feature**, which is precisely the mechanism by which an object in front of the mouth gets pasted back.

### Cited Findings — implementation reliability
- Five mouth-mask issues in Deep-Live-Cam between Mar and Jul 2026: **#1698 "Mouth mask not working/has no effect"** (13 Mar 2026, closed), **#1756 "Mouth mask isnt working properly on version 2.0.3c or 2.7 beta"** (14 Apr 2026, closed), **#1804 "Mouth Mask functionality is not working properly"** (16 May 2026, closed), **#1827** (17 May 2026, closed), **#1887 "Mouth Mask broken"** (24 Jul 2026, **still open**) — [Deep-Live-Cam issue search "mouth mask"](https://github.com/hacksider/Deep-Live-Cam/issues?q=mouth+mask) (59 results across 3 pages; the table above is page 1 only)
- #1827 symptoms: the mouth-mask function is "invalid"; "**No changes between min and max 'Mouth Mask' values**"; the debug green lines stopped appearing; it "was working well in previous version" (working baseline commit 64d3f06). Maintainer hacksider: "Awesome! Give me 30 minutes to fix this," then "Fixed!", closed 17 May 2026; reporter confirmed 18 May. No description of what changed — [issue #1827](https://github.com/hacksider/Deep-Live-Cam/issues/1827)
- #1887 (open): "the mouth mask is **crooked**, which ... causes artifacts when the subject speaks," described as "**very noticeable**"; reporter's stated root cause is that "the mask's shape is fixed and can't be adjusted." Version 2.1.5. No maintainer response, no labels, no linked PR — [issue #1887](https://github.com/hacksider/Deep-Live-Cam/issues/1887)
- #1756 resolution was simply "Update it to the latest version"; the report gave no visual description — [issue #1756](https://github.com/hacksider/Deep-Live-Cam/issues/1756)
- A related cleanup issue, **#1842 "Cleanup: face_masking.py is dead code with undefined globals and naming mismatch"** (14 Jun 2026, closed), and **#1637 "Error 'full_face_poly'"** (10 Feb 2026, closed) — [issue search](https://github.com/hacksider/Deep-Live-Cam/issues?q=mouth+mask)

### Cited Findings — occluder interaction (the dangerous one)
- VisoMaster-Fusion v3.4.1: "**Mouth fit & align occlusion — the swapped mouth can now inherit occlusion from the original frame for more natural blending**"; v3.1.0: "Mouth fit & align occlusion of the original frame." — [releases](https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases). The feature exists *because* an unoccluded composited mouth over an occluded frame is wrong; equally, it is the mechanism by which the object is reintroduced.
- VisoMaster ships the **inverse safeguard**, protecting the mouth *from* the occluder: "**Mouth/Lips Protection** toggle: it 'prevents XSeg from masking out the inner mouth area (useful for open mouths)'", alongside an XSeg Size slider (**-20 to 20**) and an XSeg Mouth sub-option with its own Size, Blur and parser grow sliders for Mouth / Upper Lip / Lower Lip — [user_manual.md §4.5.4 XSeg Mouth Protection](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- And a second, parser-based safeguard on the occluder: "**Tongue/Mouth Priority** ... uses FaceParser to prevent the tongue or inner mouth from being accidentally erased when growing the mask," with an Occluder Size slider of **-100 to 100** — [user_manual.md §4.5.3](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- "Tongue protection for Mouth Fit & Align: **keeps the tongue from being clipped/distorted during mouth fitting and alignment**" (v3.6.1 / v3.5.3) — [releases](https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases)
- The occluder-mask route is documented as leaving the object's own pixels untouched after the swap — [sanjoyingti PR #1](https://github.com/sanjoyingti/githubfacefuse/pull/1) (fork's own self-report)
- Region masks "are semantic predictions: check the actual result around **hands, teeth, tongues and piercings**" — [hartmark/Facefusion_comfyui](https://github.com/hartmark/Facefusion_comfyui) (search extract)
- DeepFaceLab's two documented ways to handle an obstruction: trace the polygon along the obstruction's edge, or trace the face normally and add a second polygon in **exclusion mode**; both give the same result — [DeepFaceLab 2.0 Guide](https://www.deepfakevfx.com/guides/deepfacelab-2-0-guide/) (search extract)
- FaceFusion's occluder default model is **`xseg_1`**, not xseg_2, and a `'many'` mode runs xseg_1+2+3 and takes `numpy.minimum.reduce` of the three masks — i.e. the most conservative (most-occluding) of three models — [face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)

### Inferences (failure-by-failure; the per-case diagnosis below is mine, grounded in the quotes above)
1. **Closed mouth, mask still composites.** Shows nothing if the seam is inside the inner contour (the polygon degenerates to near-zero area). Shows a *lip-line ghost* if the seam is at or outside the inner contour, because the target's lip line is reintroduced over the swap's. Safeguard: gate on mouth-open ratio. DFL's qualitative rule is the same — "don't mark out tongues or insides of the mouth if it's barely open." Suggested gate for your pipeline: inner-lip height / inter-canthal distance below ~0.08 → skip entirely (my estimate; no source gives a threshold). VisoMaster's analogue is its Mouth Action Detector with hysteresis (see Q5).
2. **Hand / food / cup / microphone at the mouth — the worst case.** If the occluder has already correctly removed the object region (your pipeline: XSeg cutting 9.9% of the crop, all inside the mouth zone) and the mouth composite then pastes "the footage's own mouth" from the same coordinates, **it pastes the object back**, undoing the occluder, and does so with a hard feathered ellipse/polygon edge that cuts the object in half. This is not hypothetical: it is exactly what VisoMaster labels "the swapped mouth can now inherit occlusion from the original frame," which they want, and which you do not when the object is *in front of* the mouth rather than *part of* it. **Safeguard: multiply the mouth-composite mask by the occluder mask** (`mouth_mask *= occlusion_mask`), never let both run independently, and additionally zero the composite entirely when the occluder's cut inside the mouth polygon exceeds some fraction. Given your measured mean 9.9% of crop cut with every piece in the mouth zone, a hard gate at "occluder removes >25–30% of the inner-mouth polygon area → skip the composite for this frame" is a reasonable start (my estimate).
3. **Profile view.** The inner-lip points on the far side are extrapolated, not observed; the polygon skews and partially leaves the lips. This is the most likely description of open issue #1887's "crooked" mask. Safeguard: gate on yaw and on the detector's landmark confidence; FaceFusion exposes a `face_landmarker_score_range` (0.0–1.0, step 0.05) for exactly this kind of gating — [choices.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/choices.py). My suggested gate: skip the composite above roughly 35–40° yaw.
4. **Fast motion / motion blur.** The composited original mouth carries the target's motion blur while the surrounding swapped face carries GPEN-restored sharpness, so the sharpness discontinuity lands exactly on the seam. VisoMaster's "Smart Sharpen (USM) ... to sharpen teeth and lip edges" is a mitigation for the converse direction. No source documents the motion-blur case; this is inference.
5. **Kiss / mouth occluded by another person's face.** Both the occluder and the mouth polygon are unreliable simultaneously, and the "is this an open mouth or an occluder?" rescue heuristic has no correct answer. No tool documents a safeguard. My recommendation is a hard disable when a second detected face's bbox overlaps the mouth polygon.
6. **Parser/landmark disagreement.** Semantic masks can be wrong around "hands, teeth, tongues and piercings" per the wrapper docs; a landmark polygon can be geometrically wrong (#1887). Using both and taking the intersection is the cheapest cross-check, but costs a second model pass (see Q6 cost note).

### Gaps
- Issue #1887's screenshot could not be viewed (the issue page served only a sign-in prompt where activity would be), so the "crooked" mask cannot be characterised more precisely, and there is no maintainer diagnosis.
- No source documents the profile, motion-blur or kiss cases at all. Those four diagnoses are mine.
- The root cause of the recurring Deep-Live-Cam breakages is not documented in any of the closed issues; "Fixed!" with no commit description.

---

## Q5. Does it help or hurt temporal stability?

### Takeaway
**I found no evidence at all that a mouth composite reduces open-mouth flicker** — not a single user report, release note or measurement. What I did find is that tools consider the on/off decision itself a flicker source and ship **hysteresis** and **EMA smoothing** to damp it, which is an admission that the extra per-frame mask introduces its own temporal instability.

### Cited Findings
- VisoMaster-Fusion **v2.0.0 (19 Apr)** "replaced the mouth-open toggle with a **Mouth Action Detector that uses hysteresis to prevent rapid state switching**," with tests covering a "mouth openness state machine"; the same release notes mention "occlusion timeout handling" — [releases](https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases)
- Auto Mouth exposes **EMA Smoothing**: "Smooths the detection confidence over time to **reduce rapid on/off changes**," alongside a Confidence Threshold — [user_manual.md §7.5](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- Landmark smoothing exists separately: **EMA Alpha (KPS smoothing)** — "Lower values are more stable but can lag; higher values are more responsive but may jitter" / "controls the balance between stability and responsiveness" — [user_manual.md §15.3, §10.1](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- **Normalize Lips** guards the other direction: it "guards against extreme mouth-open ratios from the driving video producing distorted results"; Simple-mode threshold 0.10–1.00 with default 0.03, Advanced-mode Lips Threshold 0.00–0.20 default 0.03, default off — [user_manual.md](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md) (note: the manual's stated range 0.10–1.00 with a 0.03 default is internally inconsistent; reported as found)
- Mask resampling is itself a named artefact source: v3.8.0/v3.7.0 "**disabled antialiasing on mask resizes to prevent ringing artifacts**" — [releases](https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases)
- The project's actual documented flicker fixes are elsewhere: v3.9.3 (27 Jul) "color correction fixes remove **temporal flickering** and grey halos at warp edges" — [releases](https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases). **No release line describes a mouth-specific flicker fix.**

### Inferences
- The mouth composite is best understood as *moving* the flicker rather than removing it: it stops the swapper hallucinating a different mouth interior each frame, but substitutes a mask whose geometry depends on 8–12 landmark points at their least stable (a wide-open mouth is where `landmark_2d_106` is least constrained) and whose on/off decision depends on a thresholded open-ratio. Both are new flicker sources. VisoMaster shipping hysteresis + EMA on exactly this decision is corroborating, though indirect.
- Minimum viable temporal safeguards for your pipeline, by analogy to what VisoMaster ships (parameter values are my estimates): EMA on the mouth polygon vertices with α ≈ 0.4–0.6; hysteresis on the open/closed gate with separate on/off thresholds (e.g. enable above open-ratio 0.12, disable below 0.08) so a mouth hovering at the threshold cannot toggle per frame; and a minimum dwell of 2–3 frames in each state.
- Given your numbers — mask cut on 1078/1935 face-frames (55.7%), mean 9.9% of crop, every cut piece in the mouth zone, open-mouth rescue firing 556 times (28.7% of face-frames) — the mouth zone already has **two** binary per-frame decisions toggling in it (occluder-vs-not, rescue-vs-not). Adding a third would be the dominant risk, which is why I would attack the existing two first (see Q6).

### Gaps
- **No evidence, in any direction, that the mouth composite reduces or increases measured flicker.** No before/after, no metric, no user report.
- No published numeric values for VisoMaster's hysteresis thresholds, EMA alpha, or confidence threshold.

---

## Q6. Alternatives — (a) composite the original mouth vs (b) exclude the mouth from the occluder's reach

### Takeaway
**(b) is strictly safer and is also shipped**: VisoMaster's "Mouth/Lips Protection" toggle does exactly "prevents XSeg from masking out the inner mouth area (useful for open mouths)." (b) removes a mask without adding one; (a) adds a mask, and an adversarial one that can resurrect occluders. On reliability — not quality — (b) wins.

### Cited Findings
- **(b) exists as a shipped, named feature.** "Mouth/Lips Protection toggle: it 'prevents XSeg from masking out the inner mouth area (useful for open mouths)'" — [user_manual.md §4.5.4](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md). A second variant does it with the parser instead of geometry: "Tongue/Mouth Priority ... uses FaceParser to prevent the tongue or inner mouth from being accidentally erased when growing the mask" — [§4.5.3](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- **Occluder strength is a continuous knob, so (b) has a soft form**: Occluder Size −100 to 100; XSeg Size −20 to 20 — [user_manual.md §4.5.3, §4.5.4](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md). FaceFusion's equivalent dial is the shared occlusion post-process `clip(0.5,1)` threshold and the `'many'` mode's `numpy.minimum.reduce` over xseg_1/2/3 — [face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py)
- **(d) train-time alternative**: DeepFaceLab's "**Eyes and mouth priority**" training option "attempts to fix problems with eyes and mouth (including teeth) by training them at higher priority, can improve their sharpness/level of detail too" — [DeepFaceLab 2.0 Guide](https://www.deepfakevfx.com/guides/deepfacelab-2-0-guide/) (search extract). Not applicable to a fixed inswapper_128 checkpoint.
- **(d) research alternative**: a 2025 IJCAI paper, "Outstanding Orthodontist: No More Artifactual Teeth in Talking Face," targets artefactual teeth as a named problem in generated faces — [IJCAI 2025 proceedings](https://ijcai.org/proceedings/2025/211). Adjacent domain (talking-face generation, not face swap), surfaced in search only; I did not read it and cannot say whether anything transfers.

### Inferences
- Reliability comparison, my assessment:
  - **(b) exclude the mouth interior from the occluder's reach.** New failure modes: *one* — a genuine occluder inside the mouth (food, a cigarette, a straw, teeth of a second person) now survives into the output as a swapper-hallucinated smear. No new mask, no new seam, no new per-frame decision, and it directly addresses your measured symptom (every cut piece inside the mouth zone + 556 rescue firings ≈ the rescue heuristic and XSeg are fighting over the same pixels). Cost: ~0 ms. **It also removes the need for the open-mouth rescue heuristic in the protected region**, i.e. it deletes a per-frame decision rather than adding one.
  - **(a) composite the original mouth interior.** New failure modes: identity loss at the most identity-dense region after the eyes; double-teeth at the seam; occluder resurrection; a third per-frame on/off decision; motion-blur/sharpness discontinuity; restorer mismatch. Cost: small if landmark-driven, large if parser-driven.
  - They are **not mutually exclusive and arguably should be combined**: (b) as the always-on baseline, (a) as an opt-in for high-value shots where (b) leaves a visibly hallucinated interior, with the safeguards from Q4.
- **CPU cost, for your 0.1–0.3 s/face budget** (my estimates, not measured):
  - (a) landmark-polygon route — `fillConvexPoly` + `GaussianBlur` + one `cv2.addWeighted` over a ~40×25 px box inside a 128×128 crop: **well under 1 ms**, negligible. This is the only route that fits comfortably.
  - (a) parser route — one extra BiSeNet pass. FaceFusion's parser models run at **512×512** (`bisenet_resnet_18`, `bisenet_resnet_34`) — [face_masker.py](https://raw.githubusercontent.com/facefusion/facefusion/master/facefusion/face_masker.py) — which on 2 vCPU I estimate at roughly 0.2–0.5 s per face, i.e. **at or over your entire extra budget on its own**. Avoid.
  - (b) — a polygon erase on the already-computed XSeg mask: **under 1 ms**.
  - Reusing your existing 256×256 xseg_2 output rather than adding a model is therefore the only affordable semantic signal you have.
- Practical recommendation (mine): implement (b) first and re-measure the 1078 cut frames and 556 rescues; only if an unacceptable number of frames still show a hallucinated interior, add (a) with: seam = inner-lip polygon eroded 2–3 px, feather 5–7 px, `mask *= occlusion_mask`, brightness trim so bright (teeth) pixels keep the swap, blend amount 0.5–0.7 rather than 1.0, hysteretic open-ratio gate, yaw gate, and EMA-smoothed vertices.

### Gaps
- **No source compares (a) against (b) directly.** The comparison above is entirely my reasoning from the two features' mechanics.
- No benchmark of CPU cost for either approach; all timings above are estimates.
- Whether excluding the mouth from XSeg's reach regresses the food/cigarette case in practice is untested and undocumented.

---

## Q7. Restorer interaction — does GPEN over partly-composited pixels mismatch, and should the restorer be masked out?

### Takeaway
Pipeline order is treated as a first-class, user-exposed decision by both VisoMaster and its face parser — **"Paste After Restorer"** and **"Parse at Pipeline End"** both exist precisely to move mouth compositing *after* the restorer — which is strong indirect evidence that running the restorer over composited original pixels is a real problem.

### Cited Findings
- "**Paste After Restorer** 'applies the mouth mask after the restorers rather than before'" — [user_manual.md §4.5.6 Mouth Fit & Align](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- "**Parse at Pipeline End** 'runs the mask after the full pipeline rather than before restorers'" — [user_manual.md §4.5.7](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)
- Release notes confirm this was added deliberately: v1.0.0 (04 Nov) added "XSeg Mouth masks for controlling the mouth area, and a Face Parser 'Mouth Inside' toggle"; the Fusion changelog describes "Face parser option to run at Pipeline End and Mouth Inside toggle to parse only the inside area of the mouth" — [releases](https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases)
- A community guide lists "Paste After Restorer" among the things to try "if the mouth looks synthetic" — [SECourses Patreon](https://www.patreon.com/SECourses/posts/visomaster-and-0-121570322?l=en-GB) (**paywalled/promotional**)
- Restorer strength is separately dialable: "**Restorer Blend** 0–100% ... '100% uses only the restorer result'" (no default published) — [user_manual.md](https://raw.githubusercontent.com/VisoMasterFusion/VisoMaster-Fusion/main/docs/user_manual.md)

### Inferences
- Running GPEN *before* the composite means the restorer only ever sees swapper output, so it behaves as designed — but then the composited original mouth is pasted in **un-restored**, sitting inside a GPEN-sharpened, GPEN-denoised face. The mismatch is in texture and noise statistics, not colour, and lands on the seam. Running GPEN *after* the composite means GPEN is asked to "restore" real camera pixels, which it will hallucinate over (GPEN is a generative prior; genuine teeth are exactly the kind of structure it re-synthesises), partly defeating the point of compositing them.
- Neither order is clean. My recommendation, in rough order of preference:
  1. **Composite after GPEN** (VisoMaster's "Paste After Restorer"), then apply a mild match of the composited patch's local contrast/noise to the surrounding restored skin — the composite survives intact and only the seam needs work.
  2. If 1 looks pasted, **composite before GPEN but feed GPEN a reduced-strength blend in the mouth region** — i.e. mask the restorer *down* (not fully out) over the composited area, e.g. restorer blend ~0.3–0.5 inside the mouth polygon vs 1.0 outside, so GPEN harmonises texture without fully re-synthesising the teeth.
  - Masking the restorer **fully** out of the composited area is the worst of the three: it produces a sharp restoration boundary coincident with the composite boundary, stacking two discontinuities on the same pixels.
  - All blend values here are my estimates; no source publishes any.

### Gaps
- **No source states that GPEN specifically (or any restorer) visibly mismatches over composited pixels**, nor measures it. The inference rests on the existence of the two ordering toggles.
- No published default for whether "Paste After Restorer" / "Parse at Pipeline End" are on or off.
- No source discusses partially masking the restorer rather than ordering the stages.

---

## Bottom line on the central question

On the specific question the reader cares about — *is there independent evidence this looks good, as opposed to evidence that it is shipped* — the honest answer is **no, I could not establish that**. Three projects ship it, all off by default; the only positive descriptions come from the projects' own README/release notes, a fork author's PR, and a paywalled vendor guide; no before/after, no review, no measurement, and no maintainer statement on when to use it was found. Against that, the one implementation whose issue tracker is public has had the feature reported broken five times in five months, with an unanswered open report that the mask is visibly crooked during speech. The mitigations the most feature-rich implementation has had to add (partial cavity blending, brightness-based teeth exclusion, cavity darkening, tongue protection, hysteresis, EMA smoothing, post-restorer pasting) are themselves the clearest available evidence of how many ways the naive version goes wrong.
