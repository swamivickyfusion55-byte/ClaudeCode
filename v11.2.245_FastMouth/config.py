"""Swamitech Phoenix v11.2.71 — Detect-frame identity, gender does not drop a face."""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Dict, Tuple

ENV_DEFAULTS = {
    "GRADIO_ANALYTICS_ENABLED": "False",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    # Must stay /tmp/gradio. The Android client uploads phoenix_trim_*.mp4 and
    # Gradio returns a path under this folder. Pointing GRADIO_TEMP_DIR at
    # /data/gradio_tmp made preprocess reject those files:
    # "not in the upload folder and cannot be accessed."
    "GRADIO_TEMP_DIR": "/tmp/gradio",
}
for _k, _v in ENV_DEFAULTS.items():
    os.environ.setdefault(_k, _v)

# v11.2.203: Gradio may hand out files only from these folders. "/data" as a whole (and /data/phoenix_jobs, where the inputs
# saved for a restart are) is no longer listed: only results (/data/phoenix_outputs) and the temporary folders.
ALLOWED_PATHS = [
    "/tmp/gradio",
    "/tmp/phoenix_uploads",
    "/tmp/phoenix_detect",
    "/data/gradio_tmp",
    "/data/phoenix_outputs",
]

def ensure_runtime_dirs() -> None:
    """Create Gradio's real upload folder. Never move GRADIO_TEMP_DIR to /data."""
    os.environ["GRADIO_TEMP_DIR"] = "/tmp/gradio"
    for d in (
        "/tmp/gradio",
        "/tmp/phoenix_uploads",
        "/data/gradio_tmp" if os.path.isdir("/data") else "",
        "/data/phoenix_uploads" if os.path.isdir("/data") else "",
    ):
        if not d:
            continue
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            pass

ensure_runtime_dirs()

DET_MAX_W = 720
# v11.2.242 (SDOS-242): 480, not 640. Measured on this build, on clips with the face filling 20-80% of the frame AND on
# motion-blurred copies of them: 480 found the face on EVERY frame, as 640 did, and scored it HIGHER - mean 0.80-0.84
# against 0.73-0.74 - at 63-66 ms a frame against 115-119. (320 was better still, 0.81-0.84 at 18-31 ms, but 480 keeps
# far more margin for a small or distant face, which these clips do not test.) This matches insightface's own report
# that the keypoint detectors under-score a face that fills much of the frame at large input sizes. A face too small to
# be found at 480 is still picked up by the wider probe pass that follows a weak or empty result.
# PHOENIX_DET_SIZE overrides this; set it to 640 to get exactly 11.2.241.
DET_SIZE = (480, 480)
# CPU-only speed tiers: smaller detector input for the common single-face path.
DET_SIZE_BALANCED = (512, 512)
DET_SIZE_BEST = (640, 640)
FACE_MODEL_NAME = os.environ.get("PHOENIX_FACE_MODEL", "buffalo_l").strip() or "buffalo_l"
ENABLE_HI_DET_PROBE = os.environ.get("PHOENIX_HI_DET_PROBE", "0").strip().lower() in ("1", "true", "yes", "on")

# Detector acceptance threshold. InsightFace defaults to 0.5; profile and
# distant faces routinely score 0.3-0.5 and are therefore never returned at the
# default. A missed detection used to trigger a revert to the original face,
# which is far more visible than a weak detection the tracker then rejects.
DET_THRESH = 0.28

# Lazy recognition (v11.2.73). The ArcFace recogniser (w600k_r50) costs ~85 ms
# PER FACE on 2 CPU threads - 93% of a detector call with 6 faces in frame -
# and FaceAnalysis.get() runs it on every detection, including the ones this
# pipeline immediately discards in its merge/dedupe/reliability gates and the
# ones found by the second blacked-out pass. Deferring it to the surviving set
# produces BIT-IDENTICAL embeddings (verified: max abs difference 0.000e+00)
# for a measured 3.7x speedup on a two-pass frame.
# Set False to go back to running recognition on every detection immediately.
DET_DEFER_EMBEDDING = os.environ.get("PHOENIX_DEFER_EMB", "1").strip().lower() \
    not in ("0", "false", "no", "off")

# ---------------------------------------------------------------------------
# Shot-cut barrier (v11.2.74). Nothing used to know what a scene change was,
# so at a hard cut the tracker carried the old shot's head, the cached aligned
# crop was re-pasted onto the new shot, and the geometry timeline interpolated
# ACROSS the cut - sliding the face from the old position to the new one over
# about half a second. That is the "lag / pasting confusion / the pasted face
# holds on frame changes" report.
#
# Precision is deliberately favoured over recall: a missed cut is the old
# behaviour, a FALSE cut resets live tracks and risks the original face
# showing. Two independent signals must agree. Calibrated to fire on none of
# a static shot, a fast pan, a whip pan, a zoom, a flash or a slow dissolve.
# Raise CUT_MAD_MIN or CUT_HIST_CORR_MAX to make it even more reluctant;
# set CUT_DETECT False to restore the old behaviour exactly.
CUT_DETECT = os.environ.get("PHOENIX_CUT_DETECT", "1").strip().lower() \
    not in ("0", "false", "no", "off")
CUT_MAD_MIN = float(os.environ.get("PHOENIX_CUT_MAD", "1.00"))
CUT_HIST_CORR_MAX = float(os.environ.get("PHOENIX_CUT_CORR", "0.70"))

# Hard ceiling on how old a cached aligned crop may be when it is re-pasted.
# _nearest_aligned had NO bound: it returned the temporally nearest crop in
# the slot's history however far away that was, so after a long detector gap
# (or across a chunk boundary, where the history is trimmed to a single entry)
# one crop could be stamped onto a second or more of output. 48 frames is
# ~1.6 s at 30fps - generous enough never to touch normal cadence, tight
# enough that a stale face cannot ride through a shot.
ALIGNED_MAX_AGE_FRAMES = int(os.environ.get("PHOENIX_ALIGNED_MAX_AGE", "48"))

# ========================= CPU EFFICIENCY TUNING ===========================
#
# These settings are deliberately conservative. Speed depends on the selected
# output resolution, source FPS, model provider and enhancer; benchmark before
# changing them for a particular Space.
#
# INPUT_MAX_W: historical decode cap. v11.0.2 reader resizes once to the
# chosen output size (ow×oh) — an extra pre-downscale to this width caused
# crush→upscale on 720p+ outputs. Kept for docs/compat; pipeline no longer
# applies it as an intermediate scale.
INPUT_MAX_W = 720

# Maximum concurrent Python frame workers. Keep at 1 on HF CPU so ORT/OpenCV/
# x264 native threads are not thrashing. Override with PHOENIX_VIDEO_WORKERS≤2.
VIDEO_WORKERS = 1

# NOTE (v11.1.0): swap_n / SKIP_N no longer decide how many frames get a face.
# EVERY output frame is composited; these now only decide how often the swap
# NETWORK runs. Between network runs the cached aligned result is re-projected
# onto the current frame with the current frame's own geometry, mask,
# background and lighting, so raising the skip interval costs expression
# freshness, not face presence or placement.
#
# DET_SKIP_INTERVAL: default detector cadence ONLY when det_n/det_int is Auto.
# Do NOT use this as a hard floor over explicit preset/user values (that bug
# forced re-detect every ≥3 keyframes even when Stable set det_n=1 → flicker).
# Set to 1 = detect every keyframe when Auto (least flicker, more CPU).
# Higher values (e.g. 3) are a speed default for Auto on constrained CPU.
DET_SKIP_INTERVAL = 1

# How long a tracked identity may be held/faded once real detection stops
# (occlusion, a fast pan, a genuine multi-frame detector miss) before the
# render loop gives up and shows the original frame instead. Longer trades
# more exposure to a stale/drifting held position if the subject genuinely
# left (the frame-edge/containment checks in _run_job_body still catch that
# case regardless of this value, and a sustained content-visibility failure
# like occlusion is separately routed back to the short floor - see
# _ACTIVE_REJECT_STREAK in core_pipeline.py) for far fewer needless reverts
# during ordinary, brief tracking gaps that HoldThrough's bbox-overlap
# rescues cannot help with (those need SOME detected box to compare
# against; a genuine multi-frame miss has none).
# v11.2.7: 3.0 -> 1.0. Three seconds was set in v11.2.5 to stop needless
# reverts, on the reasoning that a revert is the worse artifact. That was
# measured against reverts and never against the opposite failure, and the
# opposite failure is what got reported: at 3.0s a subject who turns away
# keeps a held face painted over the back of their head for practically the
# whole turn - measured on t_extended_lookaway, 106 of a 120-frame turn-away
# were still being painted.
#
# Two things make the shorter window safe now in a way it was not in v11.2.5.
# Suppression FADES rather than cuts (PASTE_FADE_SEC below), so reaching the
# end of the window costs a soft fade, not the hard flash of the real face
# that the long window was reacting to. And an empty detector return is no
# longer conflated with positive evidence of absence (see _vis_marks in
# core_pipeline), so this window is now only ever spent on genuine "we cannot
# see anything" gaps rather than on frames the content gate already judged.
#
# 2.0s is now only the FADE LENGTH for a gap, not the whole hold budget: a
# run of empty detector returns longer than BLIND_AFTER_SEC below opens a
# blind span and drops to the short cadence taper regardless of this value.
# So this can be generous, and being generous is what keeps a brief gap from
# dimming - at 2.0s an 18-frame motion-blur dropout sits at 91% opacity
# instead of 64%, and the fade's per-frame slope (2/taper, which is what
# frame-to-frame area change tracks) is halved.
REACQUIRE_GRACE_SEC = 2.0

# How long the composited face takes to fade out when a suppression path
# fires, instead of cutting to the untouched original in a single frame.
#
# This is the fix for the flicker/revert family at its shared root. The
# pipeline already had two smooth fades (TrackState.smooth_alpha's EMA and
# _geom_for_frame's taper), but EVERY path that decides "do not paint this
# frame" bypassed both and emitted the pristine original immediately - so a
# gate flipping for one or two frames showed as a hard flash of the real
# face (flicker), and the same flip sustained showed as a revert. Fading
# instead of cutting makes a brief flip cost a few percent of opacity rather
# than a full-strength flash, while a sustained one still ends up fully
# reverted, just smoothly.
#
# Only the DOWNWARD direction is slewed. Coming back up stays instant, which
# preserves v11.2.1 SolidFace's "when the gates say yes, sit at full
# strength" behaviour - a face appearing is never itself a flash of the
# original, so it needs no ramp.
# How long a run of "the detector returned nothing" may last before it stops
# being treated as a gap to ride through and starts being treated as evidence
# that the face is gone.
#
# This is the one number separating two cases that look identical from the
# detector's side: a face hidden by motion blur for a few frames, which must
# be ridden through or it flickers, and a subject who has turned away or left,
# which must be dropped or their real face gets a swap pasted over it. Only
# duration tells them apart. 0.75s clears the longest dropout in this repo's
# fixtures (t_modes' 18 frames, 0.6s) and bounds a genuine absence well inside
# a second.
#
# Set deliberately SHORTER than REACQUIRE_GRACE_SEC: that one is now the fade
# length for gaps this one has not yet declared blind.
BLIND_AFTER_SEC = 0.75

# How long a run of "the detector found a face but every candidate was
# rejected" must last before it collapses the re-acquire grace window.
#
# This used to be a count of 2 DETECTOR CALLS - as little as 2 output frames
# at det_n=1 - while an EMPTY detector return needed a full BLIND_AFTER_SEC.
# That is backwards: a rejected candidate is positive evidence the face is
# present and merely unconfirmed, while an empty return is the one that hints
# at absence. The inverted weighting meant a couple of hard frames dropped the
# grace window from 2.0 s to a third of a second, the held face faded, and the
# original showed through until the next accepted detection - the intermittent
# revert, with the fading extrapolated face as the ghost.
# Raise it to ride through longer rejection runs; lower it to drop a face that
# can never be confirmed more quickly.
REJECT_BLIND_SEC = 0.75

PASTE_FADE_SEC = 0.5
FACE_ROI_PAD = 0.22
FACE_EMA_ALPHA = 0.40
COLOR_MATCH_SCALE = 0.25
# Reference cadence table (Auto swap_n). Ultra stays at 1 (talking-head).
# Best is 2: same tracking density, half the ONNX swaps. Optimized/Fast are
# throughput tiers. Detector should never be sparser than the swap network.
SKIP_N = {"Fast": 6, "Balanced": 4, "Optimized": 5, "Best": 2, "Ultra": 1}

RES: Dict[str, Tuple[int, int]] = {
    "540p (Fastest)": (960, 540),
    "640p (Fast)": (1136, 640),
    "680p": (1208, 680),
    "720p (HD)": (1280, 720),
    "900p (HD+)": (1600, 900),
    "1080p (Full HD)": (1920, 1080),
}

# A finished result waits on the server for the phone to come back and fetch it.
# 3 hours was shorter than a night: start a long split, minimise the app, sleep,
# and the first part had already been deleted by the time it was opened. 12 h.
# RETAIN_SEC (history file) and SERVER_OUTPUT_TTL_SEC (server copy + the
# expires_at the app is shown) must stay equal.
RETAIN_SEC = 43200  # completed server outputs retained for 12 hours
ORPHAN_SEC = 86400
SESSION_TTL_SEC = 86400
SESSION_DIR = "/tmp/swamitech_session"
SESSION_JSON = "/tmp/swamitech_session.json"

AUTO_SAVE_ENABLED = True
AUTO_SAVE_DIR = "/tmp/.swamitech_autosave"
AUTO_SAVE_RETAIN_SEC = 10800
HF_OUTPUT_REPO = os.environ.get("SWAMITECH_HF_OUTPUT_REPO", "").strip()
HF_UPLOAD_ENABLED = bool(os.environ.get("HF_TOKEN")) and bool(HF_OUTPUT_REPO)

# Authoritative server-side result storage. Attach an HF Storage Bucket to /data
# for persistence across Space restarts; the app writes completed outputs to
# this directory before marking a job done. Override with an environment variable
# when using a different mounted persistent volume.
PERSISTENT_OUTPUT_DIR = os.environ.get("PHOENIX_PERSISTENT_OUTPUT_DIR", "/data/phoenix_outputs").strip() or "/data/phoenix_outputs"
PERSISTENT_JOB_STATE_DIR = os.environ.get("PHOENIX_PERSISTENT_JOB_STATE_DIR", "/data/phoenix_jobs").strip() or "/data/phoenix_jobs"
SERVER_OUTPUT_TTL_SEC = 43200  # exactly 12 hours after successful completion

# Resumable transport (v11.2.80) - see phoenix_api_adapter.install_http_routes.
# Uploads arrive as chunks at an explicit offset, so a phone that is minimised
# mid-upload continues from the last byte the server holds instead of starting
# again (or giving up). Downloads honour Range for the same reason.
RESUMABLE_ENABLED = True
RESUMABLE_CHUNK_BYTES = 4 * 1024 * 1024         # advised to the client
RESUMABLE_MAX_CHUNK_BYTES = 32 * 1024 * 1024    # hard cap per PUT
RESUMABLE_MAX_FILE_BYTES = 2 * 1024 ** 3        # largest single upload
RESUMABLE_MAX_ACTIVE = 16                       # unfinished uploads at once
RESUMABLE_PARTIAL_TTL_SEC = 6 * 3600            # an untouched upload is dropped after this
RESUMABLE_EVICT_IDLE_SEC = 900                  # when the table is full, unfinished uploads idle this long make room
# settings.split_seconds cuts a clip into server-side parts; this caps the count
# (the output name Phoenix_<job>-<n>.mp4 only has room for 10).
SPLIT_MAX_PARTS = 10

DUR = [10, 20, 30, 60, 90, 120, 150, 180, 240, 300, 360]
FPS = [15, 24, 30, 40, 50, 60]

VERSION = "v11.2.245"
BUILD = "FastMouth · the replacement's open mouth is put back on the very frame it is found again. 11.2.241 asked for the same answer twice running before acting, in BOTH directions - and since the answer alternates it never got two in a row, so the mouth was put back on 43 of 6986 looks against 649 of 9367 before, and the footage's own mouth showed beside the drawn lip instead. Only GIVING the mouth up now waits two frames · two rules that held a turning head back are off: measured on a head sweeping 45 degrees, holding the placement made the frame-to-frame movement 8% WORSE and added lag with it, and damping the eye line's angle cost lag for nothing - the setting from before 11.2.239 is the best of the four on both counts, which is what was reported · SteadyGender · fixes a fault 11.2.243 introduced: the check that was meant to need the same gender answer twice RUNNING counted twice EVER and never started again, so after the second time it refused a person on every frame after it - and because 11.2.243 also stopped reading a face too soft to read, dark footage alternated between refusing and painting, which is a face appearing and disappearing. It now counts only frames in a row, so an unsteady reading never refuses at all · SureGender · a person is no longer refused their own replacement on one blurred frame: the gender reading is not taken at all on a face far softer than the picture it is in, and the same answer has to come up twice running before it refuses (on one job 27 of one woman's faces read as a man's and she went unswapped) · when neither Detect picture matches anybody well enough on its own, the two faces in a frame are still told apart by which pairing of the two people to the two faces fits better - before, one weak picture meant the other person collected no views of themselves at all · TrueStrength · a face the restorer skips (because the footage is no sharper than the swap already is) no longer drags the faces after it down: 11.2.240 handed back a strength of nothing for a skipped face and the frames that followed climbed up from nothing instead of carrying on · the detector looks at a 480-pixel picture instead of 640: measured on blurred frames as well as sharp ones it finds every face it found before, scores them HIGHER (0.80-0.84 against 0.73-0.74) and takes a little over half the time · SteadyMouth · the answer to 'is that the mouth or something in front of it' no longer changes between neighbouring frames: it has to come up the same twice running before it is acted on, so a one-off change of mind never reaches the picture (that change of mind is what showed as the footage's own mouth flashing beside the drawn lip); a real change - a mouth opening, an ice cream arriving - takes one frame longer. The job log now says how many one-off changes were ignored · OneMask · the face restorer no longer steps its strength up and down between neighbouring frames (measured alternating 0.29 and 0.42), a frame it skips keeps the strength it would have used, and a skipped face comes back at full size instead of half · the crop the swap network is given no longer turns a little one way and the other from frame to frame (its roll is eased, as its size has been since 11.2.176) · SteadyShape · a face in side view with part of it covered (an arm, a hand, hair over the lower half) no longer ripples for a second: while something is over the face the placement is held toward the frame before instead of following the detector's guesses, and the painted shape is eased from the frame before and keeps the last trusted face map when the model loses the face (a side-view kiss has had that since 11.2.210); a face that really moves is never held · SetAside · a Detect picture that matches nobody in the video is set aside even when the person is rarely on screen (or never on screen with the other one), so no views of them could be collected: such a person was never swapped at all - 1 % of the frames on a real job · FreshStart · when EVERY Detect picture matches nobody in the video (all of them left over from another video) they are set aside together and the people are found as if none had been captured: before, nothing at all was swapped, on every frame · Gallery · each job first looks over the whole video for what each person looks like (views proven by the other person being recognised): a face in a side view or a kiss is recognised against them, and a Detect picture that matches nobody in the video (stale or from another video) is set aside instead of keeping that person unswapped for minutes · in a side-view kiss the hidden face has more room round its outline and a softer dividing edge · FaceEdge2 · a face mostly hidden behind another keeps its replacement on the sliver that is left, as before 11.2.234 · FaceEdge · front and three-quarter faces are painted only where the face is really visible: hair, an arm or another person's head in front of a face no longer carries a smeared strip of the pasted face that moved with every frame (the paint was a soft oval wider than the head) · FastSwap · the swap network runs in a quicker form (Winograd convolutions, the same trained weights, the same picture): each start of the Space it is checked against the original and used only if it gives the same result quicker; needs 2.4 GB more memory (PHOENIX_FAST_SWAP=0 switches it off) · OpenMouth · an open mouth with nothing in it stays the replacement's: its dark inside, teeth and tongue are no longer taken for an object in front of the face (the own mouth showed through beside the new lower lip); food, a hand or a cup at the mouth is still cut out as before · two faces touching in side view: a face followed by its pixels is let go on the very frame the detector finds it somewhere else, or after a third of a second unseen (it could be painted off the face) · a full profile is read as a side view on every frame (the kiss rule went off for single frames and the original flashed), and that rule stays while the two heads part · SteadySide · a face in moving side view keeps its replacement: a person who cannot be recognised from the side stays who they were a moment ago, and the own face is given back only when the head really turns past profile, once out and once back (no more fading in and out at 72-86 deg) · two people kissing in side view: each placed by their own visible pixels, divided along the faces where the one in front ends, never traded on a poor likeness · videos OpenCV cannot read (AV1) are converted first · the side-profile lip correction of 11.2.230 is off (it could make the mouth vanish) · ModelRetry · a Space that was just restarted tries the face-swap model download three times, 20 s apart, before refusing the first job (\"Model load failed\") · StraightPan · the camera orbit moves the whole background by the same amount, like a camera moving sideways: straight vertical edges stay straight (no leaning from a floor gradient, no waves from the people detector's faint answers over the background), a wider soft band round the people, a steadier AI depth · CameraOrbit · a 3D motion choice: sway (as before) or camera orbit - the people stay where they are and only the background slides behind them, sideways, like a camera moving round a subject · GhostFree · no ghost-like shadows or pale outlines around the people in Extra strong or with the AI scene depth: they use the single warp of Strong again (the background around a person stretches with them, nothing is invented behind them), Strong without the AI switch is unchanged · Depth3DExtra · the 3D strength has an Extra setting (twice the sway, a slow vertigo push, a wider soft band around the people) and an AI scene depth (Depth Anything V2 Small) so nearer things in the background move more than the wall · SpaceHealth · every job-status reply carries the Space memory and disk (the app shows the last reading on a job lost to a restart); each job log ends with its peak memory and lowest free disk; a disk guard frees old uploads and results when free disk runs low · RigidDepth · the 3D motion moves each person as one solid piece: the face keeps its shape (no more narrower-then-wider as the view sways); the background around them takes up the motion · BlurChoice · the depth look background blur is a choice: none (sharp; the darkening and shadow stay), light (default), normal · Depth3DPlus · more depth: the people rounded (they turn a little as the view sways), a slow push in and out, and a 3D strength (subtle / normal / strong) · DepthSteady · the 3D effect fades in and out as people come and go (no flash), an empty scene is left as it is, a cross-fade no longer makes the look jump · DepthLook · 3D without bars (Ultra): depth look - the background a little softer and darker with a faint shadow of the people, who stand forward of it - alone or with the depth motion · Depth3D · a 3D look without glasses, Ultra only (settings.effect_3d: pop-out frame - the people step in front of two white bars; depth motion - a gentle sway with the people moving against the background; or both), in depth3d.py · GenderTag · face detection sends each face's woman / man reading to the app (the F / M letter under each detected face, tap to correct) · Upright · a face lying on its side (turned 40 deg or more in the picture) is found and read on a picture turned upright: steady 5 points and outline (no flicker), its turn read right (no longer taken for a head turned away, so the swap stays on) · kissing faces keep their replacement: the 3D model reads a face touching another 8-15 deg more turned than it is, and the turned-away rule of 11.2.213 now stands aside for faces in contact (no more switching between the original and the replacement through a kiss) · CleanBite · an object at the mouth (an ice cream bar half in the open mouth) is taken out of the picture the swap network is given and put back over its result: the lips are drawn behind it, no second lip outline hugging it, the lower lip not lost · TrueTurn · a head turned so far away that only a sliver of the face shows (beyond ~80 deg) is no longer painted with a face drawn at a less turned angle: the replacement gives way smoothly to the person's own face, read by the 3D-landmark model of the face pack · TruePerson · each person's gender as confirmed in the app's Detect step is used again: a face that reads as the other gender on a clean front view (or looks like one that did) never gets that person's replacement, a person bound to such a face is let go and found again; the Space keeps the gender model's own certainty · Steady · the face outline and the line where one face lies over another no longer shake with the detector (landmarks smoothed in the face's own frame, a face going behind another filtered) · TrueTouch · two faces touching: a face partly behind another is placed by its own visible part (no shrinking, sliding or revert), side-view kisses painted each on its own side; eating: the replacement's lips stay on and the food is cut tightly, all of it · SureID · a person not found yet is given a face only when the other person is identified in the same frame (or on a steady front view of the right gender): one face alone on screen never gets the other person's replacement; RefFallback (made sure) · SteadyID · two faces in contact: the face going behind is put behind as soon as it shrinks steadily (no frame of the other person's face); skin tone models load (GL libraries); OcclusionFlow · a hand, cup or phone over any part of the face is cut on the frame it arrives, the cut moves with it and has clean edges; SkinTone · brighten or darken the chosen people's skin, whole body (app 1.2.51 step 04, Preview); ContactKeys · Optimized only: every frame swapped in contact or a side pose over ~40 deg, two faces apart every 2nd frame; Ultra unchanged; the 11.2.92 swap with the 176-179 contact and fast-step fixes; saved uploads encrypted (Space secret PHOENIX_STORE_KEY), deleted after 24 hours"
VERSION_FULL = f"{VERSION} ({BUILD})"

@dataclass
class Settings:
    det_max_w: int = DET_MAX_W
    det_size: Tuple[int, int] = DET_SIZE
    version: str = VERSION_FULL

SETTINGS = Settings()


# ---------------------------------------------------------------------------
# v11 engine tunables (swap_engine.AlignedCompositor / MultiFaceTracker).
# These are the dials worth touching if output needs adjusting; everything is
# applied at import time via swap_engine.configure(**ENGINE_TUNABLES).
# ---------------------------------------------------------------------------
ENGINE_TUNABLES = {
    # --- mask shape, defined in the pose-normalised aligned crop -----------
    # Because the crop is pose-normalised, one shape fits every head angle.
    # That is what makes it flicker-free: nothing about it varies per frame.
    "mask_rx":          0.435,   # half-width  (fraction of crop). Larger = more coverage
    "mask_ry":          0.495,   # half-height. Raise if the chin/forehead is clipped
    "mask_feather":     0.16,    # edge softness. Raise if you can see the seam
    "hull_dilate":      0.085,   # landmark-hull dilation
    "hull_floor":       0.30,    # hull can never remove more than 70% of the template
    "mask_ema":         0.36,    # SoftStable: keep 0.36 (do not raise like ProStable 0.40)

    # --- colour transfer ---------------------------------------------------
    # cm_std_lo is the important one. The v10.9.3 bug was effectively a hard
    # 0.20 contrast ratio, which flattened the face into the brown patch.
    # Never set cm_std_lo below ~0.65.
    # SoftStable: gentler luma / tighter shift / delta clamp — brightness only.
    "cm_strength_ab":   0.85,    # chroma follows the scene strongly
    "cm_strength_l":    0.42,    # CinemaQA: steadier than SoftStable 0.45
    "cm_std_lo":        0.72,    # floor on the contrast ratio
    "cm_std_hi":        1.45,
    "cm_ema":           0.15,    # CinemaQA: steadier than SoftStable 0.18
    "cm_max_shift":     20.0,    # SoftStable: was 26 — tighter LAB mean cap
    "cm_delta_clamp":   4.0,     # CinemaQA: tighter than SoftStable 5.0

    # --- occlusion guard (hug / kiss / hand across the face) ---------------
    "occl_min_keep":    0.45,    # SolidFace: center stays opaque under marginal occl
    # The guard is a CONTINUOUS weight, not an on/off flag. A flag changed the
    # mask silhouette - and so the colour statistics weighted by that mask - in
    # a single frame every time it flipped, moving outline and brightness at
    # once. occl_ramp is how fast it may slew per frame; lower = smoother.
    "occl_ramp":        0.25,
    # Two faces in contact have essentially identical chroma, so the skin
    # confidence term cannot see the other person's cheek inside this face's
    # aligned crop. Their own landmark hull can be projected in and subtracted.
    # rival_cut 0 disables it; raise toward 1.0 to trim contact harder.
    "rival_cut":        0.85,
    "rival_feather":    0.09,

    # --- relative identity admission (v11.2.79) ---------------------------
    # A slot that had locked onto a person accepted a later detection only if
    # it matched that ONE stored frame at >= 0.38 (>= 0.40 after a gap), and a
    # second absolute floor of 0.32 sat after pairing. Measured on the real
    # tracker: a returning person re-binds ~100% of the time at similarity 0.45,
    # 90% at 0.37, and 0% at 0.33 and below - for any gap length, permanently,
    # because the lock is only refreshed by faces that clear the wall.
    # With two or more identified people the better question is "which person
    # is this, relative to the others?", which is easy: different people sit
    # near 0 against each other's locks.
    #
    # These three numbers set how readily a face below the old wall is admitted.
    # Defaults recover a person down to similarity ~0.26 with bystander false
    # binds at baseline for ordinary recognition noise. If a LOOK-ALIKE
    # bystander (similar enough to be mistaken for a target) is being swapped,
    # tighten to floor 0.30 / margin 0.18 / confirm 3: that gives up recovery
    # below ~0.32 and cuts the sustained look-alike case from 43% to 4%.
    "trk_rel_floor":    0.25,   # never admit below this similarity
    "trk_rel_margin":   0.15,   # must beat EVERY other identified person by this
    "trk_rel_confirm":  2,      # consecutive consistent detections for a NEW acquisition

    # --- occluder rejection (v11.2.75) ------------------------------------
    # The previous occluder gate could not fire at all: it searched 2.24% of
    # the crop and then demanded a connected blob of at least 4% of the crop,
    # so the minimum area was larger than the whole search window and it
    # returned "nothing is occluded" on every frame of every job. Measured
    # against ice cream, a spoon and a hand: 0.00% removed in all cases.
    #
    # The replacement needs four things to agree before it cuts: the pixel is
    # off this face's own skin colour, it is off this face's own LEARNED
    # appearance at that spot (so a beard, glasses or a birthmark are kept),
    # the blob reaches the edge of the face or is large (so lips and an open
    # mouth are kept), and it is big enough to matter.
    #
    # Thresholds are in units of the face's own chroma/luma spread, so they
    # mean the same thing on any skin tone under any light. LOWER occ_chroma /
    # occ_luma to catch more (e.g. a pale pink lolly or a low-contrast metal
    # spoon); raise them if anything is being cut that should not be.
    "occ_chroma":       2.6,
    "occ_luma":         2.6,
    "occ_ref_chroma":   2.6,
    "occ_ref_luma":     2.6,
    "occ_min_frac":     0.010,
    "occ_big_frac":     0.045,
    "occ_rim":          0.055,
    "occ_rim_frac":     0.02,
    "occ_out_frac":     0.08,
    "occ_ref_ema":      0.10,
    "occ_ref_warm":     12,     # frames before the model may veto anything
    "occ_work":         192,    # working resolution; cost and memory are fixed by this
    "occ_open":         0.45,   # how fast a hole OPENS (was effectively 0.10 - too slow to matter)
    "occ_close":        0.22,

    # --- plate matching: grain and motion blur (v11.2.72) -----------------
    # A restored face is denoised and sharp; the footage around it is neither.
    # That spatial-frequency mismatch is the single most reliable "this is
    # CGI" cue, and no amount of colour matching hides it - colour matching
    # works on tone, this is texture. Both passes MEASURE the plate and match
    # it, so on clean, static footage they do nothing at all.
    # Set grain_strength or mblur_strength to 0.0 to disable either outright.
    # The restored crop is kept at the resolution the face's on-screen size
    # justifies instead of being crushed back to the swapper's 128 (which
    # destroyed ~85% of the restoration and then up-sampled the remains).
    # This is the ceiling on that. 512 = full quality; 256 = most of the
    # visible gain at about a third of the extra cost; 128 = old behaviour.
    "restore_crop_max": 512,
    "grain_strength":   0.90,    # fraction of the measured grain deficit restored
    "grain_max":        9.0,     # hard cap on added sigma, 8-bit levels
    "grain_chroma":     0.35,    # chroma grain relative to luma; 0 = luma only
    "grain_ema":        0.25,    # temporal smoothing of the grain estimate
    "mblur_strength":   0.85,    # fraction of the measured sharpness excess removed
    "mblur_max":        0.055,   # blur length cap, fraction of the crop
    "mblur_ema":        0.30,
    # v11.2.90 (SDOS-090). adaptive_key = 0 restores v11.2.89 exactly.
    "adaptive_key":     1,      # extra key frames (detection + swap network) while a face moves or changes fast; Best/Balanced/Fast only
    "adaptive_key_move": 0.08,  # an extra swap once the face has travelled this many face widths since the last swap (0.08 = 30 px of a 370-px face)
    "adaptive_key_change": 0.20,  # ...or its look has changed this much (summed per frame since the last swap; 0.002 = noise, 0.03 = talking, 0.3 = a fast turn)
    "adaptive_key_min_gap": 1,  # frames between two key frames, at least
    "adaptive_key_max_frac": 0.60,  # extra key frames never exceed this share of all frames (bounds the extra run time)
    # v11.2.91 (SDOS-091) occlusion net. occ_net = 0 restores v11.2.90 exactly.
    "occ_net":          1,      # a trained occlusion model (FaceFusion's XSeg) cuts what is in front of the mouth/chin: food, a cup, a hand
    "occ_net_blur":     3.0,
    "occ_net_hull_erode": 0.08, # only inside the face's own outline, this far in: the edge of the swap is not touched
    "occ_net_core_y":   0.58,   # a cut must reach the mouth/chin zone (below this row of the face crop...)
    "occ_net_core_x":   0.17,   # ...within this distance of the centre line)
    "occ_net_core_min": 0.002,  # ...by at least this share of the crop; hair over the cheeks, beards and shadows are left alone
    "mblur_k":          6.0,     # anisotropy deficit -> kernel length; see swap_engine

    # The 106-point hull is the only pose-DEPENDENT term in an otherwise
    # pose-normalised mask, so it is what makes the silhouette breathe on a yaw
    # turn. Lower = steadier outline on profile turns, slower to follow a real
    # change in face shape.
    "hull_ema":         0.22,

    # --- multi-face association -------------------------------------------
    "trk_gate_new":     0.12,    # virgin slots bind on spatial; identity locks after
    "trk_gate_hold":    0.10,    # ...and to KEEP an established one (deliberately low)
    "trk_lock_hits":    4,       # frames before a track counts as established
    "trk_cross_iou":    0.12,    # tracks this close are "crossing" -> embeddings frozen
    "trk_flip_margin":  0.14,    # identity margin needed to justify a label flip
    "trk_flip_frames":  5,       # ...sustained for this many consecutive frames
    "trk_max_missed":   24,      # carry-through budget before the track gives up
    "trk_alpha":        0.42,    # bbox smoothing on update
    # One-Euro landmark smoothing (keys must exist in swap_engine._P to apply)
    "kps_min_cutoff":   0.08,
    "kps_beta":         0.040,
}

# Occlusion net for v11.2.91 (SDOS-091): FaceFusion's XSeg face occluder, downloaded once at model load.
# Licence: the XSeg lineage comes from DeepFaceLab (GPL-3.0); FaceFusion publishes the ONNX export.
OCC_NET_URL = os.environ.get("PHOENIX_OCC_NET_URL",
                             "https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/xseg_2.onnx")
OCC_NET_SHA256 = "cd9a0879eaf43841d765472cf1f8c330dbf9dcb03da0eace93e95f3bcc399042"
OCC_NET_BYTES = 70324286

# "Cinematic (clarity + smooth)" enhancer since v11.2.91 (SDOS-091): subtle glow on lit skin, gentle HDR, vibrance.
# Each 0 = that touch off. glow 0.18 = up to 18 % of a screen blend on the brightest skin; hdr 0.12 = 12 % compression
# of large-scale light and 12 % lift of fine detail; vibrance 0.12 = muted colours up to +12 %, strong colours unchanged.
ENHANCE_CINEMATIC = {"glow": 0.18, "hdr": 0.12, "vibrance": 0.12}

# "GPEN (fast restore)" face restorer since v11.2.92 (SDOS-092): GPEN-BFR-256 (FaceFusion's ONNX export), downloaded at
# the first job that asks for it. About 0.2 s per swapped face on 2 CPUs (GFPGAN: about 3 s). "CodeFormer" runs it too.
# Licence: GPEN is published for academic / non-commercial use.
GPEN_URL = os.environ.get("PHOENIX_GPEN_URL",
                          "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gpen_bfr_256.onnx")
GPEN_SHA256 = "bad8bf0426873828df2dbf4e3b3d9ababba9da7965b8b72426569486f7ae5c25"
GPEN_BYTES = 75792988
# blend: share of the restored face mixed over the plain upscale (1 = restorer only, 0 = off).
# sharp_cap: how much finer the face may be than the footage. 1.25 was cutting a soft shot to a few percent.
ENHANCE_GPEN = {"blend": 0.6, "sharp_cap": 1.25, "steady": 0.5, "blend_ema": 0.6}   # v11.2.240: blend_ema eases the amount of restoration from the frame before (0 = 11.2.239)

# The 3D effect's "AI scene depth" since v11.2.224 (SDOS-224): Depth Anything V2 Small, ONNX export by onnx-community, pinned to
# a revision; downloaded at the first job that asks for it. Licence: Apache-2.0 (the Small model only; Base / Large are not).
DEPTH_NET_URL = os.environ.get("PHOENIX_DEPTH_NET_URL",
                               "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/"
                               "4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx")
DEPTH_NET_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
DEPTH_NET_BYTES = 99060839
