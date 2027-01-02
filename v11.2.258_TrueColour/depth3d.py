"""v11.2.217 (SDOS-217): a 3D look for the finished video, seen without glasses (Ultra only; the app's "3D effect").

A flat screen cannot show two different pictures to the two eyes, so true stereo needs glasses or a 3D screen. What it can show
is depth the eye reads from motion and overlap. Two effects, alone or together:

  popout  "pop-out frame": two thin white bars stand over the picture; the people are cut out and drawn in front of the bars,
          so they seem to step out of the screen (the bars are the screen's plane, the people in front of it).
  depth   "depth motion" (2.5D): each frame gets a depth - the people near, the background far, and the lower part of the
          background (the floor) nearer than the top - and the view sways gently from side to side: near things shift more
          than far ones (motion parallax), as when the head moves in front of a real scene.
  popout_depth  both: the sway, then the bars over the swayed picture.
  look    "depth look" (v11.2.218, no bars): the people as filmed; the background behind them a little softer and darker, with a
          faint shadow of the people on it - they stand forward of it, like a cut-out in a diorama.
  look_depth  the depth look with the sway.
  anaglyph / sbs / tb  (v11.2.256, SDOS-256) for 3D glasses: TWO views, one per eye, made from the same depth - the background behind
          the screen, the people at it and a little in front. anaglyph = red-cyan paper glasses (red on the LEFT eye; any screen),
          sbs = side by side and tb = top and bottom (a 3D TV, a projector or a VR headset; each view at half size, and the stream
          says how it is packed, so most players switch by themselves). Nothing sways: the depth comes from the two eyes.

The people are found by MediaPipe's multiclass selfie segmenter (the same model the Skin tone step uses, skin_tone.py): every
class but background is a person. Its mask is refined along the picture's own edges (guided filter) and steadied over time
(a mask follows at 55 % per frame; on a new shot - the mask AND the picture both change a lot - it is taken at once). Without the
model nothing is changed (the job is delivered as it is, and the log says why).

v11.2.224 (SDOS-224) "Extra strong" (the app's 3D strength) and "AI scene depth":
  Extra strong  twice the Normal sway, and - so a larger sway does not stretch the background around the people - the frame is
          drawn in two layers: the background, with the people taken out and what is behind them put back (seen in other frames,
          the camera's own motion followed; where never seen, filled from around them), and the people over it, each moved by its
          own depth. With it: distance haze on the background (it fades towards a light, slightly cool tone the farther it is) and
          a little more clarity on the people (depth look only), and a slow "vertigo" push - the background grows and shrinks,
          the people keep their size.
  AI scene depth  (Ultra, with motion) every frame's depth from Depth Anything V2 Small (Apache-2.0, ONNX, 252 px high, about
          0.3 s a frame on 2 CPUs): the background is no longer a flat wall - nearer things in it (a table, a chair, a lamp)
          move more than the wall behind them. The people stay one solid piece each at the front (their faces keep their shape,
          SDOS-222); the background's depth is smoothed over frames (the model's own jitter) and never comes in front of them.

v11.2.226 (SDOS-226) "3D motion": sway (as before) or camera orbit. In the sway the screen's plane is in the middle of the scene, so
  the people swing one way and the background the other (and a slow push in and out, a little up and down). In the camera orbit
  the plane is the people's own: like a camera moving round a subject it keeps pointing at, the people stay where they are and
  only the background slides behind them, sideways only (no up-down, no push, no vertigo). The people and the background keep
  the same depth difference as in the sway.

Colour: frames are read and written by ffmpeg with the BT.709 matrix both ways (as the job's own encoder writes them), so
the pass adds only the codec's own noise (swscale's accurate rounding: without it the round trip came out 2 levels darker). The audio is copied as it is.
"""
import json
import logging
import math
import os
import subprocess
import threading
import time

import cv2
import numpy as np

MODES = ("none", "popout", "depth", "popout_depth", "look", "look_depth", "anaglyph", "sbs", "tb")
STEREO_MODES = ("anaglyph", "sbs", "tb")
# Dubois' red-cyan anaglyph matrices (RGB): the least ghosting of the usual mixes, colours largely kept. White stays white.
_DUBOIS_L = np.float32([[0.456100, 0.500484, 0.176381], [-0.040082, -0.037825, -0.015759], [-0.015216, -0.020597, -0.005469]])
_DUBOIS_R = np.float32([[-0.043471, -0.087939, -0.001555], [0.378476, 0.733640, -0.018450], [-0.072153, -0.112929, 1.226359]])
P = {
    "work_long": 640,        # the masks and the depth are made at this long side (then scaled to the frame)
    "bar_x": (0.30, 0.70),   # the bars' centres (share of the width)
    "bar_w": 0.013,          # the bars' width (share of the width; at least 4 px)
    "bar_level": 245,        # the bars' grey level (white, not glaring)
    "person_min": 0.004,     # less than this share of the frame clearly a person (alpha over 0.5) is nobody (v11.2.219: was the
                             # mean alpha, which a faint haze over an empty scene passed)
    "fade_sec": 0.5,         # v11.2.219: the effect fades in / out over this long as people come and go (at once on a new shot)
    "mask_follow": 0.55,     # a mask changing a little follows at this rate per frame ...
    "mask_jump": 0.18,       # ... a change of this much (mean over the frame) is followed at once ...
    "mask_slow_at": 0.03,    # (v11.2.219) a mask change over this (mean) is followed more slowly, down to 35 % of mask_follow
    "cut_luma": 22.0,        # ... (v11.2.219) when the picture itself changed this much too (mean grey levels): a new shot. A large
                             # mask change in a picture changing gradually (a cross-fade, someone leaving) is followed smoothly
    "guide_eps": 0.004,      # the guided filter's smoothness (0-1 grey levels squared)
    "sway_amp": 0.016,       # the sway: near against far, at most this share of the width ...
    "sway_period": 4.0,      # ... once to each side and back in this many seconds
    "sway_vert": 0.30,       # ... with this much of it up and down (a slow ellipse)
    "depth_floor": 0.35,     # the background's depth from top (0) to bottom (this much)
    "depth_person": 1.0,     # the people's depth
    "depth_focus": 0.45,     # the depth that stays still (the screen's plane): people move one way, the far background the other
    "depth_blur": 0.018,     # the depth is softened over this share of the width (no tearing at the people's outline)
    "zoom": 1.035,           # a slight zoom so the sway never shows the frame's border
    # v11.2.218 "depth look" (no bars): the background softened and dimmed a little, a faint shadow behind the people
    "look_blur": 0.0045,     # the background's blur (Gaussian sigma, share of the width: ~6 px at 1280; a phone's mild portrait look)
    "look_dim": 0.88,        # the background's brightness (1 = as filmed)
    "look_shadow": 0.22,     # the shadow's strength (share of the brightness taken away, at most) ...
    "look_shadow_off": (0.006, 0.010),   # ... its offset (right, down; share of the width) ...
    "look_shadow_soft": 0.012,           # ... and its softness (sigma, share of the width)
    "crf": "18", "preset": "faster",
    # v11.2.220: more depth
    "round": 0.0,            # v11.2.222: off (was 0.35 in 11.2.220-221: it moved a person's middle more than their outline,
                             # which bent the face - narrower, then wider - as the view swayed). The people are rounded: their outline this much farther than their middle (they turn a little, like solid
                             # figures, instead of sliding as flat cut-outs)
    "round_reach": 0.07,     # ... the middle is this far in from the outline (share of the width)
    "rigid": 1,              # v11.2.222: each person moves as one solid piece - their whole outline at their depth - and the
                             # change of depth to the background happens OUTSIDE them, in the background around them
                             # (11.2.217-221 softened the depth across the outline, so a face's edges moved less than its middle)
    "rigid_band": 0.035,     # ... the background band around the people that takes up the difference (share of the width)
    # v11.2.224: "Extra strong" (strength >= extra_at) and the AI scene depth
    "extra_at": 1.9,         # the strength factor from which the Extra features are on (Extra = 2.0)
    "fill_grow": 0.012,      # the people's mask grown by this (share of the width): what the background layer takes out
    "fill_track": 300,       # background points followed from frame to frame (the camera's own motion, for what was behind)
    "fill_age": 0.5,         # ... what was behind the people is used for this many seconds after it was last seen (older, it has
                             # drifted: the camera's motion is followed as one flat piece, a real scene's depth is not)
    "layered": 0,            # v11.2.225: 0 = Extra strong / the AI scene depth use the single warp of Strong (a rigid person, the background
                             # around them stretching); 1 = the two-layer picture of 11.2.224, which left ghosts (patches of guessed background
                             # beside the people, a pale outline) wherever it had to invent what was behind them
    "band_ref": 1.5,         # the soft band around the people (rigid_band) is wider for a strength over this (x strength / band_ref), so the larger
                             # motion of Extra strong stretches the background over as much, in proportion, as Strong does
    # v11.2.227 (SDOS-227): the camera orbit moves the background like a camera moving sideways: all of it by the same amount
    "orbit_bg": 0.0,         # the background's depth in the orbit: one flat plane, far (no floor gradient: that made the top slide more than the bottom,
                             # so straight vertical edges leant)
    "orbit_ai": 0.25,        # with the AI scene depth: this share of its variation round its median is kept (all of it was wavy on a wall; half still leant lines 14 px)
    "orbit_band": 0.6,       # the soft band round the people, times this in the orbit: narrower than the sway's - the background is held still only at the
                             # people's own outline (2.0 made lines beside the people bend 20-30 px; 0.6 keeps them straight)
    "orbit_amp": 0.85,       # the orbit's sideways move, times this (the people are still, so the background's move alone makes the same difference of depth)
    "orbit_cut": 0.45,       # in the orbit only alpha over this counts as a person (the segmenter's faint answers over the background, x4, made bumps of
                             # "person depth" that stood still while the picture around slid: waves)
    "haze": 0.0,             # v11.2.225: off (0.28 in 224 washed the background out, 0.14 still left a milky veil beside the people)
    "haze_tone": (6.0, 0.0, -4.0),   # ... the tone: the background's mean lifted towards light grey, a little cool (B, G, R)
    "clarity": 0.10,         # the people's local contrast, added (depth look, Extra; v11.2.225: 0.15 - on the people's own colours only)
    "pop_sat": 1.04,         # the people's colour, times this (depth look, Extra; was 1.06)
    # v11.2.225 (SDOS-225): no ghosts around the people in the two-layer picture (Extra strong, or the AI scene depth)
    "fg_core": 0.80,         # the people's solid part: alpha over this. Outside it (the soft outline) the colours are the solid part's, spread out ...
    "fg_reach": 0.015,       # ... over this much (share of the width): the old background colour in the outline no longer travels with the person
    "fill_q": 4,             # what is behind the people is made at 1/4 of the frame's size (diffused in from the background around them)
    "fill_plate": 0,         # 1: use what was seen behind the people in earlier frames (0: not - it left trails of what the segmenter missed)
    "vertigo": 0.035,        # the far background grows up to this much and back, the people keep their size (Extra) ...
    "vertigo_period": 8.0,   # ... over this many seconds
    "ai_short": 252,         # the AI depth's input: its short side (a multiple of 14)
    "ai_follow": 0.45,       # the AI depth follows at this rate per frame (the model's own jitter, smoothed; at once on a new shot)
    "ai_range_follow": 0.10, # its normalisation (the background's near / far levels) follows at this rate
    "ai_bg_max": 0.85,       # the background's depth from the AI spans 0 (farthest) to this (nearest); the people are 1.0
    "ai_soft": 0.010,        # the AI depth softened over this share of its width (no tearing at depth edges)
    # v11.2.256 (SDOS-256): the two views for 3D glasses
    "stereo_sep": 0.022,     # how far apart the two views put the farthest background and a person, share of the width, at Normal
                             # (x the 3D strength: 1.4 % / 2.2 % / 3.3 % / 4.4 % - inside what the eyes join comfortably on a phone or a TV)
    "stereo_conv": 0.90,     # the depth that lies on the screen (the people are 1.0): they stand at it and a little in front
    "stereo_round": 0.16,    # a person's middle this much nearer than their outline (a face has volume, not a flat card)
    "stereo_ai_bg": 0.60,    # with the AI scene depth: the background spans 0 (farthest) to this, clear of the people
    # v11.2.257 (SDOS-257): red-cyan for a phone or tablet: natural colours, and an Extra strong that comes out of the screen
    "ana_dubois": 0,         # 1: 11.2.256's mix (less ghosting, colours muted and olive)
    # v11.2.258 (SDOS-258): against the green look THROUGH the glasses (the cyan lens lets through much more light than the red one): green and a little blue
    # are held back. 0 = none, 1 / 2 / 3 = a little / more / most. PHOENIX_3D_WARM on the Space sets it.
    "ana_warm": 2,
    "ana_red_tame": 0.25,    # only very strong reds lose this much of their colour (one eye sees them bright and the other dark: they shimmer)
    "ana_luma": 0.0,         # this much of the left view's brightness goes into the red channel (steadier for the two eyes)
    "ana_gamma": 0.92,       # a little brighter: the lenses take light away (v11.2.258: all three colours by the same factor - lifted one by one, skin lost red)
    "ana_extra_sep": 0.064,  # Extra strong, red-cyan only: the views up to this far apart (side by side / top-bottom keep 0.044: big TVs) ...
    "ana_extra_conv": 0.78,  # ... the screen just behind the faces, so they come out of it without wide fringes on them ...
    "ana_extra_round": 0.26, # ... and more volume in them
    "ana_edge": 0.07,        # near the frame's border nothing comes out of the screen (a thing cut by the border in front of it tires the eyes)
    "push": 0.012,           # a slow push in and out: near things grow and shrink this much more than far ones (looming), once
                             # every two sways
}
_ANA_WARM = ((1.0, 1.0, 1.0), (1.0, 0.97, 1.0), (0.98, 0.94, 1.0), (0.96, 0.87, 1.0))    # v11.2.258: blue x, green x, red's gamma (1 = red untouched; lifting red tinted dark skin)
STRENGTH = {"subtle": 0.65, "normal": 1.0, "strong": 1.5, "extra": 2.0}     # v11.2.220 / 224 (extra): the app's "3D strength"
BLUR = {"none": 0.0, "light": 0.5, "normal": 1.0}                # v11.2.221: the app's "Background blur" (depth look only)


def parse_blur(v):
    """The app's background blur -> its factor (Light for anything unknown or missing)."""
    return float(BLUR.get(str(v or "light").strip().lower(), 0.5))


def parse_strength(v):
    """The app's 3D strength -> its factor (Normal for anything unknown)."""
    s = str(v or "normal").strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    s = {"extrastrong": "extra", "max": "extra"}.get(s, s)
    return float(STRENGTH.get(s, 1.0))


MOTIONS = ("sway", "orbit")


def parse_motion(v):
    """v11.2.226: the app's "3D motion" -> "sway" (anything unknown or missing) or "orbit"."""
    s = str(v if v is not None else "").strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    return "orbit" if s.startswith(("orbit", "cameraorbit", "camera")) else "sway"


def parse_ai(v):
    """v11.2.224: the app's "AI scene depth" switch -> bool (off for anything unknown or missing)."""
    return str(v if v is not None else "").strip().lower() in ("1", "true", "on", "yes", "ai")


def parse_mode(v):
    """The app's setting -> one of MODES ("none" for anything unknown)."""
    if v is None:
        return "none"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        i = int(v)
        return MODES[i] if 0 <= i < len(MODES) else "none"
    s = str(v).strip().lower().replace("-", "").replace(" ", "").replace("_", "")
    s = {"redcyan": "anaglyph", "glasses": "anaglyph", "3dglasses": "anaglyph", "6": "anaglyph", "sidebyside": "sbs", "7": "sbs",
         "topbottom": "tb", "overunder": "tb", "8": "tb"}.get(s, s)
    if s in STEREO_MODES:
        return s
    return {"": "none", "none": "none", "off": "none", "0": "none",
            "popout": "popout", "popoutframe": "popout", "1": "popout",
            "depth": "depth", "depthmotion": "depth", "2.5d": "depth", "25d": "depth", "2": "depth",
            "popoutdepth": "popout_depth", "popout+depth": "popout_depth", "depthpopout": "popout_depth",
            "both": "popout_depth", "3": "popout_depth",
            "look": "look", "depthlook": "look", "depthlooknobars": "look", "nobars": "look", "4": "look",
            "lookdepth": "look_depth", "depthlook+motion": "look_depth", "depthlook+motionnobars": "look_depth",
            "depthlookmotion": "look_depth", "lookmotion": "look_depth", "5": "look_depth"}.get(s, "none")


def _seg_bg(rgb256):
    """256x256 RGB -> the background chance (float32 0-1), or None without the model (skin_tone's segmenter)."""
    try:
        import skin_tone as _ST
        r = _ST._skin_prob(rgb256)
        return None if r is None else r[1]
    except Exception as e:
        logging.debug("3D: segmenter failed: %s", e)
        return None


def _guided(guide_gray, src, r, eps):
    try:
        return cv2.ximgproc.guidedFilter(guide_gray, src, r, eps)
    except Exception:
        # (no contrib build: a plain guided filter with box means)
        I = guide_gray.astype(np.float32)
        p = src.astype(np.float32)
        k = (2 * r + 1, 2 * r + 1)
        mI, mp_ = cv2.blur(I, k), cv2.blur(p, k)
        cIp = cv2.blur(I * p, k) - mI * mp_
        vI = cv2.blur(I * I, k) - mI * mI
        a = cIp / (vI + eps)
        b = mp_ - a * mI
        return cv2.blur(a, k) * I + cv2.blur(b, k)


# --- v11.2.224: the AI scene depth (Depth Anything V2 Small, ONNX) -------------------------------------------------------------
_DN = {"sess": None, "error": None, "input": None}
_DN_LOCK = threading.Lock()


def _dn_conf():
    try:
        import config as _cfg
        return (getattr(_cfg, "DEPTH_NET_URL", ""), getattr(_cfg, "DEPTH_NET_SHA256", ""), int(getattr(_cfg, "DEPTH_NET_BYTES", 0) or 0))
    except Exception:
        return ("", "", 0)


def depth_net(threads=2):
    """The depth model's session (downloaded once, its size and sha256 checked), or None - _DN["error"] says why. Tried once per
    process: a failed download is not retried for every job."""
    with _DN_LOCK:
        if _DN["sess"] is not None or _DN["error"]:
            return _DN["sess"]
        import hashlib, shutil, urllib.request
        url, want, nbytes = _dn_conf()
        if not url:
            _DN["error"] = "no model URL configured"
            return None
        path = None
        for d in [x for x in (os.environ.get("PHOENIX_MODEL_DIR", ""), "/data/phoenix_models", os.path.expanduser("~/.phoenix_models"),
                              "/tmp/phoenix_models") if x]:
            try:
                os.makedirs(d, exist_ok=True)
                if os.access(d, os.W_OK):
                    path = os.path.join(d, "depth_anything_v2_small.onnx")
                    break
            except Exception:
                continue
        if path is None:
            _DN["error"] = "no writable model folder"
            return None

        def _ok(fp):
            try:
                if nbytes and os.path.getsize(fp) != nbytes:
                    return False
                h = hashlib.sha256()
                with open(fp, "rb") as f:
                    for blk in iter(lambda: f.read(1 << 20), b""):
                        h.update(blk)
                return (not want) or h.hexdigest() == want
            except Exception:
                return False
        t0 = time.time()
        try:
            if not (os.path.isfile(path) and _ok(path)):
                tmp = path + ".part"
                try:
                    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                        shutil.copyfileobj(r, f, 1 << 20)
                    if not _ok(tmp):
                        raise RuntimeError("the download failed its size / sha256 check")
                    os.replace(tmp, path)
                finally:
                    if os.path.isfile(tmp):
                        os.remove(tmp)
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            _DN["input"] = sess.get_inputs()[0].name
            _DN["sess"] = sess
            logging.info("3D: AI scene depth ready: Depth Anything V2 Small (%.0f MB) · %.1fs", os.path.getsize(path) / 1e6, time.time() - t0)
        except Exception as e:
            _DN["error"] = "%s: %s" % (type(e).__name__, str(e)[:160])
            logging.warning("3D: AI scene depth unavailable (%s) - the 3D effect runs without it", _DN["error"])
        return _DN["sess"]


MOTION_MODES = ("depth", "popout_depth", "look_depth")


class Effect3D:
    """Frame by frame: apply(frame_bgr, index) -> frame_bgr. fps sets the sway's speed."""

    def __init__(self, mode, width, height, fps, strength="normal", blur="light", ai=False, motion="sway"):
        self.mode = parse_mode(mode)
        # v11.2.226: the camera orbit - the still plane is the people's (they do not move), sideways only, no push, no vertigo
        self.orbit = parse_motion(motion) == "orbit" and self.mode in MOTION_MODES
        self.focus = float(P["depth_person"]) if self.orbit else float(P["depth_focus"])
        self.sway_vert = 0.0 if self.orbit else float(P["sway_vert"])
        self.push_amt = 0.0 if self.orbit else float(P["push"])
        self.vertigo_amt = 0.0 if self.orbit else float(P["vertigo"])
        self.k = parse_strength(strength)                    # v11.2.220
        self.blur = parse_blur(blur)                         # v11.2.221
        # v11.2.224: Extra strong, and the AI scene depth (motion modes only); both draw the frame in two layers
        self.extra = self.k >= float(P["extra_at"])
        self.stereo = self.mode in STEREO_MODES                   # v11.2.256
        self.ai_asked = bool(ai) and (self.mode in MOTION_MODES or self.stereo)
        self.ai = depth_net() if self.ai_asked else None
        self.layered = bool(int(P["layered"])) and self.mode in MOTION_MODES and (self.extra or self.ai is not None)
        self.sep, self.conv, self.volume_amt = float(P["stereo_sep"]) * self.k, float(P["stereo_conv"]), float(P["stereo_round"])
        if self.mode == "anaglyph" and self.extra:                # v11.2.257
            self.sep, self.conv, self.volume_amt = float(P["ana_extra_sep"]), float(P["ana_extra_conv"]), float(P["ana_extra_round"])
        self._edge = None
        try:
            self.warm = int(os.environ.get("PHOENIX_3D_WARM", "").strip() or P["ana_warm"])       # v11.2.258
        except ValueError:
            self.warm = int(P["ana_warm"])
        self.plate = self.known = self.prev_sg = self.prev_grown = None
        self.ai_d = self.ai_lo = self.ai_hi = None
        self.bgd_w = None
        self.W, self.H, self.fps = int(width), int(height), float(fps or 30.0)
        s = P["work_long"] / float(max(self.W, self.H))
        self.w, self.h = max(16, int(round(self.W * min(1.0, s)))), max(16, int(round(self.H * min(1.0, s))))
        self.prev = None
        self.prev_g = None
        self.fx_w = 0.0           # v11.2.219: the effect's strength (0-1), following whether people are there
        self._jump = True         # (the first frame is taken as it is: no fade-in at the start of the video)
        self.stats = {"frames": 0, "person_frames": 0, "no_model": 0, "jumps": 0, "ms": 0.0,
                      "ai_ms": 0.0, "ai_frames": 0, "hole_px": 0, "hole_seen_px": 0, "track_fail": 0}
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.xx, self.yy = xx, yy
        self.floor = (yy / max(1.0, self.H - 1.0)) * float(P["depth_floor"])
        bw = max(4, int(round(P["bar_w"] * self.W)))
        self.bars = np.zeros((self.H, self.W), np.float32)
        for c in P["bar_x"]:
            x0 = int(round(c * self.W - bw / 2.0))
            self.bars[:, max(0, x0):min(self.W, x0 + bw)] = 1.0

    # --- the people ---------------------------------------------------------------------------------------------------
    def person_alpha(self, frame):
        """The people's alpha (H x W float32 0-1), or None without the segmenter."""
        small = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        side = max(self.w, self.h)
        sq = np.zeros((side, side, 3), np.uint8)
        oy, ox = (side - self.h) // 2, (side - self.w) // 2
        sq[oy:oy + self.h, ox:ox + self.w] = small
        rgb = cv2.cvtColor(cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        bg = _seg_bg(rgb)
        if bg is None:
            self.stats["no_model"] += 1
            return None
        m = 1.0 - cv2.resize(bg.astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR)
        m = np.clip(m[oy:oy + self.h, ox:ox + self.w], 0.0, 1.0)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        m = np.clip(_guided(g, m, max(2, int(round(0.012 * self.w))), float(P["guide_eps"])), 0.0, 1.0)
        pic = None if self.prev_g is None or self.prev_g.shape != g.shape else float(np.abs(g - self.prev_g).mean()) * 255.0
        self.prev_g = g
        if self.prev is not None and self.prev.shape == m.shape:
            if float(np.abs(m - self.prev).mean()) >= float(P["mask_jump"]) and pic is not None and pic >= float(P["cut_luma"]):
                self.stats["jumps"] += 1                    # a new shot: at once
                self._jump = True
            else:
                # v11.2.219: a large change without a new shot (a cross-fade, someone leaving) is followed more slowly, so
                # the look behind the people changes over a few frames instead of in one
                ch = float(np.abs(m - self.prev).mean())
                a = float(P["mask_follow"]) * float(np.clip(float(P["mask_slow_at"]) / max(ch, 1e-6), 0.35, 1.0))
                m = a * m + (1.0 - a) * self.prev
        self.prev = m
        return cv2.resize(m, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

    # --- the sway -------------------------------------------------------------------------------------------------------
    def _rounded(self, alpha):
        """v11.2.220: the people's depth, rounded: 1 in their middle, (1 - round) at their outline."""
        r = float(P["round"])
        if r <= 0.0:
            return alpha
        small = cv2.resize(alpha, (self.w, self.h), interpolation=cv2.INTER_AREA)
        m = (small > 0.5).astype(np.uint8)
        if not m.any():
            return alpha
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        core = np.clip(dist / max(1.0, float(P["round_reach"]) * self.w), 0.0, 1.0)
        core = cv2.GaussianBlur(core, (0, 0), max(1.0, 0.01 * self.w))
        core = cv2.resize(core, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return alpha * (1.0 - r + r * core)

    def _person_depth(self, alpha):
        """v11.2.222: the people's depth field. Rigid: the depth of a person is the same all over them, up to and past their
        outline (the mask grown by the band, softened only beyond its middle), so a person - their face - is moved as one piece
        and keeps its shape; the background just around them is what stretches. With rigid = 0: as 11.2.217-221."""
        if not bool(int(P.get("rigid", 1))):
            return self._rounded(alpha) * float(P["depth_person"])
        band = max(4, int(round(float(P["rigid_band"]) * self.w * max(1.0, self.k / float(P["band_ref"])) * (float(P["orbit_band"]) if self.orbit else 1.0))))      # v11.2.225: wider for Extra
        small = cv2.resize(alpha, (self.w, self.h), interpolation=cv2.INTER_AREA)
        m = (small > (float(P["orbit_cut"]) if self.orbit else 0.25)).astype(np.uint8)
        grown = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1)))
        soft = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), band / 2.5)
        soft = np.maximum(soft, cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band + 1, band + 1))).astype(np.float32))
        soft = cv2.resize(soft, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        core = np.clip((alpha - float(P["orbit_cut"])) * 4.0, 0.0, 1.0) if self.orbit else np.clip(alpha * 4.0, 0.0, 1.0)
        return np.maximum(soft, core) * float(P["depth_person"])

    def _maps(self, alpha, index, bgd=None):
        d = self.floor.copy() if bgd is None else np.asarray(bgd, np.float32).copy()          # v11.2.225: the AI scene depth, when asked
        if self.orbit:                                                  # v11.2.227: one flat plane, far; the AI depth only as far as it is steady
            base = float(P["orbit_bg"])
            d = (np.full(d.shape, base, np.float32) if bgd is None else
                 np.clip(base + float(P["orbit_ai"]) * (d - float(np.median(d))), -0.3, 0.6).astype(np.float32))
        if alpha is not None:
            pd = self._person_depth(alpha)
            if bool(int(P.get("rigid", 1))):
                d = np.maximum(d, pd)          # (the people's field is already soft OUTSIDE them; not softened again)
            else:
                d = np.maximum(d, pd)
                k = max(3, int(round(P["depth_blur"] * self.W)) | 1)
                d = cv2.GaussianBlur(d, (0, 0), k / 2.0)
        else:
            k = max(3, int(round(P["depth_blur"] * self.W)) | 1)
            d = cv2.GaussianBlur(d, (0, 0), k / 2.0)
        ph = 2.0 * math.pi * (index / max(1.0, self.fps)) / float(P["sway_period"])
        A = float(P["sway_amp"]) * self.W * self.k * (float(P["orbit_amp"]) if self.orbit else 1.0)
        # the still plane: the screen's (sway) - or, in the camera orbit, the people's, blended in as people are present (fx_w), so an
        # empty scene sways as it always did and people fading in or out do not make it jump
        fo = self.focus if not self.orbit else float(P["depth_focus"]) + (self.focus - float(P["depth_focus"])) * float(self.fx_w)
        rel = d - fo
        dx = A * math.sin(ph) * rel
        dy = A * self.sway_vert * math.sin(ph + math.pi / 2.0) * rel
        # v11.2.220: the slow push in and out - near things grow more than far ones
        sc = 1.0 + self.push_amt * self.k * math.sin(ph / 2.0) * rel
        if self.extra:
            # v11.2.224: the slow vertigo - the far background grows and shrinks, the people (depth 1) keep their size
            vt = 0.5 - 0.5 * math.cos(2.0 * math.pi * (index / max(1.0, self.fps)) / float(P["vertigo_period"]))
            sc = sc * (1.0 + self.vertigo_amt * vt * np.clip(1.0 - d / float(P["depth_person"]), 0.0, 1.0))
        z = 1.0 + (float(P["zoom"]) - 1.0) * self.k
        cx, cy = (self.W - 1) / 2.0, (self.H - 1) / 2.0
        mx = (cx + (self.xx - cx) / (z * sc) - dx).astype(np.float32)
        my = (cy + (self.yy - cy) / (z * sc) - dy).astype(np.float32)
        return mx, my

    # --- v11.2.256: two views, one per eye (3D glasses) ------------------------------------------------------------
    def _volume(self, alpha):
        """0 at a person's outline and outside, 1 in their middle (H x W float32)."""
        m = (cv2.resize(alpha, (self.w, self.h), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        core = np.sqrt(np.clip(dist / max(1.0, 0.09 * self.w), 0.0, 1.0))
        core = cv2.GaussianBlur(core, (0, 0), max(1.0, 0.012 * self.w))
        return cv2.resize(core, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

    def _stereo_depth(self, alpha, w, bgd):
        """The scene's depth for the two views: background 0 (far) upwards, people 1.0 plus their own volume."""
        if bgd is None:
            d = self.floor.copy()
        else:
            d = np.asarray(bgd, np.float32) * (float(P["stereo_ai_bg"]) / max(1e-6, float(P["ai_bg_max"])))
        if w > 0.0:
            d = np.maximum(d, self._person_depth(alpha * w)) + self.volume_amt * w * self._volume(alpha)
        else:
            d = cv2.GaussianBlur(d, (0, 0), max(1.5, float(P["depth_blur"]) * self.W / 2.0))
        return d.astype(np.float32)

    def _views(self, frame, d):
        """(left eye, right eye). A thing nearer than the screen sits farther right for the left eye than for the right one."""
        sep, conv = self.sep, self.conv * float(P["depth_person"])
        if self.mode == "anaglyph" and float(P["ana_edge"]) > 0:      # v11.2.257
            if self._edge is None:
                e = np.minimum(np.minimum(self.xx, self.W - 1 - self.xx), np.minimum(self.yy, self.H - 1 - self.yy))
                self._edge = np.clip(e / max(1.0, float(P["ana_edge"]) * self.W), 0.0, 1.0)
            d = np.minimum(d, conv) + np.maximum(d - conv, 0.0) * self._edge
        half = 0.5 * sep * self.W * (d - conv)
        z = 1.0 + min(sep, 0.045)                                           # (a little closer, so the shift never shows the frame's border)
        cx, cy = (self.W - 1) / 2.0, (self.H - 1) / 2.0
        mx = (cx + (self.xx - cx) / z).astype(np.float32)
        my = (cy + (self.yy - cy) / z).astype(np.float32)
        l = cv2.remap(frame, (mx - half).astype(np.float32), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        r = cv2.remap(frame, (mx + half).astype(np.float32), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return l, r

    def _pack(self, left, right):
        """The two views in one frame of the same size."""
        if self.mode == "sbs":
            lw = self.W // 2
            return np.hstack([cv2.resize(left, (lw, self.H), interpolation=cv2.INTER_AREA),
                              cv2.resize(right, (self.W - lw, self.H), interpolation=cv2.INTER_AREA)])
        if self.mode == "tb":
            lh = self.H // 2
            return np.vstack([cv2.resize(left, (self.W, lh), interpolation=cv2.INTER_AREA),
                              cv2.resize(right, (self.W, self.H - lh), interpolation=cv2.INTER_AREA)])
        return self._anaglyph(left, right)

    def _anaglyph(self, left, right):
        """Red (left eye) and cyan (right eye) in one picture. v11.2.257: the views' own colours (the red channel from the left, green and blue
        from the right), so skin, clothes and background look as filmed through the glasses; very strong reds are toned down a little."""
        if not int(P["ana_dubois"]):
            l, r = left.astype(np.float32), right.astype(np.float32)
            yl = l[:, :, 0] * 0.114 + l[:, :, 1] * 0.587 + l[:, :, 2] * 0.299
            out = []
            for v in (l, r):
                y = v[:, :, 0] * 0.114 + v[:, :, 1] * 0.587 + v[:, :, 2] * 0.299
                red = np.clip((v[:, :, 2] - np.maximum(v[:, :, 0], v[:, :, 1]) - 50.0) / 120.0, 0.0, 1.0) * float(P["ana_red_tame"])
                out.append(v + (y[:, :, None] - v) * red[:, :, None])
            l, r = out
            m = float(P["ana_luma"])
            o = np.dstack([r[:, :, 0], r[:, :, 1], l[:, :, 2] * (1.0 - m) + yl * m])
            top = np.maximum(o.max(axis=2), 1.0) / 255.0                       # (by the brightest of the three: nothing clips, the colour stays)
            o = np.clip(o * (np.clip(top, 0.0, 1.0) ** (float(P["ana_gamma"]) - 1.0))[:, :, None], 0.0, 255.0)
            b_, g_, rg = _ANA_WARM[max(0, min(3, self.warm))]
            o[:, :, 0] *= b_
            o[:, :, 1] *= g_
            o[:, :, 2] = (o[:, :, 2] / 255.0) ** rg * 255.0
            return np.clip(o + 0.5, 0, 255).astype(np.uint8)
        ml, mr = _DUBOIS_L[::-1, ::-1].copy(), _DUBOIS_R[::-1, ::-1].copy()            # (RGB matrices, BGR frames)
        out = cv2.transform(left.astype(np.float32), ml) + cv2.transform(right.astype(np.float32), mr)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    # --- v11.2.224: the AI scene depth, the background behind the people, the two layers -----------------------------------
    def _ai_bg_depth(self, frame, alpha, jump):
        """The background's depth (H x W float32, 0 far .. ai_bg_max near) from Depth Anything V2 Small, smoothed over frames;
        the people's area filled from the background around them (they are drawn as their own layer). None on failure."""
        t0 = time.time()
        try:
            sh = int(P["ai_short"])
            if self.H <= self.W:
                h, w = sh, max(14, int(round(sh * self.W / float(self.H) / 14.0)) * 14)
            else:
                w, h = sh, max(14, int(round(sh * self.H / float(self.W) / 14.0)) * 14)
            x = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
            x = ((x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])).transpose(2, 0, 1)[None]
            d = self.ai.run(None, {_DN["input"]: np.ascontiguousarray(x, np.float32)})[0]
            d = np.asarray(d, np.float32).reshape(d.shape[-2], d.shape[-1])
            if d.shape != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            a = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
            bgm = a < 0.3
            vals = d[bgm] if int(bgm.sum()) > 0.05 * bgm.size else d.ravel()
            lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
            if self.ai_lo is None or jump:
                self.ai_lo, self.ai_hi = lo, hi
            else:
                f = float(P["ai_range_follow"])
                self.ai_lo, self.ai_hi = self.ai_lo + f * (lo - self.ai_lo), self.ai_hi + f * (hi - self.ai_hi)
            dn = np.clip((d - self.ai_lo) / max(1e-6, self.ai_hi - self.ai_lo), 0.0, 1.0)
            wg = 1.0 - np.clip(a * 2.0, 0.0, 1.0)                 # the people's area: from the background around them
            sg = max(1.0, 0.06 * w)
            num, den = cv2.GaussianBlur(dn * wg, (0, 0), sg), cv2.GaussianBlur(wg, (0, 0), sg)
            fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), float(np.median(dn)))
            dn = dn * wg + fill * (1.0 - wg)
            if self.ai_d is None or jump or self.ai_d.shape != dn.shape:
                self.ai_d = dn
            else:
                f = float(P["ai_follow"])
                self.ai_d = f * dn + (1.0 - f) * self.ai_d
            out = cv2.GaussianBlur(self.ai_d, (0, 0), max(0.8, float(P["ai_soft"]) * w)) * float(P["ai_bg_max"])
            self.stats["ai_frames"] += 1
            return cv2.resize(out, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        except Exception as e:
            logging.warning("3D: AI depth failed on a frame (%s) - the flat background depth used", e)
            return None
        finally:
            self.stats["ai_ms"] += (time.time() - t0) * 1000.0

    def _grown_small(self, alpha):
        """The people grown by fill_grow, at the working size (uint8 0/1)."""
        small = cv2.resize(alpha, (self.w, self.h), interpolation=cv2.INTER_AREA)
        r = max(2, int(round(float(P["fill_grow"]) * self.w)))
        return cv2.dilate((small > 0.2).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))

    def _plate_update(self, frame, grown, jump):
        """What is behind the people: the background as last seen (plate, BGR uint8) and where it is known (known, uint8 0/1),
        both carried along with the camera's own motion (background points followed from frame to frame)."""
        sg = cv2.cvtColor(cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.plate is None or jump or self.prev_sg is None:
            self.plate = frame.copy()
            self.known = np.zeros((self.H, self.W), np.uint8)
            self.seen = np.full((self.H, self.W), -1e9, np.float32)
        else:
            M = None
            try:
                pts = cv2.goodFeaturesToTrack(self.prev_sg, int(P["fill_track"]), 0.01, 7, mask=(1 - self.prev_grown).astype(np.uint8))
                if pts is not None and len(pts) >= 12:
                    nxt, st, _e = cv2.calcOpticalFlowPyrLK(self.prev_sg, sg, pts, None, winSize=(21, 21), maxLevel=3)
                    good = st.ravel() == 1
                    if int(good.sum()) >= 12:
                        M, inl = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                        if M is not None and (inl is None or int(inl.sum()) < 10):
                            M = None
            except Exception:
                M = None
            if M is None:
                self.stats["track_fail"] += 1
                self.known[:] = 0                                  # (not followed: start again)
            else:
                sx = self.W / float(self.w)
                Mf = M.copy()
                Mf[:, 2] *= sx
                self.plate = cv2.warpAffine(self.plate, Mf, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                self.known = cv2.warpAffine(self.known, Mf, (self.W, self.H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                                            borderValue=0)
                self.seen = cv2.warpAffine(self.seen, Mf, (self.W, self.H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                                           borderValue=-1e9)
        bg = cv2.resize(grown, (self.W, self.H), interpolation=cv2.INTER_NEAREST) == 0
        self.plate[bg] = frame[bg]
        self.known[bg] = 1
        self.seen[bg] = float(self._index)
        self.known[(float(self._index) - self.seen) > float(P["fill_age"]) * self.fps] = 0      # (too old: drifted)
        self.prev_sg, self.prev_grown = sg, grown

    def _bg_layer(self, frame, grown):
        """v11.2.225: the frame with the people (grown) taken out and the background diffused in from around them (an inpaint at
        1/4 of the frame's size: the background's own colours and edges run on into the hole - no washed-out blur patch). Only
        the strip along the people's outline is ever seen (the people move less than their own width against the background);
        the rest of the hole stays behind them. With fill_plate = 1 what was seen behind them in earlier frames is used where known."""
        q = max(1, int(P["fill_q"]))
        qs = (max(16, self.W // q), max(16, self.H // q))
        hole = cv2.resize(grown, qs, interpolation=cv2.INTER_NEAREST)
        hole = cv2.dilate(hole, np.ones((3, 3), np.uint8))
        if not hole.any():
            return frame
        small = cv2.resize(frame, qs, interpolation=cv2.INTER_AREA)
        ip = cv2.inpaint(small, hole, 3, cv2.INPAINT_TELEA)
        ip = cv2.resize(ip, (self.W, self.H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        m = cv2.resize(hole, (self.W, self.H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        m = np.clip(cv2.GaussianBlur(m, (0, 0), max(1.0, 0.004 * self.W)) * 1.4, 0.0, 1.0)
        behind = ip
        if int(P["fill_plate"]) and self.known is not None:
            kn = self.known.astype(bool)[:, :, None]
            behind = np.where(kn, self.plate.astype(np.float32), ip)
        h3 = m[:, :, None]
        self.stats["hole_px"] += int((m > 0.5).sum())
        return np.clip(frame.astype(np.float32) * (1.0 - h3) + behind * h3 + 0.5, 0, 255).astype(np.uint8)

    def _fg_estimate(self, frame, alpha):
        """v11.2.225: the people's colours with the old background taken out of their soft outline. The outline's pixels
        (alpha between 0 and fg_core) hold a mix of the person and the background they were in front of; drawn over a
        background that moves differently, that old background travels with the person as a pale or dark ghost outline.
        Here the outline takes the colours of the person's solid part, spread outwards. float32 BGR."""
        qs = (max(16, self.W // 2), max(16, self.H // 2))
        fs = cv2.resize(frame, qs, interpolation=cv2.INTER_AREA).astype(np.float32)
        a = cv2.resize(alpha, qs, interpolation=cv2.INTER_AREA)
        c = float(P["fg_core"])
        core = (a > c).astype(np.float32)
        f32 = frame.astype(np.float32)
        if float(core.sum()) < 30.0:
            return f32
        sg = max(1.0, float(P["fg_reach"]) * qs[0])
        num = cv2.GaussianBlur(fs * core[:, :, None], (0, 0), sg)
        den = cv2.GaussianBlur(core, (0, 0), sg)[:, :, None]
        est = np.where(den > 0.02, num / np.maximum(den, 1e-3), fs)
        est = cv2.resize(est, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        t = np.clip((alpha - 0.5) / max(1e-3, c - 0.5), 0.0, 1.0)[:, :, None]
        return est * (1.0 - t) + f32 * t

    def _maps_d(self, d, index):
        """v11.2.224: the sway / push maps for a depth d (an H x W field or one number), as _maps, plus (Extra) the slow
        vertigo: the far background grows and shrinks, the people (depth 1) keep their size."""
        ph = 2.0 * math.pi * (index / max(1.0, self.fps)) / float(P["sway_period"])
        A = float(P["sway_amp"]) * self.W * self.k
        rel = d - self.focus
        dx = A * math.sin(ph) * rel
        dy = A * self.sway_vert * math.sin(ph + math.pi / 2.0) * rel
        sc = 1.0 + self.push_amt * self.k * math.sin(ph / 2.0) * rel
        if self.extra:
            vt = 0.5 - 0.5 * math.cos(2.0 * math.pi * (index / max(1.0, self.fps)) / float(P["vertigo_period"]))
            sc = sc * (1.0 + self.vertigo_amt * vt * np.clip(1.0 - np.asarray(d, np.float32) / float(P["depth_person"]), 0.0, 1.0))
        z = 1.0 + (float(P["zoom"]) - 1.0) * self.k
        cx, cy = (self.W - 1) / 2.0, (self.H - 1) / 2.0
        mx = (cx + (self.xx - cx) / (z * sc) - dx).astype(np.float32)
        my = (cy + (self.yy - cy) / (z * sc) - dy).astype(np.float32)
        return mx, my

    def _layered(self, frame, alpha, w, index, jump):
        """v11.2.224: the background layer (people out, what is behind them back in) moved by its depth, and the people over it,
        moved as one piece by theirs. Returns (frame, the people's moved alpha)."""
        self._index = index
        grown = self._grown_small(alpha)
        if int(P["fill_plate"]):
            self._plate_update(frame, grown, jump)
        bgl = self._bg_layer(frame, grown)
        bgd = self._ai_bg_depth(frame, alpha, jump) if self.ai is not None else None
        if bgd is None:
            bgd = self.floor
        mxb, myb = self._maps_d(bgd, index)
        dp = float(P["depth_person"]) * w + self.focus * (1.0 - w)    # (fading: the people come to the screen's plane)
        mxp, myp = self._maps_d(dp, index)
        fg = self._fg_estimate(frame, alpha)
        if self.extra and self.mode == "look_depth":
            # the people a little clearer and more colourful (on their own colours: no halo into the background)
            det = fg - cv2.GaussianBlur(fg, (0, 0), max(1.0, 0.006 * self.W))
            fg = fg + float(P["clarity"]) * det
            m = fg.mean(axis=2, keepdims=True)
            fg = np.clip(m + (fg - m) * float(P["pop_sat"]), 0.0, 255.0)
        bw = cv2.remap(bgl, mxb, myb, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        pw = cv2.remap(fg.astype(np.float32), mxp, myp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        aw = cv2.remap(alpha, mxp, myp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.bgd_w = cv2.remap(bgd, mxb, myb, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        a3 = aw[:, :, None]
        out = np.clip(pw.astype(np.float32) * a3 + bw.astype(np.float32) * (1.0 - a3) + 0.5, 0, 255).astype(np.uint8)
        return out, aw

    def _look(self, frame, alpha):
        """v11.2.218: the people as filmed; behind them the background a little softer and darker, with a faint shadow of the
        people on it. The background is blurred WITHOUT the people in it (a normalised blur), so no halo of their colours
        spreads around them."""
        W = self.W
        f = frame.astype(np.float32)
        a = np.clip(alpha, 0.0, 1.0)
        bgw = (1.0 - a)[:, :, None]
        kk = self.k
        if self.blur <= 0.0:
            bg = f                                           # v11.2.221: "None" - the background as sharp as filmed
        else:
            sg = max(0.6, float(P["look_blur"]) * W * math.sqrt(kk) * self.blur)
            num = cv2.GaussianBlur(f * bgw, (0, 0), sg)
            den = cv2.GaussianBlur(bgw, (0, 0), sg)
            den = den[:, :, None] if den.ndim == 2 else den
            bg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), f)
        ox, oy = (int(round(v * W)) for v in P["look_shadow_off"])
        M = np.float32([[1, 0, ox], [0, 1, oy]])
        sh = cv2.warpAffine(a, M, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, float(P["look_shadow_soft"]) * W))
        dim = 1.0 - (1.0 - float(P["look_dim"])) * kk
        shade = dim * (1.0 - min(0.45, float(P["look_shadow"]) * kk) * sh)
        bg = bg * shade[:, :, None]
        if self.extra and float(P["haze"]) > 0.0:
            # v11.2.224: distance haze - the farther the background, the more it goes towards a light, slightly cool tone
            dmax = float(P["ai_bg_max"]) if self.ai is not None else float(P["depth_floor"])
            d = self.bgd_w if self.bgd_w is not None and self.bgd_w.shape == a.shape else self.floor
            far = 1.0 - np.clip(d / max(1e-6, dmax), 0.0, 1.0)
            wbg = (1.0 - a).ravel() > 0.5
            mean = f.reshape(-1, 3)[wbg].mean(axis=0) if wbg.any() else f.reshape(-1, 3).mean(axis=0)
            tone = np.clip(0.6 * mean + 0.4 * 200.0 + np.float32(P["haze_tone"]), 0, 255).astype(np.float32)
            t = (float(P["haze"]) * far)[:, :, None]
            if float(P["haze"]) > 0.0:
                bg = bg * (1.0 - t) + tone * t
        out = f * a[:, :, None] + bg * (1.0 - a[:, :, None])
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def apply(self, frame, index):
        t0 = time.time()
        self.stats["frames"] += 1
        if self.mode == "none":
            return frame
        alpha = self.person_alpha(frame)
        if alpha is None:
            return self._pack(frame, frame) if self.stereo else frame      # (v11.2.256: the packing never changes mid-video)
        jump = bool(self._jump)                              # (v11.2.224: a new shot - the layers start again)
        present = float((alpha > 0.5).mean()) >= float(P["person_min"])
        self.stats["person_frames"] += int(present)
        # the strength follows the people's presence: a fade, not a switch (at once on a new shot)
        target = 1.0 if present else 0.0
        if self._jump:
            self.fx_w = target
        else:
            step = 1.0 / max(1.0, float(P["fade_sec"]) * self.fps)
            self.fx_w = min(target, self.fx_w + step) if target > self.fx_w else max(target, self.fx_w - step)
        self._jump = False
        w = float(self.fx_w)
        out = frame
        if self.stereo:                                                   # v11.2.256
            bgd = self._ai_bg_depth(frame, alpha, jump) if self.ai is not None else None
            out = self._pack(*self._views(frame, self._stereo_depth(alpha, w, bgd)))
            self.stats["ms"] += (time.time() - t0) * 1000.0
            return out
        if self.layered:
            out, alpha = self._layered(frame, alpha, w, index, jump)          # v11.2.224: Extra strong / AI scene depth
        elif self.mode in ("depth", "popout_depth", "look_depth"):
            bgd = self._ai_bg_depth(frame, alpha, jump) if self.ai is not None else None       # v11.2.225: the AI scene depth in the single warp
            mx, my = self._maps(alpha * w if w > 0.0 else None, index, bgd)
            out = cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            alpha = cv2.remap(alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if self.mode in ("look", "look_depth") and w > 0.0:
            lk = self._look(out, alpha)
            out = lk if w >= 1.0 else np.clip(out.astype(np.float32) * (1.0 - w) + lk.astype(np.float32) * w + 0.5, 0, 255).astype(np.uint8)
        if self.mode in ("popout", "popout_depth"):
            cover = self.bars * (1.0 - alpha * w)                             # the bars, except where a person stands
            c = cover[:, :, None]
            out = (out.astype(np.float32) * (1.0 - c) + float(P["bar_level"]) * c).astype(np.uint8)
        self.stats["ms"] += (time.time() - t0) * 1000.0
        return out

    def summary(self):
        s = self.stats
        extra = ""
        if self.layered:
            extra = ("; two layers (what is behind the people diffused in from around them%s)" % (
                ", and seen in other frames for %.0f %% of it; camera not followed on %d frames" % (
                    100.0 * s["hole_seen_px"] / max(1, s["hole_px"]), s["track_fail"]) if int(P["fill_plate"]) else ""))
        if self.stereo:
            extra += "; TWO VIEWS for 3D glasses, up to %.1f %% of the width apart" % (100.0 * self.sep)
            if self.mode == "anaglyph":
                extra += (" · %s colours" % ("muted (Dubois)" if int(P["ana_dubois"]) else "natural (green balance %d of 3)" % self.warm)) + (" · strongest, out of the screen" if self.extra else "")
        elif self.extra:
            extra += "; EXTRA strong (%s%s)" % ("no vertigo in the orbit" if self.orbit else "vertigo", ", haze" if float(P["haze"]) > 0.0 else "")
        if self.orbit:
            extra += "; CAMERA ORBIT (the people stay put, the background slides)"
        if self.layered:
            pass
        if self.ai_asked:
            extra += ("; AI scene depth on %d frames, %.0f ms per frame" % (s["ai_frames"], s["ai_ms"] / max(1, s["ai_frames"]))
                      if self.ai is not None else "; AI scene depth UNAVAILABLE (%s)" % (_DN["error"] or "?"))
        return ("3D (%s, strength x%.2f, background blur x%.2f): %d frames, people found on %d; %d large mask changes followed at once; %.0f ms per frame%s"
                % (self.mode, self.k, self.blur, s["frames"], s["person_frames"], s["jumps"], s["ms"] / max(1, s["frames"]),
                   "; SEGMENTER UNAVAILABLE on %d frames - those frames are unchanged" % s["no_model"] if s["no_model"] else "") + extra)


def _probe(path):
    cap = cv2.VideoCapture(path)
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return w, h, fps, n


def apply_file(src, dst, mode, cancel=None, progress=None, ffmpeg="ffmpeg", strength="normal", blur="light", ai=False, motion="sway"):
    """The finished video src -> dst with the 3D effect (audio copied). Returns a summary dict. Raises on failure (the
    caller keeps src). cancel(): True stops it (RuntimeError); progress(done, total)."""
    mode = parse_mode(mode)
    w, h, fps, n = _probe(src)
    if w <= 0 or h <= 0:
        raise RuntimeError("3D: could not read %s" % src)
    eff = Effect3D(mode, w, h, fps, strength, blur, ai=parse_ai(ai) if not isinstance(ai, bool) else ai, motion=motion)
    dec = subprocess.Popen([ffmpeg, "-v", "error", "-i", src, "-map", "0:v:0",
                            "-vf", "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int,format=bgr24",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc = subprocess.Popen([ffmpeg, "-y", "-v", "error",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (w, h), "-r", "%.6f" % fps, "-i", "pipe:0",
                            "-i", src, "-map", "0:v:0", "-map", "1:a:0?",
                            "-c:v", "libx264", "-crf", P["crf"], "-preset", P["preset"], "-threads", "2"] +
                           # v11.2.256: the stream says how the two views are packed (3D TVs and VR players read it)
                           ({"sbs": ["-x264-params", "frame-packing=3"], "tb": ["-x264-params", "frame-packing=4"]}.get(mode, [])) + [
                            "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                            "-pix_fmt", "yuv420p", "-c:a", "copy", dst],      # (v11.2.256: no -shortest: it cut the last frames off every 3D job)
                           stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    size = w * h * 3
    i = 0
    t0 = time.time()
    try:
        while True:
            buf = dec.stdout.read(size)
            if not buf or len(buf) < size:
                break
            if cancel is not None and cancel():
                raise RuntimeError("3D: cancelled")
            fr = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            enc.stdin.write(np.ascontiguousarray(eff.apply(fr, i)).tobytes())
            i += 1
            if progress is not None and (i % 15 == 0):
                try:
                    progress(i, n)
                except Exception:
                    pass
        enc.stdin.close()
        err = enc.stderr.read().decode("utf-8", "replace")
        if enc.wait() != 0 or not os.path.isfile(dst) or os.path.getsize(dst) == 0:
            raise RuntimeError("3D: the encoder failed: %s" % err.strip()[-300:])
    except Exception:
        for p in (dec, enc):
            try:
                p.kill()
            except Exception:
                pass
        try:
            if os.path.isfile(dst):
                os.remove(dst)
        except Exception:
            pass
        raise
    finally:
        try:
            dec.stdout.close()
        except Exception:
            pass
        try:
            dec.wait(timeout=10)
        except Exception:
            pass
    if i == 0:
        raise RuntimeError("3D: no frames read from %s" % src)
    if eff.stats["frames"] and eff.stats["no_model"] == eff.stats["frames"]:
        raise RuntimeError("3D: the person segmenter is unavailable (%s)" % _seg_state())
    return {"mode": mode, "frames": i, "seconds": round(time.time() - t0, 1), "summary": eff.summary(),
            "extra": bool(eff.extra), "ai": eff.ai is not None, "ai_asked": bool(eff.ai_asked), "orbit": bool(eff.orbit),
            "ai_error": (_DN["error"] if eff.ai_asked and eff.ai is None else None)}


def _seg_state():
    try:
        import skin_tone as _ST
        return _ST._STATE.get("skin") or "not loaded"
    except Exception as e:
        return str(e)


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(apply_file(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "popout")))
