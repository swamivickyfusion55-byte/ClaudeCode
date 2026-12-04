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

The people are found by MediaPipe's multiclass selfie segmenter (the same model the Skin tone step uses, skin_tone.py): every
class but background is a person. Its mask is refined along the picture's own edges (guided filter) and steadied over time
(a mask follows at 55 % per frame; on a new shot - the mask AND the picture both change a lot - it is taken at once). Without the
model nothing is changed (the job is delivered as it is, and the log says why).

Colour: frames are read and written by ffmpeg with the BT.709 matrix both ways (as the job's own encoder writes them), so
the pass adds only the codec's own noise (swscale's accurate rounding: without it the round trip came out 2 levels darker). The audio is copied as it is.
"""
import json
import logging
import math
import os
import subprocess
import time

import cv2
import numpy as np

MODES = ("none", "popout", "depth", "popout_depth", "look", "look_depth")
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
    "push": 0.012,           # a slow push in and out: near things grow and shrink this much more than far ones (looming), once
                             # every two sways
}
STRENGTH = {"subtle": 0.65, "normal": 1.0, "strong": 1.5}     # v11.2.220: the app's "3D strength"
BLUR = {"none": 0.0, "light": 0.5, "normal": 1.0}                # v11.2.221: the app's "Background blur" (depth look only)


def parse_blur(v):
    """The app's background blur -> its factor (Light for anything unknown or missing)."""
    return float(BLUR.get(str(v or "light").strip().lower(), 0.5))


def parse_strength(v):
    """The app's 3D strength -> its factor (Normal for anything unknown)."""
    s = str(v or "normal").strip().lower()
    return float(STRENGTH.get(s, 1.0))


def parse_mode(v):
    """The app's setting -> one of MODES ("none" for anything unknown)."""
    if v is None:
        return "none"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        i = int(v)
        return MODES[i] if 0 <= i < len(MODES) else "none"
    s = str(v).strip().lower().replace("-", "").replace(" ", "").replace("_", "")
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


class Effect3D:
    """Frame by frame: apply(frame_bgr, index) -> frame_bgr. fps sets the sway's speed."""

    def __init__(self, mode, width, height, fps, strength="normal", blur="light"):
        self.mode = parse_mode(mode)
        self.k = parse_strength(strength)                    # v11.2.220
        self.blur = parse_blur(blur)                         # v11.2.221
        self.W, self.H, self.fps = int(width), int(height), float(fps or 30.0)
        s = P["work_long"] / float(max(self.W, self.H))
        self.w, self.h = max(16, int(round(self.W * min(1.0, s)))), max(16, int(round(self.H * min(1.0, s))))
        self.prev = None
        self.prev_g = None
        self.fx_w = 0.0           # v11.2.219: the effect's strength (0-1), following whether people are there
        self._jump = True         # (the first frame is taken as it is: no fade-in at the start of the video)
        self.stats = {"frames": 0, "person_frames": 0, "no_model": 0, "jumps": 0, "ms": 0.0}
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
        band = max(4, int(round(float(P["rigid_band"]) * self.w)))
        small = cv2.resize(alpha, (self.w, self.h), interpolation=cv2.INTER_AREA)
        m = (small > 0.25).astype(np.uint8)
        grown = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1)))
        soft = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), band / 2.5)
        soft = np.maximum(soft, cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band + 1, band + 1))).astype(np.float32))
        soft = cv2.resize(soft, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return np.maximum(soft, np.clip(alpha * 4.0, 0.0, 1.0)) * float(P["depth_person"])

    def _maps(self, alpha, index):
        d = self.floor.copy()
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
        A = float(P["sway_amp"]) * self.W * self.k
        rel = d - float(P["depth_focus"])
        dx = A * math.sin(ph) * rel
        dy = A * float(P["sway_vert"]) * math.sin(ph + math.pi / 2.0) * rel
        # v11.2.220: the slow push in and out - near things grow more than far ones
        sc = 1.0 + float(P["push"]) * self.k * math.sin(ph / 2.0) * rel
        z = 1.0 + (float(P["zoom"]) - 1.0) * self.k
        cx, cy = (self.W - 1) / 2.0, (self.H - 1) / 2.0
        mx = (cx + (self.xx - cx) / (z * sc) - dx).astype(np.float32)
        my = (cy + (self.yy - cy) / (z * sc) - dy).astype(np.float32)
        return mx, my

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
        out = f * a[:, :, None] + bg * (1.0 - a[:, :, None])
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def apply(self, frame, index):
        t0 = time.time()
        self.stats["frames"] += 1
        if self.mode == "none":
            return frame
        alpha = self.person_alpha(frame)
        if alpha is None:
            return frame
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
        if self.mode in ("depth", "popout_depth", "look_depth"):
            mx, my = self._maps(alpha * w if w > 0.0 else None, index)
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
        return ("3D (%s, strength x%.2f, background blur x%.2f): %d frames, people found on %d; %d large mask changes followed at once; %.0f ms per frame%s"
                % (self.mode, self.k, self.blur, s["frames"], s["person_frames"], s["jumps"], s["ms"] / max(1, s["frames"]),
                   "; SEGMENTER UNAVAILABLE on %d frames - those frames are unchanged" % s["no_model"] if s["no_model"] else ""))


def _probe(path):
    cap = cv2.VideoCapture(path)
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return w, h, fps, n


def apply_file(src, dst, mode, cancel=None, progress=None, ffmpeg="ffmpeg", strength="normal", blur="light"):
    """The finished video src -> dst with the 3D effect (audio copied). Returns a summary dict. Raises on failure (the
    caller keeps src). cancel(): True stops it (RuntimeError); progress(done, total)."""
    mode = parse_mode(mode)
    w, h, fps, n = _probe(src)
    if w <= 0 or h <= 0:
        raise RuntimeError("3D: could not read %s" % src)
    eff = Effect3D(mode, w, h, fps, strength, blur)
    dec = subprocess.Popen([ffmpeg, "-v", "error", "-i", src, "-map", "0:v:0",
                            "-vf", "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int,format=bgr24",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc = subprocess.Popen([ffmpeg, "-y", "-v", "error",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (w, h), "-r", "%.6f" % fps, "-i", "pipe:0",
                            "-i", src, "-map", "0:v:0", "-map", "1:a:0?",
                            "-c:v", "libx264", "-crf", P["crf"], "-preset", P["preset"], "-threads", "2",
                            "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                            "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", dst],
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
    return {"mode": mode, "frames": i, "seconds": round(time.time() - t0, 1), "summary": eff.summary()}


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
