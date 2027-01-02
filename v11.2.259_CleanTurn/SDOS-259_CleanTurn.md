# SDOS-259 CleanTurn (11.2.259)

Built on 11.2.258. **Report:** on very extreme side views, when the eyes are almost out of sight, the face is pasted at the wrong angle with its eyes visible. Asked for: a clean fade.

**Reproduced** with a head turning 50-120 deg (real swap): from about 104 deg an eye sat on the temple, at full strength, upright, nodding and tilted.

**Causes**
1. "Turned past profile" was told from the face box's width and the nose's offset. On a tilted head neither says anything; upright it came at about 113 deg.
2. Beside another person the rule stood aside altogether (SDOS-215, to protect kisses). In such scenes nothing ever faded.

**Changes**
- `swap_engine.eye_gap`: on two crops turned upright, and mirrored, the detector's two eye points close up as the head turns and change places at about 95 deg, at any tilt.
- Past that (`turn_gap_away`) the swap fades out in 0.27 s; it comes back when the eyes are clearly apart again (`turn_gap_back`). Between the two nothing changes, so it does not flicker.
- The same reading counts beside another person (`turn_gap_contact`).
- A lone head lost by the detector while turning away is no longer followed for long with the old face.

**Switch:** `turn_gap` 0 gives 11.2.258 back. **Log line:** `EYE-GAP`.
**Tests:** `verification/cleanturn259` (unit259.py, gapprobe.py, turnscore.py). Rendered heads only, one head shape; not tested on real footage.

**Measured so far** (whole jobs without the swap network; the rest of the set is still running)
- Upright, one person or another beside them: full strength to about 98 deg, gone from about 113; 11.2.258 stayed at full strength to 120.
- Two kisses: both faces at full strength on all 150 frames.

**Limit:** a head past 115 deg that also looks far down reads as half in view, and the replacement comes back there too early (still fewer frames than 11.2.258).
