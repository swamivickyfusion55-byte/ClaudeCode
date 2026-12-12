# 11.2.229 TurnWarp - the first approach (at the swap step) was NOT shipped; a guarded version at the paste step was (see SDOS-229)

Goal: the replacement face is drawn at the wrong angle on a side profile (60-78 deg): the swap network draws the lips frontal (on a rendered head turned 60-76 deg:
lips 1.3-2.8x too wide, 6-12 px too far toward the middle than the head's own; the eyes are placed right).

Tried: re-project the swapped face (cylinder model) by the extra turn, rows weighted so the eyes are left alone (`turn_warp*` keys in swap_engine.py), per-track smoothing.

Measured on two rendered-head clips (turn110deg, turnLdeg; phone-quality copies), gain 0.35 / 0.5 / 0.75 / 1.0:
- lip centroid and width came closer to the head's own (the red-blob probe, pixel_probe.py) - this was misleading;
- the lips' red AREA in the pasted face (lips_area.py) fell to 2-62 % of 11.2.228's at 65-78 deg (gain 0.75), and to 9-34 % at 65-78 deg even at gain 0.35 on turn110deg;
- by eye (frames in $S/side/jump*.jpg during the session) the lips are pushed onto the edge of the pasted area and cut off, leaving a flat jaw with a notch.
Cause (not confirmed): the lips of a head in profile sit at the silhouette; moving them toward it puts them outside the paste mask.

So `turn_warp` defaults to 0 here (= 11.2.228 output). A mask-aware version (widening the side-view mask where the lips are moved) would be the next step; not built.

Also checked: 11.2.229 with the warp off equals 11.2.228 on both clips (one clip differed in the last 46 frames in two runs; those differences were spread thinly over the whole frame - encoder variation - and later runs of the same pack matched 228 exactly).
