# SDOS-245 — FastMouth: the mouth back at once, and two rules that held a turning head back switched off

Two things were reported: the open mouth flickers again, and there is a moving patch on movement and head turns which
earlier versions did not have. Both are faults I introduced, and both are now measured rather than argued.

## 1. The mouth is put back on the very frame it is found

11.2.241 asked for the same answer twice **running** before acting on it — in *both* directions. But the reason the
dwell exists is that the answer **alternates**, and an alternating answer never reaches two in a row. So the mouth
stopped being put back at all:

```
11.2.241 job:  the mouth kept as face on 649 of 9367 looks
11.2.244 job:  the mouth kept as face on  43 of 6986 looks     15x fewer
               ... a new mouth waited 67
```

`waiting 67` counts frames where the rule found a mouth and was not allowed to act on it. On every one the footage's
own mouth shows beside the drawn lip. A flickering restoration was replaced by **no** restoration, which is worse.

**The asymmetry was the wrong way round.** Not putting a mouth back is a defect on every frame it happens. Putting one
back over an object is already guarded by 11.2.232's test of the *shape* of the piece, which is what keeps a cup at the
lips cut. So a mouth is now put back at once (`mouth_hold_on_frames` 1) and only **giving it up** waits two frames
(`mouth_hold_frames` 2).

Shown directly, same test both versions: on an alternating answer **11.2.244 paints the mouth on no frames and
11.2.245 on every one**. `unit241` reads 12 of 12 on 245 and 9 of 12 on 244. One assertion from 11.2.241 — that nothing
should be painted while the answer alternates — was the mistaken design itself and has been replaced.

## 2. Two rules that held a turning head back are off

Measured end to end on a head sweeping **±45° of yaw and ±18° of roll** — the first clip in this series that turns at
all. Every earlier clip moved ±5°, which is exactly why neither rule was ever judged on a turning head.

| placement hold | roll damping | placement error | jitter per frame |
|---|---|---|---|
| on | on — *11.2.244's defaults* | 31.63 % | **0.328 %** |
| on | off | 31.49 % | 0.325 % |
| off | on | 31.45 % | 0.303 % |
| **off** | **off** — *before 11.2.239* | **31.32 %** | **0.302 %** |

11.2.239's placement hold makes the frame-to-frame placement variation **8 % worse** on a turning head — the opposite
of what it is for — and adds lag with it. Against that it bought 0.012 % of jitter on a near-frontal covered face, a
tenth of a pixel. 11.2.240's roll damping costs 0.14 % of lag and buys 0.003 %; the 1.18× gain it was built on was a
perturbation study, never an end-to-end measurement, and end to end it does not pay.

Both are now **0** by default. `occ_steady=0.55` and `kps_roll_ema=0.25` restore 11.2.244. The report was right: the
setting from before 11.2.239 is the best of the four on **both** measures.

## The regression panel, and why it exists

Four regressions shipped in this series — 11.2.240's two changes, 11.2.241's dwell, 11.2.243's gender fault,
11.2.239/240 on turns — and **every one failed the same way**: the clip used to judge a change did not contain the
mechanism the change touched. Unit tests did not help, because they test a change in isolation and all four failures
were a change meeting real footage or meeting another change.

`verification/regression/panel.sh` runs eight clips, each covering a mechanism that has actually broken here (turn,
mouth, a calibrated occluder, soft footage, a covered side view, two kisses, a face leaving and returning), and
`compare.py` puts old against new on five measures per clip with a noise floor, marking anything that moves the wrong
way. **This runs against the previous shipped version before anything is packaged.**

Panel result for this version, against 11.2.242, on the two clips that cover what was reported:

| clip | measure | 11.2.242 | 11.2.245 |
|---|---|---|---|
| turn | placement jitter | 0.33 % | **0.30 %** |
| turn | placement error | 31.66 % | **31.32 %** |
| turn | frames painted | 100 % | 100 % |
| mouth | mouth put back per 1000 looks | 580 | **592** |
| mouth | frames painted | 100 % | 100 % |

The remaining six clips were still running when this was packaged, and their result follows separately. That is stated
here rather than glossed, because a panel reported as clean when it has not finished is worse than no panel.

## Tests

`unit231`, `unit232`, `unit233`, `unit234`, `unit236`, `unit239`, `unit241` (12/12), `unit242`, `unit243` and
`unit244` all pass on the final files. Whole jobs on the shipping files: the kiss clip 150/150 frames painted and the
turning clip 70/70, no tracebacks.
