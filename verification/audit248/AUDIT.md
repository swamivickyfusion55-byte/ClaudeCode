# Audit of the shipped pack (11.2.247, cross-checked on 11.2.248) — 28 Dec 2026

Asked for: anything impacting quality or speed. Evidence is from the profiler, the engine's own
counters, and the job logs the user pasted (their Space), not from argument.

## Correction first: my own benchmarks were misconfigured

Every bench run this session set `PHOENIX_FAST_SWAP=0`. It defaults to **on**. So all my
timings described a configuration nobody runs. Re-measured, and confirmed against the user's
own logs, the fast path is on in production and working:

    FAST-SWAP: on - the same network in 846 ms instead of 1618 ms a face;
    largest difference 0.000019 of 1 (a grey step is 0.0039)

It is a Winograd rewrite that verifies itself against the original before use, so the output is
identical to within a fiftieth of a grey step. **1.6-1.9x on the dominant cost, already live.**

Its verification runs once per loaded network (`prepare()` returns early afterwards), not once
per job. In a Space that stays warm that is paid once per restart; in my bench, which starts a
fresh process per clip, it is paid every time - which is why a 70-frame run looked 37 % slower
with the fast path ON (94.7 s against 130.2 s) while the swap itself halved (807 -> 420 ms).

## Where the time goes

Profiled, 150 frames, two faces, fast path off so the shares are legible:

| stage | share |
|---|---|
| swap network + paste | **74 %** (2635 ms per face per frame) |
| ArcFace identity | 7 % |
| detector (SCRFD) | 4 % |
| 106-point landmarks, gender, occluder, colour, polish | under 1 % each |
| encode | 1.0 s of 1073 |

From the user's own jobs (1450-2013 frames): the restorer is 9-13 % of wall time
(225-273 ms a crop), skin tone 12 % when it is used (it was used in 1 of 10 jobs), 3D in none
of them. The rest is the swap.

**Consequence:** nothing outside the swap network can move the total much. Gemini's INT8
proposal targets the detector (4 %) and XSeg (under 1 %); its async-I/O proposal targets 1
second in eighteen minutes. The one lever that matters is already pulled.

## Quality

### Identity is unconfirmed for about half the frames of a kiss
On the kiss clip the absolute identity gate rejected 71 of 150 frames on one face and 84 on the
other, every one of them `rel_below_floor` - the rescue path declined too, similarity under
`trk_rel_floor` 0.25. Painting continued (150/150 on both) on the tracker's geometry alone.

That is the designed fallback, and it is not visible as a dropout. But with identity unconfirmed
half the time, which replacement goes on which person rests on tracking. Four of the user's
pasted jobs carry a LOPSIDED RESULT warning - #1 13 % / #2 84 %, 1 % / 78 %, 8 % / 96 %,
33 % / 100 % - which is the same family of fault. **This is the strongest quality lead in the
pack and it is not something any of the three outside documents raised.**

### Smaller
* 28 % of keypoint readings rejected on the kiss clip (85 of 300). They are re-admitted by the
  one-face branch, so this is not a dropout, but it is high.
* `unit229` fails 4 checks on every version since at least 11.2.245. They test `turn_warp`,
  which is off by design, so the suite is asserting a feature nobody runs.

### Checked and clean
* All ten switched-off settings (`turn_warp`, `mask_least`, `occ_steady`, `kps_decompose`,
  `kps_roll_ema`, `mouth_keep`, `occ_net_rim_alone`, `side_shape_fast_cut`, `eat_mouth`,
  `ab_beta`) are declared once and read once. No dead setting.
* No undeclared-attribute bug of the kind that made Grok's ShapeHold inert: the eight candidates
  my scanner flagged are all on detector objects, which accept free attributes.
* 932 assertions scanned; 8 weak, of which only `trueedge/unit87.py:131`
  (`len(rl_off) == 0 or True`) can never fail.

## The test suite itself is the weakest part

| | suites |
|---|---|
| pass | 17 |
| **never ran** - comparison suites needing the previous pack as a second argument | **24** |
| dead - test a feature that no longer exists | 12 |
| real failures | 2 (`unit229`, and `unit233` which also wants a work directory) |

Every "all suites pass" I have reported covered 17 of 55. `unit215` runs once given two packs,
and its single failure is a grep for a source line that 11.2.231 legitimately rewrote - not a
behaviour fault.

Three version checks compared text rather than numbers and were fixed today; one of them
(`unit241`) had been failing on every version from 250 on regardless of the code, which would
have masked a real open-mouth regression.

## Follow-up: the identity gate is NOT the problem, and the warning that pointed at it is wrong

I took the identity gate as the strongest quality lead. Digging in disproved it.

**The embeddings are fine.** The same face scores 0.92-0.99 against itself across frames, real
photographs and the rendered test head alike, with grain and compression (`idsim.py`). Every
face in the kiss job had an embedding - none missing (`idprobe.py`: 1104 calls, 0 without).

**Pose costs similarity, but not enough to breach the floor** (`simyaw.py`, true turn from the
truth file):

| true turn | similarity to the frontal frame |
|---|---|
| 0-20 deg | 0.90 |
| 40-55 deg | 0.59 |
| 70-85 deg | 0.42 |
| 85 deg and past | 0.32 - under the 0.38 wall, still over the 0.25 floor |

**And the rejections do not correlate with harm.** Pairing every job the user pasted:

| identity rejections #1 / #2 | outcome |
|---|---|
| 1142 / 1077 | balanced, no warning |
| 976 / 1115 | balanced, no warning |
| 922 / 1377 | balanced, no warning |
| **21 / 411** | **LOPSIDED 13 % / 84 %** |
| **18 / 114** | **LOPSIDED 1 % / 78 %** |

The lopsided jobs have the FEWEST rejections. The correlation runs opposite to my hypothesis.

**What the lopsided jobs really are: the person is not in the video.** From the same logs'
TIMELINE line:

| painted | person 1 on screen | painted of the frames they WERE recorded on |
|---|---|---|
| 13 % | 4 of 28 chunks | 213 of 213 = 100 % |
| 1 % | 1 of 27 | 21 of 21 = 100 % |
| 8 % | 3 of 27 | 127 of 127 = 100 % |
| 33 % | 9 of 25 | 485 of 490 = 99 % |

Whenever person 1 appeared, they were painted. The engine did its job perfectly in all four.

**The defect is the warning itself.** `core_pipeline.py` computes each person's share as
`painted / total output frames`, so anyone who appears briefly trips it:

    _pcs = {sl: 100.0 * _sp.get(sl, 0) / _outn for sl in _slots_all}

It should divide by the frames the tracker recorded that person on, and warn only when someone
who WAS present went unpainted. As written it cries wolf on any video where one person appears
briefly - and it is what sent me down this path.
