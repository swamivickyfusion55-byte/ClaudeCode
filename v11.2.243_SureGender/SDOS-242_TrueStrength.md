# SDOS-242 — TrueStrength: a bug of mine, a faster detector, and one concern withdrawn

Three things were asked for after the 11.2.241 job log. One was a real defect I introduced, one is a measured speed
gain, and one turned out not to be a problem at all.

## 1. A skipped restore no longer drags the faces after it down

**A bug introduced in 11.2.240.** The skip path (taken when the footage is no sharper than the swap already is) returned
a strength of `0.0`, and the caller stored it, because `0.0 is not None`. So every skipped frame reset the carried
strength to zero and the frames after it climbed up from nothing instead of carrying on — the exact opposite of the
comment written beside it. A real job skipped **170** crops.

`unit242` proves it directly: 11.2.241 hands back `0.0`, 11.2.242 hands back the `0.42` the face had.

**But this is not what was reported.** The job log showed a mean strength of 0.11 against 0.23 on an earlier job, and
that is the footage, not this bug: blurring one clip moved the mean from **0.339 to 0.176** by itself. The two jobs were
different videos, and `sharp_cap` is doing exactly what it was built to do — a soft shot gets less restoration. Faces
are not being under-restored.

## 2. The detector looks at a 480-pixel picture instead of 640

Measured on this build, on clips with the face filling 20–80 % of the frame **and on motion-blurred copies of them**,
because a job's frames are not stills:

| detector input | faces found (blurred clips) | mean score | ms per frame |
|---|---|---|---|
| 640×640 | 70/70, 84/84 | 0.73, 0.74 | 119, 115 |
| **480×480** | **70/70, 84/84** | **0.80, 0.82** | **66, 63** |
| 384×384 | 70/70, 84/84 | 0.79, 0.76 | 42, 45 |
| 320×320 | 70/70, 84/84 | 0.84, 0.81 | 31, 18 |
| 256×256 | 70/70, 84/84 | 0.82, 0.82 | 21, 16 |

Smaller input is both quicker **and more confident** — which matches insightface's own report that these keypoint
detectors under-score a face that fills much of the frame at large input sizes. 320 was better still, but 480 keeps far
more margin for a small or distant face, which these clips do not test.

Side by side on one clip, both versions run at once on the same machine:

| | 11.2.241 (640) | 11.2.242 (480) |
|---|---|---|
| detector | 436.8 ms | **234.2 ms** |
| detector calls | 145 | **126** |
| frames painted | 150/150 | **150/150** |

Fewer calls as well as half the time: a higher score means the wider re-probe pass fires less often.

**Honest sizing.** On the real job the detector was **858 s of 4627 s**, so this is worth about **8 %** — not the
quarter speculated earlier. The swap network itself is **48 %** (2781 calls at 794 ms) and already runs its fast path.
No further speed is promised until it has been measured.

`PHOENIX_DET_SIZE=640` restores 11.2.241 exactly.

## 3. The 11.2.239 placement hold — concern withdrawn

It was reported here as firing on 63 % of face-frames against a floor calibrated on synthetic clips, and flagged as
possibly making rapid movement worse. Measured, it is not.

**The probe had to be fixed first.** It read the geometry record, which is written *before* the hold changes anything,
so it was blind to every change made at the paste — the same mistake that made an earlier measurement of 11.2.239 come
back as "no change". `trace.py` now also records the placement recovered from the paste matrix.

| | placement error | jitter per frame |
|---|---|---|
| hold on | 26.37 % | 0.171 % |
| hold off | 26.28 % | 0.183 % |

(The 26 % is a constant offset from comparing template points against true landmarks; only the difference between rows
means anything.) The hold **costs 0.09 %** and **buys 0.012 %** — about a tenth of a pixel each way on a 300 px face.
Firing on 63 % of face-frames simply reflects how often this footage has something over a face. **Nothing changed.**

## Tests

`unit231`, `unit232`, `unit233`, `unit234`, `unit236`, `unit239`, `unit241` and `unit242` all pass on the final files.
A whole job on the shipping files: 150/150 frames painted, no tracebacks. The zip matches the tested copy.

New measurement tools: `recall.py` (detector recall per input size, on blurred frames as well as sharp) and `lag.py`
(what a placement hold costs in lag against what it buys in steadiness).
