# SDOS-233 — FastSwap: the same picture in about 20-28 % less time

**Pack:** v11.2.233, built on v11.2.232. New `fast_swap.py`; one call in `core_pipeline.py`; version strings. No app change (latest app 1.2.75), no new library.

## Asked
Is this the best possible quality, is there a newer technique, and can it be quicker without losing quality?

## Where the time goes
50 frames, two people, Ultra, on 2 processors: the swap network 71 % of the job, the rest mostly finding and recognising faces. 94 % of the network is 3x3 convolutions with
up to 1024 channels, already at the processor's limit: a newer ONNX Runtime (1.32) and OpenVINO at full precision are no quicker.

## Change
The Winograd form F(4,3) of a convolution gives the same numbers with a quarter of the multiplications. `fast_swap.py` rewrites 13 of the network's 20 convolutions that way, in
standard ONNX operations and with the same trained weights (once per start of the Space; 2 GB on disk beside the other models). Before use it is run against the original on
the spot; it is used only if every value agrees within a tenth of a grey step and it is at least 10 % quicker. Otherwise, or on any error, the original stays.

## Results (this test machine, 2 processors)
| | 11.2.232 | 11.2.233 |
|---|---|---|
| swap step in a job, per face | 1812 ms | 989 ms |
| 50-frame two-person job, with GPEN | 286 s | 230 s (of which 25-30 s one-time preparation) |
| the same with another job running beside it | 297 s | 267 s (of which 32 s preparation) |
| real face crops, 8-bit values that differ | - | 9 of 294912, by 1 grey step |
| paint masks of the finished job | - | identical (100 masks) |
| peak memory of the job | - | 8.6 GB (about 2.4 GB more) |

Control: two runs of 11.2.232 are not the same video either, because the film grain is random: inside the faces they differ by 1.3 grey steps on average (frames 20-50). 11.2.233
against 11.2.232 differs by the same 1.3 there, with no shift in brightness (0.00). The gain depends on memory speed: smaller on a busy machine.

`unit233.py`: 18 checks pass (switched off, little memory, no disk, damaged or cut-off file, not quicker: the original network stays every time).

## Looked at and not used
- **OpenVINO in bf16 on a processor with AMX:** the swap network in 0.24-0.56 s instead of 1.3-1.7 s, but not the same numbers (0.4 grey steps on average, at most 2.8), and without AMX
  four times SLOWER than now (6.0 s). Which processor the Space has is not known; the log now says it (`CPU: ... AMX yes / no`).
- **The rewrite for the other networks** (faces, identity, occlusion): no gain. **ncnn:** slower than the rewrite. **int8:** changes the picture.
- **HyperSwap 1a (256 px, FaceFusion):** a different look, so a choice, not a replacement: closed eyes, open mouths and side views come out better; the likeness to the photo is lower
  (0.73 against 0.80). About the same time. Research licence, like inswapper.

## Check on the Space
`FAST-SWAP: on - the same network in ... ms instead of ... ms a face` near the start of the first job after a restart. Switch: `PHOENIX_FAST_SWAP=0`.
