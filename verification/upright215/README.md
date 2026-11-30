# Evidence for SDOS-215 (v11.2.215 Upright)

Synthetic media only, no user footage. The renders are of the public "Lee Perry-Smith" head scan (CC BY 3.0), made with `../fastrestore/head3d.py`:
- `../fastrestore/make_turn.py OUT rollbase=90 maxyaw=35 deg=1`: `lie_front`, lying on its side, looking at the camera.
- `../fastrestore/make_turn.py OUT rollbase=90 minyaw=40 maxyaw=80 deg=1`: `lie_side`, lying, turned away.
- `../fastrestore/make_kiss3d.py OUT yaw=74|80 offa=-10 deg=1`: `k3d_74`, `k3d_80`, two heads kissing in profile.

Each clip comes with its ground truth (`_gt.npz`). The earlier contact clips (`smoochdeg`, `mw_kissbdeg`) are those of SDOS-211.

| file | what |
|---|---|
| `upright_probe_214_215.txt`, `up_probe.py`, `lie_probe.py` | the job's own detection on the lying clips: 5-point error, outline IoU, turn read (§1.1, §1.3) |
| `lying_job_214_215.txt` | the whole job at Ultra: share of the visible face swapped by true turn, frame-to-frame jumps (§1.3) |
| `cost_probe.py`, `wide_probe.py` | detector passes and time per detection; which faces the upright path looks at (§1.4) |
| `kiss_turn_readings_214_yaw74.txt`, `_yaw80.txt`, `kiss_probe.py` | the 3D model's turn readings on kissing faces, every frame (§2.1) |
| `kiss_change.txt`, `../fastrestore/kiss_change.py` | the whole job at Ultra on the kiss renders, 214 against 215 (§2.3) |
| `sheet_kiss_yaw80_input_214_215.jpg` | input / 11.2.214 / 11.2.215 at frames 40, 70, 85, 100 |
| `behind_probe.py`, `trace_kps.py`, `mw_kissbdeg_face_points_frames50-79.txt` | the second cause, not fixed: the 5 points the job aligns the face behind with (frame, size, centre, eyes, nose) against the detector's (§5) |
| `../fastrestore/unit215.py`, `units215.sh`, `unit_suites.txt` | unit checks, and every suite on the 11.2.215 files |
| `run1.sh`, `runk.sh`, `sA.sh` ... `sF.sh` | how the jobs were run (two at a time, 2 cores each) |
