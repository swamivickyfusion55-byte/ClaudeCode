# SDOS-215 — Upright: faces lying on their side are swapped steadily; kissing faces keep their replacement

**Pack:** v11.2.215, built on v11.2.214. Engine `aequus-1.2.215-upright`.

**Asked:** "when face is sideways, like lying down on side, a bit flicker is there", "on smooches, face kept coming back and forth
between original and replacement", and "on few side poses, like lying down, where part of the face is visible, the swap doesn't
happen". (Also asked: "Redo may work without having to paste the photos". That is in the app, 1.2.64, not in this pack.)

I did not look at any footage. The test media are **synthetic** renders of the public "Lee Perry-Smith" head scan (CC BY 3.0):
- `make_turn.py rollbase=90`: a head **lying on its side** (turned 90 deg in the picture), looking at the camera (`lie_front`,
  turning 0-35 deg) or turned away from it (`lie_side`, 40-80 deg).
- `make_kiss3d.py`: **two heads kissing in profile**. They come together, press and tilt opposite ways, turn a little on and off
  the camera, and part. The head in front is shaded warmer so the two can be told apart. Two clips: faces at about 57-77 deg
  (`k3d_74`) and 63-87 deg (`k3d_80`).

Each clip has a phone-quality copy (noise, blur, lossy H.264), and every frame's true pose, 5 points and visible face are known.
All job numbers come from **the whole job at Ultra**, 11.2.214 against 11.2.215. Speed shortcuts are untouched. Both changes are
quality fixes and apply to every tier.

---

## 1. Lying on the side: flicker, and the swap not happening

### 1.1 What was wrong

insightface's detector finds a face lying on its side. But its **5 points** and the **106-point outline** are made for upright
faces. The 106-point model cuts a box around the face and never turns it. On such a face:

| clip (11.2.214, the job's own detection) | 5 points off (eye distances, mean) | outline overlap with the true face (IoU) | turn read vs true (deg, mean error) |
|---|---|---|---|
| lying, looking at the camera | 0.30 | 0.45 | 6.1 |
| the same, phone quality | 0.24 | 0.44 | 7.5 |
| lying, turned 40-80 deg away | **1.57** | **0.39** | **23.1** |
| the same, phone quality | **2.14** | **0.33** | **33.8** |

(`upright_probe_214_215.txt`, every 5th frame.) What this does:
- **Flicker.** The swap is aligned by the 5 points. When those points jump by a large fraction of an eye distance from one
  detection to the next, the pasted face jumps with them.
- **The swap doesn't happen.** The 3D-landmark model of 11.2.213 reads a lying, turned face as turned *past profile*: its turn at
  71-86 deg where the truth is 59-70, its nod and tilt wild. The turned-away rule (SDOS-213) then gives the person their own face
  back. On top of that, the 5 points are often rejected by the landmark gate (`kps_rejected` 94 of 97 detections on `lie_side`).

### 1.2 The change

When a face's 5 points say it is turned **40 deg or more in the picture** (or its box is clearly wider than tall), the engine:
1. cuts a square around the face (at most 640 px; a 4K frame costs no more);
2. turns it upright and finds the face again there;
3. reads its 5 points, its 106-point outline and its attributes on that upright picture, and turns them back into the frame;
4. reads the head's turn (3D model) on the same upright picture.

The face's box and detection score stay as found. Which way is "up" is tried on the detector at 320 px (the turn suggested by the
5 points, and +-90 deg). The face is then read once on the detector's full 640 px input; those are the points the swap is
aligned by. Upright faces, and faces tilted less than 40 deg, take exactly the old path (§3).

### 1.3 Results

| clip | 5 points off: 214 → 215 | outline IoU: 214 → 215 | turn error (deg): 214 → 215 |
|---|---|---|---|
| lying, looking at the camera | 0.30 → **0.04** | 0.45 → **0.77** | 6.1 → **4.1** |
| the same, phone quality | 0.24 → **0.04** | 0.44 → **0.77** | 7.5 → **3.5** |
| lying, turned 40-80 deg | 1.57 → **0.22** | 0.39 → **0.67** | 23.1 → **6.0** |
| the same, phone quality | 2.14 → **0.20** | 0.33 → **0.67** | 33.8 → **5.6** |

The whole job at Ultra (`turn_change.py`): the share of the visible face the swap changed, by the head's true turn, and the
frame-to-frame jumps of that share (a swap switching on and off, or jumping):

| `lie_side` (lying, turned away) | 11.2.214 | 11.2.215 |
|---|---|---|
| 40-45 deg | 0.12 | **0.29** |
| 45-60 deg | 0.07 | **0.28** |
| 60-70 deg | 0.04 | **0.25** |
| 70-76 deg | 0.06 | **0.19** |
| 76-85 deg | 0.08-0.10 | 0.00-0.03 (the turned-away rule of SDOS-213, as designed: read 78 deg or more) |
| jumps over 0.15 between frames | 3 (largest 0.34) | **0** (largest 0.03) |

Phone quality (`lie_sidedeg`): 45-60 deg 0.13 → **0.25**, 60-70 deg 0.12 → **0.22**, 70-76 deg 0.07 → **0.16**; jumps over 0.15
4 (largest 0.41) → **0** (largest 0.03). All the job tables are in `lying_job_214_215.txt` (run on the final files).

| `lie_front` (lying, looking at the camera) | 11.2.214 | 11.2.215 |
|---|---|---|
| share changed | 0.30 | 0.33 |
| jumps over 0.15 between frames | 2 (largest 0.40) | **0** (largest 0.01) |

The landmark gate rejected the 5 points on 48 detections out of 97, against 94 before (`lie_side`). On `lie_front` it rejected 0, against 23.

### 1.4 Cost

Faces lying on their side cost more to detect: about **2.1x** per detection (`cost_probe.py`, one core: 786 → 1647 ms per frame).
Upright faces cost nothing more: none of them was looked at on the bar clips, the kiss clips or the earlier contact clips
(`wide_probe.py`; upright and kissing face boxes are 0.6-0.75 wide per unit height, lying ones 1.6-2.0). A first version
detected at full size for every turn tried and cost 3.1x. Comparing the turns at 320 px left the accuracy unchanged
(0.22 against 0.23 eye distances, IoU 0.67 both, turn error 6.0 both).

---

## 2. Kissing: the face going back and forth between original and replacement

### 2.1 What was wrong

The turned-away rule of 11.2.213 gives a head back its own face when the 3D-landmark model reads it turned **78 deg or more**
(fully at 86). The reason: past that turn, the swap draws the replacement at the wrong angle. On the synthetic profile kisses of
SDOS-213 the faces read 72-76, just under the threshold. On the kissing heads of this pack, the model reads each face
**8-15 deg more turned than it is**. The other face hides the far side of the face and the nose, and the model fills them in as
turned further away:

| `k3d_74` | true turn | read | readings 78 deg or more |
|---|---|---|---|
| face behind | 57-71 | 67-85 (median 77) | 60 of 145 frames |
| face in front | 67-81 | 71-86 (median 77) | 43 of 106 |

| `k3d_80` | true turn | read | readings 78 deg or more |
|---|---|---|---|
| face behind | 63-77 | 72-86 (median 81) | 115 of 140 |
| face in front | 73-87 | 77-90 (median 83) | 110 of 118 |

(`kiss_turn_readings_214_yaw74.txt`, `_yaw80.txt`, every frame.) The readings go up and down with the kiss, so the replacement
faded out and came back again and again. That matches "back and forth between original and replacement". In the whole job,
11.2.214 gave the replacement away on **295 of 300 face-frames** of `k3d_80` (51 entirely, 244 in part) and **195** of `k3d_74`.

### 2.2 The change

The turned-away rule **stands aside for a face touching another face**: the boxes overlap, or the centres are less than 1.25
face sizes apart. This is the tracker's own contact test, now checked per face. It keeps standing aside for **0.5 s after the
faces part**, so a brief gap does not switch it on and off. Everything else about the rule is unchanged: a head alone, turning
away, still gets its own face back as in SDOS-213.

### 2.3 Results (whole job, Ultra)

| | 11.2.214 | 11.2.215 |
|---|---|---|
| `k3d_80`: face-frames where the replacement was given away (fully / partly) | 51 / 244 | **0 / 0** |
| `k3d_74`: the same | 6 / 189 | **0 / 5** (the moment the faces part) |
| `k3d_80`, face in front: frames where the swap changed under half its usual share (the original showing) | 94 of 150 | **30** |
| `k3d_80`, face behind: the same | 83 of 150 | **12** |
| `k3d_74`, face in front | 73 of 150 | **49** |
| `k3d_74`, face behind | 71 of 150 | **39** |

(`kiss_change.txt`.) `sheet_kiss_yaw80_input_214_215.jpg` shows input / 11.2.214 / 11.2.215 at frames 40, 70, 85 and 100. In
11.2.214 the face in front goes back to the original (closed eyes, stubble) at 70, 85 and 100. In 11.2.215 it keeps the
replacement on all four frames. The face in front was painted on 133 frames against 82 (`mask_dump`); the face behind is painted as before (on
162 frames, 55 % of its visible area: the face in front covers the rest).

### 2.4 What this gives up

A kissing face really turned beyond about 80 deg now keeps its replacement, as it did in 11.2.212 and before. The wrong-angle
drawing of SDOS-213 can show on it. In a kiss, that side of the face is mostly behind the other face. A face turned that far
away while **not** touching anyone is handled as in 11.2.213.

---

## 3. Unchanged

- **Faces neither lying nor in contact:** on the bar-free clip, 11.2.214 and 11.2.215 run today give **identical** output
  (`same.py`: 0 of 30 frames differ). Against a 11.2.214 output made on Nov 19 in another run, both differ by 0.6-0.8 grey levels
  over the whole picture. That is run-to-run noise, not this change. The job logs of the two runs match line for line, timings
  aside. On the bar clip with chocolate, the turned-away rule and the upright path never ran: 0 turns read, 0 faces looked at.
- **Earlier contact clips** (smooch, kiss with Detect pictures, phone quality), 11.2.214 against 11.2.215: §3.1.

### 3.1 Earlier contact clips

| clip (phone quality, Ultra) | 11.2.214 against 11.2.215 |
|---|---|
| two people kissing, frontal photos (`smoochdeg`) | **identical** (0 of 120 frames differ) |
| kiss with Detect pictures and genders (`mw_kissbdeg`) | **identical** (0 of 120 frames differ) |

In these older clips the turn rule never fired (0 given back) and no face was looked at upright, so nothing changes.

---

## 4. Tests

- `unit215.py`: 26 checks, all passed.
  - Stand-in models: the turn in the picture from the 5 points; the upright cut (60, 90, -90, 135, 180 deg come out upright and
    centred, at most 640 px); which faces are looked at and which are left as they are; turns compared at 320 and read at full
    size; a detector without an input size; failures never reaching the job; touching faces; the contact switch.
  - The real detector, 106-point and 3D models on the phone-quality lying head: 5 points 0.14 eye distances on average (0.33
    worst), turn within 6.8 deg on average (8.9 worst).
- Every earlier suite on the 11.2.215 files (`units215.sh`, `unit_suites.txt`): all passed, except the one check of `unit214.py`
  that the version string is "v11.2.214" (it is now v11.2.215).

## 5. Limits

- Real footage is not tested here. The heads are a scan without hair or real skin, and a real lying face can be partly in a
  pillow or under hair. Whether your clips behave like these renders can only be seen on your clips.
- **A second cause, found and not fixed in this pack.** On the phone-quality kiss with frontal photos (`mw_kissbdeg`), the face
  behind is about 40 % visible. On 6 frames (57-60, 71, 74) its replacement drops to about half: the swap changes 0.16-0.19 of
  its visible face against 0.33-0.40 around them. The detector finds it 25-44 px off, as usual for a covered face. But the hold
  that follows a covered face by its visible part (11.2.211, `_HH`) puts it **about 60 px further left**, with the same size, for
  4 frames at a time, and the paint misses part of the face. It is the same in 11.2.214. On the clean clip it happens on 2 frames
  (11.2.211 and 11.2.212 alike). Changing that hold needs its own round of contact tests. It is the next thing to fix if a real
  kiss still flips on the face behind.
- The kiss renders show the main cause of the back and forth, the one this pack fixes. If a real clip still flips, the job log says
  why: the `TURN` line (given back / kept for contact), the `GENDER` line (refused as the other gender, SDOS-212) and the
  identity lines.
- Lying faces cost about 2.1x to detect (§1.4).

## 6. Switches (`swap_engine._P`)

| key | default | 0 / off |
|---|---|---|
| `upright` | 1 | 11.2.214 (no upright reading) |
| `upright_roll` | 40.0 | deg turned in the picture before the face is read upright |
| `upright_score` | 0.30 | the face found on the upright picture must score this |
| `upright_wide` | 1.10 | a box this much wider than tall is also tried at +-90 deg |
| `upright_probe_px` | 320 | 0 = every turn tried at the detector's full size |
| `turn_contact` | 1 | 11.2.214 (the turned-away rule also on faces in contact) |
| `turn_contact_hold` | 0.5 | s after the faces part |

Job log: `UPRIGHT: ... looked at %d, read from there %d; turns read on the upright picture %d` and, on the `TURN` line,
`kept painted as it touched another face %d`.
