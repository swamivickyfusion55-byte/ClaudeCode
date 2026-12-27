# SDOS-243 — SureGender: better evidence before refusing a person their own face

Both fixes come straight out of the 11.2.242 job log, and both are narrow. The wider identity gate stays as it is.

## 1. The gender gate no longer refuses a person on one blurred frame

**What the log said.**

```
person 1: a face that reads (or looked) like a man was not given their replacement
GENDER: faces refused for a person because they read (or looked) like the other gender 27
RESTORE: ... 608 crops skipped (footage no sharper than the swap)      <- 47% of them
LIGHT: 24 of 1298 detected faces were dark; mean face luma 89
```

Person 1 is set female, and 27 of her faces read as a man's at over 0.88 confidence, so she was refused her own
replacement. Every earlier job reported `GENDER: 0`. What is different about this footage is that it is **soft** — 47 %
of the swapped crops had nothing the restorer could add, against 6.5 % on the previous job — and darker than usual.

The gate already demanded a clean front view, a firm detection and a face at least 48 px wide. None of those notices
that a face is simply too blurred to read a gender from.

**Two changes, both narrow.**

- **A gender reading is not taken at all on a face far softer than the picture it sits in.** The face's own Laplacian
  variance is compared with the whole frame's; below `id_gender_sharp` (0.35) of it, the model is not asked. Cost: one
  Laplacian over a half-size grey frame, about 2 ms at 720p, and the faces carry a reference to that grey frame rather
  than a copy.
- **The same answer must come up `id_gender_agree_n` (2) frames running before it refuses.** The same principle that
  fixed the mouth in 11.2.241: a model that really is sure reads the same way a frame later, and a misread on a blurred
  frame usually does not.

Either setting at 0 restores 11.2.242 exactly.

## 2. A weak Detect picture no longer starves the other person completely

**What the log said.**

```
IDENTITY-GALLERY: person 1: 10 views ... Detect picture matches them at best 0.34
IDENTITY-GALLERY: person 2: no extra views (not proven by the other person) ... best 0.51
```

A cascade, and the mechanism is exact: a view is admitted for one person only when the **other** person is anchored in
the same frame, and anchoring needs a Detect picture match of 0.40. Person 1 matched at **0.34**, so person 1 never
anchored, so person 2 could never be proven alongside them and collected **no views at all**. Both people then ran the
whole video identified from one weak picture each.

**The fix.** When nobody anchors on their own, the two faces in a frame are told apart by **which pairing of the two
people to the two faces fits better**. Both faces are already measured against both pictures, so this needs no model and
no extra pass — only two more dot products that have already been computed.

- `PAIR_FLOOR` **0.26** — neither face is taken for a person below this. Kept clear of where two *different* people
  begin to score alike, measured on this exact model (SCRFD det_10g + ArcFace w600k_r50) over 55 million impostor pairs:
  0.203 is a one-in-a-thousand false match and 0.257 one in ten thousand.
- `PAIR_MARGIN` **0.08** — the better pairing must beat the other by this much, or nothing is told apart in that frame.
  This is the margin the trackers that ship this rule use.

The job log now reports how many frames were resolved this way.

## Tests

`unit243`, 10 of 10. The two that decide whether this is shippable:

- **a face blurred far below its own frame is NOT read** — 11.2.242 read it at 0.97 and refused her;
- **two people who read alike are NOT split by the margin rule** — 0 frames told apart, so a lookalike cannot be
  separated by a coin toss.

And the one that shows the fix working: with both pictures scoring **0.40 and 0.36**, under the anchor bar, **20 frames
were told apart and both people collected 10 views each** — where before both got none.

`unit231`, `unit232`, `unit233`, `unit234`, `unit236`, `unit239`, `unit241`, `unit242` and `unit243` all pass on the
final files. Two whole two-person jobs on the shipping files: 150/150 and 120/120 frames painted, no tracebacks.
`unit236` was updated for the builder's extra return value.

## Settings

| name | default | what it does |
|---|---|---|
| `id_gender_sharp` | 0.35 | a face blurred below this share of the frame's sharpness is not read for gender at all (0 = 11.2.242) |
| `id_gender_agree_n` | 2 | the same gender answer must come up this many frames running before it refuses a person |
| `PAIR_FLOOR` (gallery) | 0.26 | neither face is taken for a person below this likeness |
| `PAIR_MARGIN` (gallery) | 0.08 | the better pairing must beat the other by this much |
