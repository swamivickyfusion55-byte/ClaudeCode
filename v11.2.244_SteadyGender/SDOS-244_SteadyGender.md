# SDOS-244 — SteadyGender: fixing the flicker 11.2.243 introduced

**Reported.** "This version is worsened.. The face keeps on flickering/moving."

This is a regression I introduced, and it is worth recording how, because the mechanism is a trap worth remembering.

## What went wrong

11.2.243 added two things to the gender gate in the same version:

1. **"The same answer must come up twice running before it refuses."** The counter was only ever incremented and
   **never reset**, so it was really "twice *ever*". After the second objection the gate refused that person on **every
   frame after it**.
2. **"A face too soft to read is not read at all."** So on a soft frame there is no reading, no objection, and the face
   is painted.

Separately each looks safe. Together they *alternate*: a sharp frame objects and the face is dropped, a soft frame gives
no reading and the face is painted. **That alternation is a face appearing and disappearing** — which is exactly the
defect the change was supposed to remove.

The reporting job is the worst case for it: **364 of 1481 detected faces were dark**, the most of any job in this
series, so sharp and soft frames alternate constantly. The log shows the damage without ambiguity:

```
PER-PERSON painted={0: 1569, 1: 1275} recorded={0: 1651, 1: 1233}
```

Person 1 was **tracked on 82 frames where nothing was painted**. Every earlier job had painted ≥ recorded.

## The fix

The count now resets on **any frame that does not object**, so only *consecutive* objections count — which is what the
comment beside it claimed and not what the code did. The consequence that matters:

- an **unstable** reading never refuses at all, because it can never reach two in a row;
- a face that genuinely reads as the other gender objects on every clean frame, reaches two, and is still refused
  exactly as before.

## Tested on the pattern that caused it

`unit244`, 7 of 7:

| pattern | 11.2.243 | 11.2.244 |
|---|---|---|
| objects every other frame (dark footage) | refuses from the 2nd objection onward | **never refuses** |
| objects on every clean frame | refuses | refuses, unchanged |
| objects, pauses, objects again | refuses at once | the count starts again |

The test checks the engine's own reset, not a re-implementation of it, and that a fresh track starts at zero.

`unit231`, `unit232`, `unit233`, `unit234`, `unit236`, `unit239`, `unit241`, `unit242`, `unit243` and `unit244` all
pass on the final files. Two whole two-person jobs on the shipping files: 150/150 and 120/120 frames painted, no
tracebacks.

## The lesson

Two changes that are each safe alone were shipped together without a test for their *interaction*. The sharpness gate
creates frames with no reading; the agreement counter assumed every frame has one. `unit243` tested each change on its
own and both passed. Nothing tested a sequence of mixed sharp and soft frames, which is what real footage is.

11.2.243 is the only version carrying this fault. 11.2.242 has the mouth fix, the restorer fix and the faster detector
without it.
