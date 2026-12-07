# SDOS-225 — GhostFree: no ghost shapes around the people in Extra strong or with the AI scene depth

**Pack:** v11.2.225, built on v11.2.224. Engine `aequus-1.2.225-ghostfree`. Only `depth3d.py` changes (plus the version
strings). App: 1.2.72 (which also fixes the automatic merge).

**Asked:** "I see that there is ghost like shadowy creations around the characters, both in strong and extra strong. Please fix
this, your earlier strong identification was better when we didn't have extra strong."

## What was wrong
11.2.224 drew the picture in two layers whenever Extra strong or the AI scene depth was on: the background with the people
taken out and something put in their place, and the people over it, each moved by its own depth. With a large motion between
the two layers, a strip of background that was never filmed is uncovered beside each person. 224 filled it from earlier frames
and from a wide blur of what lay around; the result was pale, washed-out patches beside heads and shoulders, and a light fringe
of the old background colour along the people's soft outline moving with them. "Strong" itself is the single warp of 11.2.223
and had none of this; it showed ghosts only when the AI switch was on (which also used the two layers).

I tried to repair the layers first (the outline's colours taken from the person's solid part; the hole filled by an inpaint
instead of a blur; no haze). Against the true scene (`ghost_probe.py`, `make_room.py` with the true background, colours and
alpha) the pale patches turned into a dark smudge round the head: what was never filmed can only be guessed, and a guess shows.
So the layers are dropped.

## What changed
- **Extra strong and the AI scene depth use the single warp of Strong again** (`layered = 0`): a person moves as one piece, the
  background around them stretches with them, nothing is invented. The two-layer code stays in the file, off.
- **Extra strong** = twice the sway, the slow vertigo push (the far background grows and shrinks, the people keep their size),
  and a soft band around the people that is wider in proportion to the strength (`band_ref` 1.5), so the larger motion stretches
  the background over as much, in proportion, as Strong does.
- **AI scene depth** is the background's depth in that same warp: nearer things in the background move more than the wall; the
  people stay one solid piece.
- **Removed:** the distance haze (it veiled the background) and the extra clarity / colour on the people.
- **Subtle, Normal and Strong without the AI switch are unchanged** from 223.

## Tests (synthetic room with known depth, and the public sample photo; no user footage)
- **Strong = 223:** depth look + motion at Strong, 225 against 223, the room clip: 0 of 120 frames differ.
- **Looks** (`sheet_225_*.jpg`): Strong, Strong + AI, Extra and Extra + AI on the photo clip and on the room with the people
  standing still, at both ends of the sway: no pale patches, no dark smudge, no outline; Extra shows more motion with the same
  stretch as Strong. A deliberately hard scene (a near box, a far box, still people) shows the same mild stretch streaks as
  Strong, no more.
- **ghost_probe** (`ghost225.txt`): the mean error against a two-layer ideal rises with the motion (Strong 9-10, Extra 12-14 grey
  levels) since the ideal has no stretch at all; it was used to find the dark smudge, not as the pass mark.
- **End-to-end Ultra job** (`results_225.txt`): Extra strong + AI depth applied on 60 of 60 frames, 0.67 s a frame for the 3D pass (about 0.3 s of it the AI depth) after a 197 s swap; the job's message reads "3D: depth look + motion (extra strong) (AI depth)". Cost: Extra with the AI switch is about 0.67 s a frame, 224's two layers were 0.9 s.

## Limits
- With a large motion the background next to a person is stretched: streaks along the outline where the background has edges.
  That is Strong's look, larger. If Extra is too much, use Strong.
- The two-layer picture could look right when people walk across a static background (it can use what was seen earlier); it
  does not now. Most videos have people staying in place, where it could not.
