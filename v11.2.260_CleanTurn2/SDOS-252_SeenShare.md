# SDOS-252 — SeenShare

**The "lopsided result" warning stops firing on somebody who is simply not in much of the video.**
Built on 11.2.247. The video output is identical to 11.2.247 — only a log message changes.

## The fault

A person's share was measured against every frame of the video:

    _pcs = {sl: 100.0 * _sp.get(sl, 0) / _outn for sl in _slots_all}

So anyone who appears briefly read as a lopsided result however well they were swapped. Four
real jobs were flagged this way. In every one, the person was painted on essentially all the
frames they appear in:

| flagged as | on screen | painted, of the frames they were recorded on |
|---|---|---|
| 13 % of the video | 4 of 28 chunks | 213 of 213 = **100 %** |
| 1 % | 1 of 27 | 21 of 21 = **100 %** |
| 8 % | 3 of 27 | 127 of 127 = **100 %** |
| 33 % | 9 of 25 | 485 of 490 = **99 %** |

Four false alarms, and they cost a day: they are what pointed the audit at the identity gate,
which turned out to be healthy.

## The change

The share of the whole video is still reported, because it is worth knowing. The WARNING now
asks the only question that is a fault — was somebody who WAS there left unswapped:

* `_LOPSIDED_MIN_SEEN` 30 — only consider a person the tracker recorded on at least this many
  frames, so a one-second appearance is never judged.
* `_LOPSIDED_MIN_HIT` 70 — warn when under this share of those frames was painted.

The per-person figure is capped at 100 %: painting carries through a detector gap, so a slot can
be painted on more frames than it was recorded present, and "105 %" reads like an error.

Before: `people: #1 13% · #2 84%` + LOPSIDED warning.
Now: `people: #1 13% of the video (100% of the frames they are in) · #2 85% of the video
(100% of the frames they are in)`, no warning.
A real failure still warns: `#1 34% of the video (34% of the frames they are in)` → person 1.

## Tests

`verification/seenshare252/unit252.py`, 10 of 10, driven by the four real jobs' own numbers.
Live suites on this pack: 246, 244, 243, 242, 241, 239, 236, 234, 232, 231, 223, 209, 204, 176
all pass. The only engine difference from 11.2.247 is the version string.
