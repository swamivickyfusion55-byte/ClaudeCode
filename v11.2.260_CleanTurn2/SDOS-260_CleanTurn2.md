# SDOS-260 CleanTurn2 (11.2.260)

Built on 11.2.259. Found in its regression set: for a **lying** head beside another person the swap faded out past profile and came back while the head was still turned away.

**Cause:** at 110 deg the 3D model suddenly reads a lying head as hardly turned. The eyes were then not read, and the old rule voted to bring the replacement back.

**Changes**
- Once a head is in a far side view, its eyes are read on every detection until they are clearly apart (`turn_gap_keep`), whatever the 3D model says.
- Eyes looked for and not found give no vote either way.
- The way back starts a little earlier (`turn_gap_back` 0.035, was 0.05) and is a quicker cross-fade (`turn_xfade_back` 0.17 s, was 0.27).

**Measured** (17 whole jobs without the swap network; share of full strength past 104 deg, lower is better)

| Clip | 11.2.258 | 11.2.259 | 11.2.260 |
|---|---|---|---|
| Lying, another person near | 1.00 | 0.60 (came back in between) | 0.02 |
| Lying, turning away | 0.99 | 0.98 (came back in between) | 0.00 |
| Lying, alone | 0.11 | 0.01 | 0.02 |
| Tilted, alone | 0.95 | 0.00 | 0.00 |
| Upright, alone | 0.30 | 0.01 | 0.01 |
| Nodding far down at 115-120 deg | 1.00 | 0.53 | 0.61 (the known limit) |

Three kisses, covered side views, side views to 86 deg, swinging heads, a head turning to 45 deg: the fade never came on. On the way back the replacement is at full strength
at about 75 deg and half at about 84.
