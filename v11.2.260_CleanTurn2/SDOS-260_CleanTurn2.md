# SDOS-260 CleanTurn2 (11.2.260)

Built on 11.2.259. Found in its regression set: for a **lying** head beside another person the swap faded out past profile and came back while the head was still turned away.

**Cause:** at 110 deg the 3D model suddenly reads a lying head as hardly turned. The eyes were then not read, and the old rule voted to bring the replacement back.

**Changes**
- Once a head is in a far side view, its eyes are read on every detection until they are clearly apart (`turn_gap_keep`), whatever the 3D model says.
- Eyes looked for and not found give no vote either way.
- The way back starts a little earlier (`turn_gap_back` 0.035, was 0.05) and is a quicker cross-fade (`turn_xfade_back` 0.17 s, was 0.27).
