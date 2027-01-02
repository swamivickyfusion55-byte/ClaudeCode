# SDOS-258 TrueColour (11.2.258)

**Report:** red-cyan videos give the 3D effect, but still look a bit green through the glasses.

**Causes**
1. 11.2.257 brightened each colour channel separately and mixed some brightness into red. Skin lost a little red.
2. The cyan lens lets through much more light than the red one, so a picture that is correct on the bare screen looks greenish through the glasses.

**Changes (red-cyan only)**
- All three colours are brightened by the same factor, and nothing is mixed into red.
- Green is held back a little. `PHOENIX_3D_WARM` on the Space: 0 none, 1 a little, 2 default, 3 most.

**Checked** (`verification/truecolour258/unit258.py`): through a model of three kinds of lenses, the average green error against the original falls from 0.20 to 0.09 (typical),
0.60 to 0.36 (dark red lens) and 0.13 to 0.10 (leaky). Depth, side by side, top-bottom and the looks without glasses are identical to 11.2.257.

**Limits:** this is a model, not a measurement with real glasses. On the bare screen, white and grey are now slightly pink on purpose, so `unit257.py` reports its three
white / grey checks as failed at the default and passes them with `PHOENIX_3D_WARM=0`. Red-cyan can never show all the original colours.
