# SDOS-257 VividGlasses: red-cyan in natural colours, and a stronger Extra (11.2.257)

Built on 11.2.256. Reported: on a phone the red-cyan video gives the 3D effect but the colours are poor.

- The Dubois mix of 11.2.256 trades colour for less ghosting (olive skin, muted blues). Red now comes from the left view and green and blue from the right, so
  the colours are the footage's own; only very strong reds are toned down, and the picture is lifted slightly for the lenses. `ana_dubois` 1 gives 11.2.256's mix.
- Colour error against the original (Lab a/b, same picture in both eyes): skin 16 -> 2, blue 17.5 -> 0.5, lips 23 -> 6, pure red cloth 34 -> 20.
- Extra strong, red-cyan only: up to 6.4 % of the width apart (was 4.4 %), the screen just behind the faces so they come out of it; nothing comes out at the
  frame's border. Measured at 640 px wide: person +20 px (was +8), background -30 px (was -24).
- Side by side, top and bottom, and the looks without glasses give frames identical to 11.2.256. App 1.2.79 needs no change.
- Limit: natural colours ghost a little more than the Dubois mix, most at Extra strong.
