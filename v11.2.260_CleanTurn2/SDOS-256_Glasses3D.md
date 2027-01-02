# SDOS-256 Glasses3D: a finished video for 3D glasses (11.2.256, app 1.2.79)

Built on 11.2.255. Asked for: a 3D version that works with 3D glasses.

## What it does

A third kind of 3D beside the looks without glasses: two views, one per eye, made after the swap from the same depth. The people stand at the screen and a little in
front of it, with some volume of their own; the background lies behind. Nothing sways. Formats (settings.effect_3d): `anaglyph` (red-cyan, red on the left eye,
Dubois matrices), `sbs` (side by side) and `tb` (top and bottom), each view at half size, with the H.264 frame-packing mark that 3D TVs and VR players read. The app's
3D strength sets how far apart the views are (1.4 / 2.2 / 3.3 / 4.4 % of the width); "AI scene depth" gives the background's objects their own depth. Ultra only, as the
other 3D looks.

## Also fixed (both were there before)

- A job with a password got no 3D effect: the file was zipped first. The effect now runs before the zip.
- Every 3D job lost its last 2 frames (ffmpeg -shortest with the copied audio).

## Measured (synthetic room with two people; verification/glasses256)

- Same size and every frame, audio kept, in all three formats; the side-by-side and top-bottom streams are marked as such.
- Views read back with block matching at 720p, Normal: people 6 px in front of the screen, background 16 px behind (22 px apart).
- The red channel carries the left eye's view (swapped would be 2.5x further off).
- The old 3D looks give frames identical to 11.2.255 (5 looks x 3 strength/motion settings).
- Time on a 4-core test machine, 720p: 160-200 ms a frame; with AI depth 375-450 ms.

## Limits

- The depth is estimated from one camera: people have a little volume, not true stereo shape. Thin things beside them (hair, a hand stretched out) can smear slightly at
  the edges, more at Extra strong.
- Not tried on a real TV or headset.
