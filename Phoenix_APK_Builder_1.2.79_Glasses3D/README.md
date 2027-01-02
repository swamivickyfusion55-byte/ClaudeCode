---
title: APKBuilder
emoji: 🤖
colorFrom: blue
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# Phoenix APK Builder 1.2.79 (3D videos for glasses)

Upload these six files: `Dockerfile`, `app.py`, `build.sh`, `gradle.properties`, `README.md`, `source.zip`. The page title must
say Phoenix Mobile 1.2.79. versionCode is **199**.

**1.2.79 - 3D for glasses.** Under **3D effect** (Quality: Ultra) there are three new choices: **red-cyan** (paper glasses, red on the left eye; any screen),
**side by side** and **top and bottom** (3D TV, projector or VR headset). They need the Space **v11.2.256**; an older Space makes an ordinary video.

## 1.2.78 (a missing video is fetched from its Space again)

**1.2.78 - "Download failed: Failed to determine if primary..." and a merge stuck on that part.** The saved file, or the folder you chose, was moved, renamed or
deleted on the phone. Now **Download** and **Merge parts** look for the file by its name and, if it is not there, **get it from the Space again** (kept 12 hours
after the job finished); the merge then follows by itself. A card marked Missing also has a **Get video again** button beside Redo part. If the Space no longer has
the video, the card says so.

## 1.2.77 (one copy of each part in your folder)

**1.2.77 - a finished part was saved in your chosen folder two or three times.** Every check that asks "do I have this part already?" asked the
phone's media gallery alone. A file written into a folder YOU chose (the folder picker: an SD card, a Documents or cloud folder) is often not in the
gallery's index at all, so the answer was always "no": the card stayed "Done without a file", the app fetched the part from the Space again and wrote
it again - and Android's folder API does not refuse a name that is taken, it adds "(1)", "(2)". Now the app looks **in the folder you chose first**,
and a file of that name already there is written over instead of being joined by a second copy. A part that really is missing is still fetched again.

## 1.2.76 (a new video clears the old Detect identities)

**1.2.76 - picking a different video clears the Detect identities of the old one.** The pictures captured with "Send to slot" in Detect tell the
Space which person in the video gets which replacement face. They used to stay when you picked a new video, so a picture of somebody who is not
in the new video was still sent with the job, and the Space waited for a face that matched it. Measured on a two-person clip: with one such
picture the person was not swapped for the first 46 frames; with both left over **nothing at all was swapped, on every frame**. Now a new video
clears those pictures, their F / M letters and the slot-to-face links, and says so ("New video - the Detect identities of the old one were
cleared. Capture each person again in Detect."). **The replacement photos stay in their slots** - only the link to a person of the old video
goes. Capture each person again in Detect for the new video. Needs nothing from the Space (and a Space of v11.2.237 or newer also sets such
pictures aside by itself).

**This page itself:** it used to keep the version it shipped with in eight places, one of them the check that decides whether to offer the built
file. A build of any newer version was made and then refused - *"Not offering this file. It is not versionCode 195 (1.2.75)"* - with the APK
sitting finished in the workspace. The version is now in ONE place (`VER` / `VCODE` at the top of `app.py`) that every message and that check
read, so this cannot happen again. **Upload all six files, `app.py` among them** - uploading only `source.zip` builds the new APK and then
refuses to offer it. Everything else as 1.2.75.

## 1.2.75 (a part is never "Done" without its video; Get video again)

**1.2.75 - cards that were Done but had no video (only a Delete button, no Download button) and so kept the merge waiting:** when another
step was saving the same video, or the app thought it was saved already, it waited 12 s for the file and then marked the card Done even
with no file; a part's video can take longer to come down. The merge counts only parts with a file, so it waited for them for ever.
Now the app waits up to 60 s for the other save and **never marks a card Done without its file** (if there is none, it downloads the
video again). **Cards already in that state** are fetched again from their Space when the app is opened (the Space keeps a finished
result **12 hours**), or tap **Get video again** on the card; when the last missing part is down the merge starts by itself.
Needs nothing from the Space. Everything else as 1.2.74.

## 1.2.74 (a failed part says why; temporary Space errors are waited out)

**1.2.74 - a part that failed to start:** the card now shows **why** under its name, in red. Before, the reason was added to the card's name
("Ph job - SwamitechGradio17 - part ... - <reason>") and the card cut the name off after "part...", so a failed part never said why (the
progress row that holds the status text is not drawn for a Failed card). And when the **Space itself answers with a temporary error** - its
face-swap model could not be downloaded just now ("Model load failed ... could not download ... any mirror"), a rate limit, a 5xx, a Space
still starting - the part waits a minute and tries again, up to 5 times ("Space says: ... trying again in a minute (2 of 5)"), instead of
failing at once. Pairs with **Space v11.2.228** (its model download retries three times). Everything else as 1.2.73.

## 1.2.73 (3D motion: sway or camera orbit)

**1.2.73 - 3D motion (needs Space v11.2.226; Ultra):** with Depth motion, Pop-out + depth motion or Depth look + motion, a **3D motion**
choice under 3D strength: **Sway** (as before: the picture sways, the people and the background move against each other) or
**Camera orbit (people steady)** (like a camera moving round the people: they stay where they are and only the background slides
behind them, sideways, no push in and out). Sent as `effect_3d_motion: sway / orbit`. An older Space ignores it. Default: Sway.
Everything else as 1.2.72.

## 1.2.72 (merge of every finished split; Extra strong without ghosts)

**1.2.72 - the automatic merge:** a split whose parts are all finished is merged from EVERY place a part can become Done. Before,
only the normal download path asked for the merge; a part marked Done because its file was already saved (the app was closed or
frozen while it came down), saved by another step, or found again when the app was reopened never did, so the last part could
finish and nothing merged. Now each of those asks, and when the app is opened a split that finished (within 3 days) while it was
away is merged after a few seconds. A group is merged once for the same set of parts (a merge that failed is not tried in a loop:
tap **Merge parts now**); a part redone afterwards makes a new set and is merged again. Needs nothing from the Space. Works with
the **Auto-merge** switch (Advanced controls); **Merge parts now** works for any complete split, whatever its age.
**Extra strong text:** now describes the single-warp Extra of Space v11.2.225 (needs Space v11.2.225; 224 shows ghost shapes).

## 1.2.71 (Extra strong 3D and AI scene depth)

**1.2.71 - a stronger 3D (Ultra):**
- **3D strength: Extra strong** - twice the sway and a slow push in and out (Space v11.2.225: with a wider soft band around the
  people; 224 drew the background as a separate layer, which left ghost shapes). Sent as `effect_3d_strength: extra strong`.
- **AI scene depth** - a switch under 3D strength, shown with Depth motion, Pop-out + depth motion and Depth look + motion: an AI
  depth model gives every object its own depth (a table moves more than the wall behind it). About 0.3 s more per frame. Sent as
  `effect_3d_ai: on / off` (only "on" with an effect that moves). An older Space ignores both.
- Everything else as 1.2.70.

## 1.2.70 (lost jobs: why, and sent again)

**1.2.70 - a job lost when its Space restarts ("not visible now ... of 12", then Lost):**
- **Why:** with **Space v11.2.223**, every status check brings the Space's memory and disk; the app keeps the last reading (also
  across an app restart) and the Lost card ends with it - "Last seen: memory 15.4 of 16.0 GB - nearly out of memory", or
  "disk 2.1 of 50 GB free - nearly out of disk", or ordinary numbers when neither ran out (then the platform restarted it).
- **A single video is sent again by itself, once**, with the video, faces, Detect pictures, tags and settings it was sent with
  (1.2.68 kept them only until the job reached its Space; now until it ends). Parts of a split were already redone once (1.2.64).
- Everything else as 1.2.69.

## 1.2.69 (background blur choice for the depth look)

**1.2.69 - Background blur:** with Depth look or Depth look + motion, a **Background blur** choice under 3D strength: **None**
(the background as sharp as filmed; the darkening and the shadow behind the people stay), **Light** (the default: half the blur
of 1.2.67-1.2.68), **Normal** (as before). Sent as `effect_3d_blur`; needs **Space v11.2.221** (an older Space uses its own
blur). Everything else as 1.2.68.

## 1.2.68 (inputs kept; jobs continue after the app is closed; 3D strength)

**1.2.68:**
- **What is on screen stays:** the chosen video, the replacement faces, the Detect pictures and the F / M tags are saved as they
  change and come back when the app is opened again, after Android closed it in the background or it was closed. (Detect
  pictures were kept in the app's cache, which Android can empty; now in its own files.)
- **The app keeps running for the whole sending** - waking the Space, copying and cutting the video, uploading - with the
  "Phoenix is uploading" notification, not only during the upload itself (minimised, Android used to close it in between).
- **A job cut off before it reached its Space is sent again by itself** when the app is opened again (once, at most twice), with
  the same video, faces, Detect pictures, tags and settings; its card reads "continued by itself". Not for a job with painted
  marks (patch removal): that one says Interrupted as before. Once a job is on its Space it runs there whatever happens to the
  app, as before.
- **3D strength:** Subtle / Normal / Strong under the 3D effect (Space v11.2.220).

## 1.2.67 (3D without bars: Depth look)

**1.2.67 - 3D without bars:** two more choices under "3D effect (no glasses)" (Ultra only): **Depth look (no bars)** - the
background a little softer and darker, with a faint shadow behind the people, so they stand forward of it - and **Depth look +
motion (no bars)** - the same with the gentle sway. Sent as `effect_3d` = `look` / `look_depth`; needs **Space v11.2.218**.

## 1.2.66 (3D effect without glasses, Ultra)

**1.2.66 - 3D effect (no glasses), Ultra only:** under Output & quality, with Quality = Ultra, a new choice **3D effect (no
glasses)**: None (default), Pop-out frame, Depth motion, Pop-out + depth motion. It is sent with the job as `effect_3d` and
applied by the Space after the swap (**Space v11.2.217** or newer; an older Space ignores it). Not shown, and not sent, on the
other quality tiers.

## 1.2.65 (Ph_ file names; F / M tags you can correct)

**1.2.65:**
- **Saved results start with `Ph_`**: `Ph_<job>.mp4`, a split's parts `Ph_<job>-1.mp4`, `-2` ..., merged `Ph_merged_<split>.mp4`,
  images `Ph_Image_<time>.jpg` (were `Phoenix_...`). History cards read `Ph <job>`. Files saved before keep their names and are
  still found by them (Refresh, Merge parts).
- **Woman / man tags:** every detected face shows **F**, **M** or **?** under it - tap to correct it (? -> F -> M -> F). Each
  filled replacement slot shows the tag the job will use for it (top right of the tile) - tap to change it (? -> F -> M -> ?;
  ? = the Space decides). The tags go with the job as before (`person_gender`). The F / M reading comes from the Space: it needs
  **Space v11.2.216** (earlier Spaces sent none, so no letter appeared and tapping did nothing); on an older Space every face
  shows ? and can still be tagged by hand.
- **Redo part keeps the tags** with the split's faces (1.2.64 kept only the faces).
- Builder: leftover Kotlin compile daemons are stopped before building; the clean retry compiles Kotlin in-process.

## 1.2.64 (Redo part keeps the faces)

**1.2.64 - Redo part without putting the faces in again:**
- **A split keeps the faces it was sent with** (and the Detect pictures), copied into the app's own storage when its first part
  starts. **Redo part uses them** - the same faces as every other part of the video - so the slots can be empty (after the app
  was closed, or other faces were put in since). Only a split started with an older version still asks for the faces.
- **A part the Space lost when it restarted is run again by itself**, once, about 20 s after the Space answered again ("Running
  this part again"). A second loss of the same part shows Lost with Redo part, as before.
- **A Missing part whose file is back counts again:** Refresh and Merge parts look for it (where it was, or by its name anywhere
  in the phone's videos) and turn the card back to Done. In 1.2.63 nothing looked again once a card was Missing.
- **Lost and Missing cards have Delete**; a Lost card no longer offers Resume (its job is gone from the Space).
- Kept faces are removed with Clear all, and after 30 days.
- Everything else as 1.2.63.

## 1.2.63 (a split is merged after Redo part)

**1.2.63 - after Redo part, the split is merged:**
- **History keeps every part of a video not merged yet.** It kept the newest 50 entries only: the first parts of a split
  were pushed out by the jobs and the redone part after them, and the merge waited for ever.
- **Auto-merge merges the split the finished part belongs to** (it merged only the first mergeable split in History).
- **Merged again after a redo**, as a new file `Phoenix_merged_<group>_2.mp4` (the old name handed back the old video).
- **Each part's file is checked before joining.** A moved part is found again by its name; a deleted one is marked
  **Missing** with Redo part, and the message names it. Refresh no longer removes such a part.
- A redone part and its old copy are never joined twice; Redo part tapped twice runs the part once.
- Replaced, Lost and Missing entries no longer keep a Space busy or get watched again at start.
- Everything else as 1.2.62.

## 1.2.62 (Space control: status, Pause, Restart / Resume for each Space)

**1.2.62 - each Space's status, and Pause / Restart in the app:**
- **Status everywhere.** The dot on each Space number at the top shows its state on Hugging Face:
  - green: running;
  - blue: one of your jobs is running there;
  - amber: paused;
  - red: error;
  - light blue: starting or building;
  - grey: asleep, or not read yet.

  Under the selected Space's name (Connection card) the state is in words. It is read when the app opens and every 5 minutes.
- **Connection - "Pause / restart Spaces":** one row per Space with its state (and the error text when it has one), **Pause**
  and **Restart** (**Resume** when paused), a colour key and **Check status**.
- **Asked first, every time.** The app asks the Space whether a job is running. If one is, or the Space does not answer, it
  says in red that pausing or restarting stops that job for good. A restart is followed until the Space runs again (or fails).
- **A paused Space gets no jobs:** a split skips it, and a job sent to it says to resume it first.
- **Needs the saved token to have write access to the Spaces** (the same as "Push to all Spaces"). Without it, the app says
  so. It uses Hugging Face's own Space API: `/api/spaces/{owner}/{name}/runtime`, `/pause`, `/restart`.
- Everything else as 1.2.61.

## 1.2.61 (One upload: Detect sends the frame, not the video)

**1.2.61 - the video goes up once:**
- **Detect** ("Show frame & detect faces") and the **skin-tone Preview** send only the picked frame, as a photo. They used to
  upload the video (the selected range) first, so a split sent the video twice: once for Detect, then again in parts.
  Detect now takes seconds. The frame is the one the app shows at "FRAME n %" (n % of the whole video). With a trim set, the
  Space used to take n % of the trimmed range instead, a different frame from the one on screen.
- **The progress bar only moves forward.** Upload 0-35 %, faces 35-40 % ("Video sent - sending faces"), the Space's work
  40-96 %, download 96-100 %. It used to drop back to 4 % after the video upload, and again to the Space's own 8 %, which
  looked like a second upload.
- Works with every Phoenix Space version (the same Space routes). If the phone cannot decode the frame, the video is uploaded as
  before.
- Everything else as 1.2.60 (the copy of the picked video) and 1.2.59 (three uploads at once, stalls resume).

## 1.2.60 (Local copy: Phoenix no longer closed with the storage provider)

**1.2.60 - "Phoenix was closed because a system part it needs stopped (depends on provider
com.android.externalstorage ... in dying proc)":**
- A video picked from the gallery or Files is read through Android's storage provider. Phoenix kept that connection open
  for the whole upload (a single video) or the whole cutting (a split). When Android stopped the provider's process, it
  closed Phoenix with it - that is the message.
- Now Phoenix first copies the video into its own storage (a few seconds; the status line says "Copying the video into
  Phoenix (N MB)"), then cuts and uploads from the copy. The copy is deleted when the parts are cut, or when the upload ends.
- When there is too little free space for the copy (the video's size plus 400 MB), or the copy fails, Phoenix reads the
  picked video as before.
- Everything else as 1.2.59 (three uploads at once, a stalled upload steps aside and resumes).

## 1.2.59 (Upload queue: no more parts stuck at "Uploading video 2 %")

**1.2.59 - split parts no longer sit at "Uploading video 2 %":**
- **Why it happened:** the parts of a split went up one at a time, through a single upload slot, and every part waiting
  for that slot already read "Uploading video 2 %". When one part's Space stopped taking the video (asleep, restarting,
  overloaded), that part kept the slot for up to 15 minutes, then sent the whole file again in one request for up to
  15 more: every other part waited behind it at 2 %. Redo part put the part back in the same queue.
- **Now:** three parts upload at once (each to its own Space), so one Space that does not answer cannot hold up the rest.
- A part whose Space accepts nothing for **3 minutes** steps out of the upload slot, waits 20 seconds and tries again,
  resuming at the last byte the Space has (up to 5 times; then the card says Failed - check this Space, then tap Redo part).
  It no longer falls back to sending the whole file in one request after a stall.
- A part waiting for a slot says so: **WAITING TO UPLOAD**, "Queued - 2 parts ahead (3 upload at a time)".
- After the app is closed or updated, cards whose video never reached the Space show **INTERRUPTED** - "tap Redo part"
  (they used to stay at "Uploading video 2 %" for ever, with nothing sending them).

## 1.2.58 (Azure: new look)

**1.2.58 - new look ("Azure"):** a calm, professional light theme. Dark text on light surfaces everywhere: near-black body text
(16 : 1 contrast on white) and dark-grey secondary text (7.6 : 1) instead of the lighter grey; one azure-blue accent (#0F6CBD)
instead of burgundy and orange. The dark header, the black selected tabs, the dark "Video ready" tiles and the dark Patch
Removal / Belly editor are now light with dark text; white text remains only on the solid blue buttons (5.2 : 1). Nothing else
changed (Redo part, Skin tone and the small download as in 1.2.57).

## 1.2.57 (Redo part)

Upload every file in this pack, including `source.zip`.
The page title must say Phoenix Mobile 1.2.57.
versionCode is **177**.

**1.2.57 - Redo part works again:**
- A part the Space lost (the Space restarted and kept nothing) no longer says "not visible now - still checking" for ever:
  after about 3 minutes the card shows **LOST** and "Tap Redo part".
- **Redo part** did nothing because the part's clip was deleted right after its upload. The clip is now kept until the part
  is done. When it is gone (cards made by 1.2.56 or older), Redo part cuts the part again: from the original video the card
  remembers, or for older cards from the video selected in step 01 with the same trim as the split. Its messages now show on
  the card, not only in the status line.
- Put the same replacement faces in the slots first (Redo part says so on the card if they are missing).

**1.2.56 - "package appears to be invalid" fixed:** the 1.2.55 APK built fine, but the phone fetched it through Gradio's
file link, which broke off again and again (the Space log shows one 200 and then six 206 partial answers); the phone then
had a cut-off file. Now:
- the APK is for 64-bit ARM phones only and its native libraries are stored compressed: a far smaller download
  (it was 92 MB, mostly three unused copies of ONNX Runtime);
- it is offered only through the **Download** button (the direct, resumable `/phoenix-apk` link), never through Gradio's file box;
- the page shows the exact size: install only a file of exactly that size, never one marked "Download failed".

**Skin tone (since 1.2.55, needs Space v11.2.205):** step 04 **Skin tone**: a Darker / Brighter slider per replacement face (that
person's face, neck, arms and legs; everyone else stays as filmed), **Preview at N %** on the Space with Before | After and a
line to drag, and the setting sent with the job. Built on 1.2.54 (free-shape patch tap kept unchanged).

**1.2.54:** Tap draws a free shape on the dark patch, at most 4 square inches. Needs Space v11.2.193.

**Builder fix (1.2.24):** a build that was stopped half way used to leave a cut-off APK that made the next build
fail at the very end ("Unexpected end of ZLIB input stream"). Packaging now always starts fresh, and a failed
build is retried once from a clean tree.

**1.2.46**: the belly screen states the three rules: inside the fence, dark strands only, cluster at least 0.18 of the ear width. After Preview belly the measured fence is shown. Needs Space v11.2.137.

**1.2.42**: after Preview belly, drag the yellow box with one finger. Drag a corner or pinch to stretch it. One frame is enough for the whole video. Needs Space v11.2.122.

**1.2.32**: the **Belly clean** buttons work with Space v11.2.117 (one-go belly clean): **Preview belly** sends the frame to the Space as PNG (lossless) and shows the cleaned frame with the band outlined; **Use for this video** sends the one-go setting with the job. Needs Space v11.2.117 or newer.

**1.2.31**: **Belly clean** in the Patch Removal frame screen: a second mode next to "Paint a mark" with the on / off switch for the video, **Length** and **Breadth** of the band (50-150 %), **Preview belly** on the chosen frame (the cleaned skin, with the band outlined), Before / After and the outline on / off. Needs Space v11.2.111 or newer for the preview and the length / breadth.

**1.2.30**: a **Lower belly: clear skin** switch in the job options: every tattoo or mark on the uncovered skin from below the navel to the waistline is removed and the skin evened (Space v11.2.110 or newer; off by default).

**1.2.29**: a second job can be started while a job is split across Spaces: it uses an idle Space (checked with the Space itself), and a split uses as many idle Spaces as there are. Use with Space v11.2.101.

**1.2.28**: one Patch Removal mark can be painted at up to **10 positions** (was 6), up to 10 marks (was 4) and 20 positions in all (was 12). Use with Space v11.2.100.

**1.2.27**: the Patch Removal editor keeps every button on the screen (it is now drawn inside the app's own window,
inside the system bars, with a margin) and works in portrait and in landscape. Use with Space v11.2.98.

**1.2.26**: Patch Removal can take **several positions of the same mark** (+ Position) for when the person moves or
turns; the editor is landscape-only and no longer closes when the phone turns; controls in a side panel with the
action buttons always visible; zoom buttons and a magnifier under the finger; frame-by-frame stepping. Needs Space v11.2.97.

**1.2.25**: optional **Patch Removal** under the target video. Pick the exact frame, paint over a tattoo, mole or
dark mark with a finger (pinch to zoom), tap Preview to see it erased by the Space, then Freeze. Frozen marks are
removed on every frame of the video by the Space, even as they move. Needs Space v11.2.96.

**1.2.24**: "Push to all Spaces" no longer restarts a Space that is rendering: busy Spaces are updated by
themselves when their job ends (no running job is lost). Face restoration gets "GPEN + Cinematic" (fast face
restore, needs Space v11.2.92) as the default; plain Cinematic stays as the fastest choice; CodeFormer (which never
worked) is gone.

**1.2.23**: video uploads continue when the app is minimised (resumable upload in 4-MB pieces through the
Space's own routes, plus an "uploading" notification that keeps the app running while an upload is in
progress), and replacement faces can be saved with a name and picked from a drop-down with thumbnails.

**Installing:** install the new APK *over* the one on the phone - do not uninstall. Same app id, same signing
key and a higher version number, so Android updates in place and keeps your token, Spaces and History, and the
jobs keep running on the Spaces. The build log shows `Signing key (SHA-256): e2564a9b...`; it must be the same
on every build.

**1.2.42**: the belly mark is an eight-corner box. Detect shows M or F under each face; tap the letter if it is wrong, then send that face to the slot. Needs Space v11.2.130.

**1.2.46**: the paint brush is one step finer. S is half the old S, M is the old S, L is the old M.
