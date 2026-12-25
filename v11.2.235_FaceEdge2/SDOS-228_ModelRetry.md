# SDOS-228 — ModelRetry: a restarted Space retries its model download before refusing a job

**Pack:** v11.2.228, built on v11.2.227. Only `core_pipeline.py` (the swap model's download) plus the version strings. App: 1.2.74.

**Asked:** a screenshot of three parts on three Spaces, all "Ph job - ... - part..." FAILED at the same minute, and "Why this error".

## What the screenshot shows and what it does not
- No job number ("Ph job -", not "Ph <id>"): the parts failed while being sent, before a Space accepted them.
- The app marks a part Failed here only when the Space (or the answer) is wrong: a dropped connection or a timeout shows "No network" and waits, and an upload that
  stalls is retried. So the Space answered with an error. The text of it could not be read from the card (see 1.2.74 below) and is not in the screenshot.
- All three failed in the same minute, on three Spaces. One candidate that fits: an update restarts a Space; the first job after a restart downloads the
  face-swap model (554 MB) from community mirrors (the weights are not pinned; /tmp is wiped at every restart). If every mirror fails at that moment the Space
  refuses the job with "Model load failed: Could not download inswapper_128.onnx from any mirror". Not confirmed: that needs the Space's own log of that minute.
- The Space accepts a job with exactly what app 1.2.73 sends (tested through the real submit endpoint on 225 and 227), so the new 3D settings are not the cause.

## What changed
- **Space 228:** the download goes round the mirrors three times, 20 s apart, before the job is refused; the refusal names the last ten tries. A short mirror outage,
  a rate limit or several Spaces downloading together no longer refuses the first job.
- **App 1.2.74:** a Failed card shows its reason (before, it was added to the card's name, which the card cuts off after "part...", and a Failed card draws no
  status row); a part waits a minute and tries again, up to 5 times, when the Space answers with a temporary error (model load / download, 429, 5xx, starting).

## Tests (`verification/modelretry228/results.txt`)
Submit through the real endpoint with a failing download stub: 227 refuses after one round; 228 accepts on round 2, and gives the clear message after 3 rounds when every
attempt fails. The classifier: 14 of 14. The swap, the 3D and every other path are untouched.

## Limits
- This does not prove the three failures were the model download: the Space's log of that minute (the first lines after "Application Startup" and a line "Model load
  failed" or "Could not download inswapper_128.onnx") would. From now on the card says it.
- A Space with persistent storage keeps the downloaded model (the code caches in /data/models when /data is a real volume); a free Space downloads it again after
  every restart.
