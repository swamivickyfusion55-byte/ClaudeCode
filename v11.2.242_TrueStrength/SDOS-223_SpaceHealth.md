# SDOS-223 — SpaceHealth: why a job was lost, a disk guard, and a lost video sent again

**Pack:** v11.2.223, built on v11.2.222. Engine `aequus-1.2.223-spacehealth`. New file `space_health.py`; small hooks in
`core_pipeline.py` (each job's start and end, the sampler start) and `phoenix_api_adapter.py` (the job-status reply). The swap
itself is unchanged. App: 1.2.70.

**Asked:** a card reading "ON SERVER · 75% · Job … not visible now — still checking (4 of 12)", "often … almost towards the
completion. Pls fix this."

## What the card means
The app asks the Space about the job every few seconds. "Not visible now" means the Space answered, but no longer knows the job.
A Space forgets its jobs only when it restarts: on a free Space the job list lives in `/tmp`, which a restart empties (there is
no persistent disk). After 12 such answers the app marks the job Lost.

The app never restarts a Space by itself. So the restart came from Hugging Face. The usual reasons:
- **Out of memory.** The free CPU tier has 16 GB. Over the limit, the Space is killed and started again.
- **Out of disk.** A Space's temporary storage is limited. Uploads stay 24 h and results 12 h, so many large jobs in a day can
  fill it.
- **The platform.** Hugging Face sometimes restarts or moves Spaces, or a Space is updated while a job runs.

Once the Space is running again, its own error message is gone, so the cause could not be seen.

## What changes
1. **The Space reports its memory and disk** in every job-status reply (`health`: memory used and limit, disk free and total).
   The app keeps the last reading. If the job is lost, the card says what the Space looked like just before, for example
   "Last seen: memory 15.2 of 16.0 GB, disk 41 of 50 GB free - nearly out of memory". The next loss then tells us which cause
   it was.
2. **Each job's log ends with its peak memory and lowest free disk:**
   "RESOURCES: peak memory 4.7 GB of 15.7 GB; lowest free disk 17.7 GB of 252 GB". A sampler thread checks every 5 s.
3. **A disk guard.** When free disk falls under 10 GB, uploads older than 2 h that no running job uses, and results older than
   3 h, are deleted, oldest first, until 15 GB are free. Otherwise nothing changes: uploads still stay 24 h and results 12 h.
4. **App 1.2.70 sends a lost video again by itself, once.** A single video's inputs (video, faces, settings) are kept on the
   phone until the job ends, so a lost job is resubmitted at once, with a note on the card. Split parts already did this
   (one automatic redo per part).

## Tests
- `verification/spacehealth223/unit223.py` (results in `unit223_results.txt`): 10 of 10 pass. They cover the memory and disk
  readings, the per-job line, the guard (what it deletes, what it keeps, when it stops), and the sampler. A first end-to-end job
  found that the sampler had not started (it was started before a function it uses was defined) and printed "0.0 GB" and "?";
  fixed, and the line now takes real readings at the job's start and end even without the sampler.
- The status reply carries `health` (checked on a real reply).
- End-to-end job on 223 and 222, same clip and settings (`verification/spacehealth223/e2e_results.txt`): the log line reads
  "RESOURCES: peak memory 7.2 GB of 15.7 GB; lowest free disk 17.7 GB" (the whole container's memory); the output is
  identical to 222's, 0 of 90 frames differ.
- App 1.2.70: `verification/keepinputs168/H170_results.txt`, 23 checks pass (the reading kept, the note on a lost card, the
  automatic resend and that it happens only once, the inputs kept until the job ends, and a job watched again after the app
  was reopened dropping them only when it really ends, not when the app closes).

## Limits
- This does not stop a restart. It shows why one happened and recovers the job. Recovering means starting the job again from
  the beginning, because the Space's partial work is gone.
- If Hugging Face restarts the Space for its own reasons, memory and disk will look normal on the card. That itself is the
  answer: the cause was not the job.
- A Space with persistent storage (a paid option) keeps jobs across a restart. The engine already uses it when `/data` exists.
- Updating a Space while a job runs also restarts it. Update only when it is idle.
