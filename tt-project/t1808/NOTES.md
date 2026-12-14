# t1808 notes (Flash with a voice: alone and with a start picture only; why the sound is loud; marked sheet)

Measure and read only; no code for ltx-rt (`no_push`). Times are PST of 12-13.

## State at 18:11 PST (run 7125)

- Rule: `RULE.txt`, commit c4597c438c59, committed 18:02 PST before any clip (its head line says 18:06: the commit
  time is the true one).
- Scripts (commit f5811dbdefe6): `drive1808.py` (driver, on the box), `job1808.sh` (one set per device job),
  `send1808.sh` (sender chain under the box lock, pulls logs and rows).
- Box: yyz2-d30u08 only so far. Ledger entry 10125 (files under `/mnt/raid/smarton/fasth3-t1793`: out/t1808,
  in/t1808, bin/drive1808.py, bin/job1808.sh, jobs/job-t1808-*). Nothing of ours may run there after 19:10 PST; the
  sender sends nothing after 19:00 PST and the job's deadline is capped at 19:09 PST.
- Chain `chain1808` (detached from run 7125: `state/runs/7125/chain1808.log`, `.rc`) sends sets `vref` (arms a = the
  voice alone, b = the voice + start picture only; task ref2va) then `vfl` (arms at, bt: plain twins; task t2va).
  Job t1808-vref-1 started on the box at 18:09:09 PST, after task 1810's job left the lock.
- Note posted: FIRST flash voice arms.

## Where results go

- `/home/smarton/fasth3/data/flash-voice-arms/jobs/t1808-<set>-<n>.{log,res}`; rows in
  `/home/smarton/fasth3/data/flash-voice-arms/out/<set>/<arm>/results.jsonl`, sound in `.../s<seed>/audio.npy`.
  frames.yuv stay on the box (`/mnt/raid/smarton/fasth3-t1793/out/t1808/<set>/<arm>/s<seed>/`): picture reads must
  run there under `ttp lock --cpu yyz2-d30u08` before 19:10 PST.
- 1793's rows for arm c (voice + start + last) and its twin: `/home/smarton/fasth3/data/flash-ref-weights/{out,snd}`;
  noise hashes s42 video 86f4a49f, audio 0373310f; s43 bf2f6280 / a3d9e75b; s44 66c38c4a / 71125d39.

## Next steps, in order

1. Check the vref job's log: `hooked: true` and the video/audio hashes equal 1793's; arm errors.
2. Marked sheet: pull `/mnt/raid/smarton/fasth3-t1793/in/pics/sheet.png` (sha256 ddb27801...), turn the ginger fur
   of the cat panels blue (hue about 220 degrees), keep the white paws, save as
   `/home/smarton/fasth3/data/flash-voice-arms/in/sheet-marked.png`, then
   `ttp detach sheet1808 --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1808/send1808.sh chain sheet`.
3. Code read: why -12 LUFS with full-scale peaks against the tree's -18.0 LUFS / -6 dBFS setting (no job).
4. Reads: likeness + wer on yyz2-c31u02 (before 20:15 PST; from `tt-project/t1793/snd1793.sh`), LUFS/peak/clipping,
   still-area flicker a vs at and b vs bt and the sheet look on the box CPUs (before 19:10 PST).
5. Notes ROWS / WHY / PATHS, the dated section in `/home/smarton/fasth3/private/flash-ref-weights/ROWS.md`,
   result.json.
