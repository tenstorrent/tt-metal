# Task 1825: CPU fold check (LightX2V v1.3, device-style fold, 107 frames, seed 44)

Run 7164, 19:57 PST 12-13. Luma lines are read on raw clips; the serving host corrects them for users.

- Host: yyz2-c21u08 (c). Out: (a) no free host, exabox (b) no idle node in bh_wan_machines (all allocated/drained/down at 19:50).
- Folder /mnt/raid/smarton/fasth3-t1825fold (ledger #10170, ends 2026-12-20). Job `fold1825` (detach, pid file in detach/):
  `tt-project/t1825/jobfold1825.sh` (task 1770's job, CPUs 8-31, 24 threads, nice 19, H3 parts and the v1.3 adapter read in
  place from /mnt/raid/smarton/fasth3-c21u08/models, sha256 checked against the lists, waits for task 1792's queue
  (`fasth3-t1792/detach/queue.rc`), other renders and 240 GB of memory).
- Expected: start about 07:00 PST 12-14, render about 3 h, rows about 10:30 PST 12-14.
- Next: when `ttp detach --check ... fold1825.rc` passes: `bash tt-project/t1825/readfold1825.sh` (fetches to
  /home/smarton/fasth3/data/fold-check/read, encodes, B1 rows, verdict by tt-project/t1740/RULE.txt, unchanged). Then notes
  `ROWS fold check: ...`, `ttp note --to sulphur` (<=1000 chars, ends [Authored by AI]), result.json message, close ledger #10170
  after fetching, `tp-commit --check`.
- fp32 arm on record: /home/smarton/fasth3/data/t1740/lx107/dark96-ref.txt (same decode pipeline).

Run 7172, 20:12 PST 12-13 (coordinator update 19:58, owner msg 5601): moved to yyz2-d35u02. Job fold1825 stopped on c21u08 (render had not started);
its folder there removed, ledger #10170 closed. New folder /mnt/raid/smarton/fasth3-t1825fold on d35u02 (ledger #10175, ends 2026-12-20).
jobfold1825.sh/gofold1825.sh edited: host d35u02, models read in place from /mnt/raid/smarton/fasth3-d35u02/models (sha256 checked against lists),
no wait for task 1792's queue (its render runs beside on CPUs 32-55), memory wait kept (NEED_GB 240). Venv built 20:10, adapter hash ok; parts hash (73 GB) running.
Render 24 threads, nice 19, CPUs 8-31, about 3 h: rows about 00:30 PST 12-14, latest 02:00. Job log /mnt/raid/smarton/fasth3-t1825fold/job.log, state file `state`.
Next: when `ttp detach --check --host yyz2-d35u02 ...fold1825.rc` passes: readfold1825.sh must be edited for host d35u02 (it fetches from c21u08: check its H line), then
ROWS note, `ttp note --to sulphur`, result.json message, close #10175 after fetching, tp-commit --check.

Run 7265, 00:10 PST 12-14 (coordinator update 23:58 PST 12-13, owner's agent msg 5706): the render is paused, not failed.
- Read at 00:04 PST (one ssh, read only): state `running`; render pid 1423027 in state T (SIGSTOP by the coordinator at 23:54:45 PST
  for the serving project's stream timing on d35u02); job script pid 1416237 waits on it. 1-minute load 4.75.
- Render launch 20:14 PST 12-13. Forwards: 42.9 / 46.8 / 48.7 / 50.7 min, forward 4 done 23:26:15 PST, final-latents.pt written
  (sha256 3b4795bdd1b1a386, std 1.9972; fp32 arm on record: 6c7328a4ef3955a9, std 1.9971). The decode ran 28.5 min before the pause
  (the fp32 render's decode took 26.9 min on c31u02, its forwards 38 min each): about 5 to 10 min of decode and save are left.
- The coordinator sends SIGCONT at the serving project's done note, 00:45 PST at the latest. Do NOT relaunch. Only if at a wake after
  00:50 PST the pid is still in state T: `ssh yyz2-d35u02 kill -CONT 1423027` and note the time. No new CPU render on d35u02
  (new ones go to yyz2-d26u08).
- Risk seen, nothing done about it: the job's memory watcher ends our render when under 40 GB are available (137 GB at forward 4).
  If that happens the forwards and final-latents.pt are kept: a relaunch redoes the decode only, and it would go to the coordinator
  first as a STOP note (a relaunch on d35u02 is a new CPU run there).
- readfold1825.sh already reads from d35u02 (H line checked). Wait probe: tt-project/t1825/wait1825.sh (job ended, or past 00:50 PST
  and still state T).
- Next, at the wake: (state T after 00:50 PST: SIGCONT, note, wait again) else `bash tt-project/t1825/readfold1825.sh` (exit 75: run
  again), copy kept in /home/smarton/fasth3/data/fold-check/read; ROWS note; `ttp note --to sulphur`; update 22:18 PST: check no
  FastH3 process of ours is left on d35u02 (task 1792's render may still run: then task 1792 sends Quad's reply); remove our folder
  by the removal rule and close ledger #10175; result.json with cells fp32-arm and device-fold-arm; tp-commit --check.

Run 7271, 00:16 PST 12-14 (coordinator update 00:10 PST, the serving project's note cbc329da9deafb01): the pause goes on until
the serving project's done note. This REPLACES the 00:50 PST line of run 7265.
- Do NOT send SIGCONT to pid 1423027, also not after 00:50 PST. The coordinator resumes it and writes the time as an update.
  Do NOT relaunch. No new CPU render on d35u02.
- Read at 00:14 PST (one ssh, read only): pid 1423027 still in state T, state file `running`, 1-minute load 4.30, 156 GB available
  (the job's memory watcher ends the render under 40 GB: far away). Nothing lost: 4 forwards done, final-latents.pt kept, the
  decode has about 5 to 10 min left once it runs again.
- wait1825.sh changed: it passes only when the job fold1825 has ended (the 00:50 PST clause is gone).
- At the wake that brings the coordinator's resume time: `DUE fold check: yyz2-d35u02 | resumed <HH:MM PST> | rows about <resume +
  25 min>`; if the job has already ended, go straight to the read.
- At the wake after the job's end, unchanged: `bash tt-project/t1825/readfold1825.sh` (exit 75: run again), copy kept in
  /home/smarton/fasth3/data/fold-check/read; ROWS note; `ttp note --to sulphur`; update 22:18 PST: check no FastH3 process of ours
  is left on d35u02 (task 1792's render may still run: then task 1792 sends Quad's reply); remove our folder by the removal rule
  and close ledger #10175; result.json with cells fp32-arm and device-fold-arm; tp-commit --check.

## Run 7293 (01:25 to 01:40 PST 12-14): render ended, the fetch waits for the box lock
- fold1825 ended rc 0 at 01:27:32 PST 12-14 (someone resumed pid 1423027; state file `done`, 107 frames, out/ complete with
  FILES.sha256 and DONE). 1-minute load on yyz2-d35u02 at 01:28 PST: 8.68; 277 GB available; no reboot since launch.
- The read did not run yet: `ttp lock --cpu yyz2-d35u02` is held exclusively by sulphur task 10993 (run 33877) since 01:23 PST
  for its stream timing (coordinator's 01:20 PST update: to 02:45 PST at the latest). A foreground read timed out on the lock
  with nothing fetched.
- Detached job `readfold1825b` (pid 1163613, `ttp detach --step none --idle-ok`) waits on that lock itself and then runs
  `bash tt-project/t1825/readfold1825.sh`. Log and rc: tt-project/state/runs/7293/readfold1825b.{log,rc}.
  Wake probe: `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7293/readfold1825b.rc`.
- Notes sent: progress (job ended 01:27 PST) and `DUE fold check: ... rows about 02:55 PST`.
- Next wake: read /home/smarton/fasth3/data/fold-check/read/verdict.txt, b1.txt, dark96-fold.txt. rc 75 or a failed job: run
  `bash tt-project/t1825/readfold1825.sh` again (resumable). Then, unchanged: ROWS note; `ttp note --to sulphur` (at most 1000
  characters, PST time from date, ends with the AI tag); one read-only ssh that no FastH3 render is left on d35u02, then Quad's
  free note `ttp note --reply 6dc2febfbef76978` (task 1792 sends it if its render still runs); remove our folder
  /mnt/raid/smarton/fasth3-t1825fold by the removal rule and close ledger #10175 (or leave it dated 2026-12-20 and say so);
  result.json with `message`, cells fp32-arm and device-fold-arm, no_push; tp-commit --check.
- For a "does not move" verdict, the next candidate from the records (researched this run): the device's bf16 arithmetic inside
  the transformer blocks. Records: device against authors' final latents at 107 frames PCC 0.890 (latent frame 0 0.9997, frame 8
  0.954, frame 31 0.783) with std ratio 0.999, so content drifts with time and no global scale changes; task 1859's bf16 groups
  in the authors' code (Flash, small clip), forward 1 / forward 2 error: time embedders 9.5% / 15.3%, token stream between blocks
  2.1% / 6.0%, attention 1.7% / 5.2%, norms 1.2% / 2.8%, feed-forward 0.7% / 2.3%. One check: the authors' pipeline with the
  transformer in bf16 at 107 frames, seed 44, read on line B1 (one CPU render of about 3.5 to 5 h on 24 threads at nice 19 on
  yyz2-c31u02 or yyz2-d26u08), or a forward-1 compare of the device against the authors' kept forward00.pt (one device job of
  130 to 340 s on a lane plus a CPU read). Matmul HiFi4 on the device is already tried and is not the answer.

## Run 7301 (01:45 to 02:00 PST 12-14): read, rows, verdict: does not move

Luma lines are read on raw clips; the serving host corrects them for users.

- FOLD STATE: the job (pid 1423027) finished with rc 0 at 01:27 PST 12-14, it did not die: state done, 107 frames,
  DONE and FILES.sha256 written; 313 render minutes including the 85-minute pause. The pid was not signalled again.
- Fetch: the detached read of run 7293 waited on the box cpu lock (sulphur task 10993, stream timing); stopped it by its rc
  file and fetched with a plain `ttp copy -- rsync` at nice 19, no box lock (coordinator update of 01:45 PST).
  readfold1825.sh carries that change. All files checked by sha256 on blx04 (in/CHECKED; out-rest REST.sha256 16 of 16).
- ROWS fold check: fp32 arm -0.12 / -0.35 / -0.82 | device-style fold arm -0.12 / -0.23 / -0.70 | verdict by RULE.txt:
  does not move (difference +0.00 / +0.12 / +0.12; rule needs +0.5 at two of three; device latent with the same decode
  +0.82 / +0.58 / +0.70) | next candidate: the device's bf16 arithmetic inside the transformer blocks; one check = forward 1
  on a device against the fold arm's kept forward00.pt (one device job of 130-340 s on a lane plus a CPU read), or the
  authors' pipeline with a bf16 transformer at 107 frames (one CPU render of 3.5-5 h on yyz2-d26u08).
- Beside it: final latents fold arm against fp32 arm PCC 0.9994, relative error 3.67 %, std ratio 1.0000; device against
  authors on record 0.890. Records of both arms differ only in the fold.
- Result file: /home/smarton/fasth3/data/fold-check/RESULT.md; clips and logs under /home/smarton/fasth3/data/fold-check/read/.
- Notes sent: FOLD STATE, DUE fold check, ROWS fold check; to sulphur 40e862d988f5f7c8 (905 characters).
- Quad's free note for yyz2-d35u02: not sent by this task. Task 1792's render (pid 1432159) still ran there at 01:57 PST,
  so task 1792 sends it (coordinator update).
- Left: our folder /mnt/raid/smarton/fasth3-t1825fold on yyz2-d35u02 is not removed. The box cpu lock was held exclusively
  by sulphur task 10993 (to 02:45 PST at the latest), so no change on the box now. Ledger #10175 stays dated 2026-12-20;
  a follow-up chore removes the folder and closes the entry. Everything of it is on blx04, sha256 checked.
- Host yyz2-d35u02 1-minute load: 8.68 at 01:28 PST, 13.58 at 01:48 PST, 21.46 at 01:57 PST.
