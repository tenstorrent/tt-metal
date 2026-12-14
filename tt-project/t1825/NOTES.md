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
