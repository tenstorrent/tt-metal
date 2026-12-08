# Task 1437 state (Mystic CPU reference at 4 s beside the device clip). Written 09:35 PST 12-07; last change 05:40 PST 12-08, run 5608: TASK FINISHED (read the last section first). Times PST.

## Rule (both written before any clip existed; noted by run 5201)
- RULE.txt sha256 f91b1dce96c6241b44d0cc767fa34bdbb5758456bdd7836cef4968a594b8ebc5
- RULE-ADDENDUM.txt sha256 d329f95478c3fa079804f467d9773e0f7e4d367c0979833ad16efe5a2def1c30 (held-frame share: a row only)

## Request (one for all three clips): hedgehog ex4 start picture alone, 4 s, 107 frames, 1344x768, seed 44,
one pass of 8 forwards, video shift 12, audio shift 3, weights v1tm025 (ErosMax v1t + Mystic at 0.25).
Sampler: EULER on all three (reference `--one-pass 8 --sampler euler`; device twins "euler (no sampler key)").
Sulphur's answer (note 8cb6934414fbe41c): Mystic is served with Euler on web, /v1 and streams. No arm is named
'as served' without its sampler.

## Reference render, cell ref-s44: DONE 21:09 PST 12-07, measured 05:24 PST 12-08, box folder removed (see Run 5608); the lines below are the history
- Box yyz2-d26u02 (machine change 7800), folder /home/smarton/fasth3-ref1437, authors' code (ComfyUI), float32,
  26 threads on cores 6-31, start noise of the device twins (291b63a011ae4d3c / 52374fc7a3026b0c), one forward a piece.
- Started 06:50. Forwards 1-3 kept (4,165.6 / 4,167.6 / 4,215.1 s; pieces 4,216 / 4,181 / 4,227 s), forward 3 ended 10:21.
  Estimate: forward 8 ends about 16:15, clip on blx04 about 16:45; conservative 18:00.
- Look: `bash tt-project/t1437/bfstat1437.sh`; wait probe: `bash tt-project/t1437/probe1437.sh render`.
- Run 5280 (11:22): Mystic is low priority (user msg 3815), not dropped: the render runs on, no new device job;
  at its end the rows are posted in one run and the box folder removed. Render alive (forward 4 since 10:21),
  watcher alive (saw the box 11:16). `probe1437.sh final` reads the watcher's copy of the per-forward rows and
  ends the wait on FINAL, WAKE, a gone watcher, a box unseen for 100 min or no new row for 125 min.
- Run 5347 (16:02, standard wake): the box guard stopped the render driver at 15:00:32 (results.txt on the box:
  `YIELD: a process that is not ours (1040064 ... /opt/tt-device-broker/validator/current/build/tools/scaleout/
  run_cluster_validation ...) looks like a serving worker; render driver 2259317 stopped, state kept per forward`).
  Forwards 1-6 are on the box (p2-fwd-0..5; forward 6 ended 13:51, pieces 4,205 / 4,198 / 4,217 s); forward 7 was
  65 s from its end and is lost. No reboot (up 5 days). At 16:01 the validator was gone (the box's tt-device-broker
  server restarted 15:27), load 2, no serving worker, only our guard 2259320 alive; the machine list names the box.
- Why nobody woke: watch1437.sh line 40 and probe1437.sh line 33 grep ` (RATE|DONE|FAILED|YIELD) `, the row reads
  `YIELD:` (a colon, no space), so the watcher never wrote WAKE; the probe's 125-minute stall line ended the wait.
- Run 5350 (16:15, deep): what the guard caught was not a serving worker. tt-buddy tasks 4445 and 4453 installed a
  tt-device-mcp broker on the box (14:59 and 15:27); the broker's fabric check (run_cluster_validation, over 6 GB,
  about 72 s) is what ran at 15:00. The box is now in tt-buddy's free list with `device_jobs: true, broker: true`,
  and it is the fallback device box of FastH3 task 1452. A device job or another fabric check there stops the render
  again within 30 s (the guard is unchanged, pid 2259320, HARD=1): that is meant, the loss is at most one forward.
- Fixed: watch1437.sh and probe1437.sh match FAILED and YIELD with or without the colon and count only rows at or
  after state/since (ISO time of the driver's last restart; written before a restart); the probe's stall clock starts
  there too. The watcher also wakes when the driver is gone at two looks with no DONE row.
- Restart at 16:15:24 (00:15:24Z): pre-start look clean (no process over 6 GB or with a chip open, broker queue
  empty, Quad's row `yes: no Quad run`, occupancy free). Started the driver alone, not bfstart1437.sh, which would
  run the fetch again and could leave a FAILED row: `cd /home/smarton/fasth3-ref1437 && rm -f job/stop &&
  BF1437_SMOKE=0 setsid nohup bash code/bf1437.sh >> job/driver.out 2>&1 < /dev/null &`. Driver 2850993; run.log:
  forwards 1-6 replayed from disk, forward 7 computing since 16:15:33. Quad and tt-buddy were told (notes
  464b458dd28eaa87, e633bab9c1568f46).
- Estimate, not a measurement: forward 7 ends about 17:26, forward 8 about 18:36, then the decode (time not known,
  no CPU decode of this clip is on record), the clip on blx04 and measured about 19:10; conservative 20:00.
- Run 5386 (17:54, deep): forward 7 ended 17:31 (4,560 s; the box also ran scoring), forward 8 was 19 minutes in when
  the guard stopped the driver at 17:50:50: FastH3's own VBench scoring (fasth3-score's Beanfield route of task 1461,
  /mnt/raid/smarton/fasth3-score/..., over 6 GB a process) read as a serving worker. The box is the route's first
  scoring host now, so every scoring list would stop the render. Guard changed (guard1437.sh, on the box too): a
  process under /mnt/raid/smarton/fasth3-score/ that only holds memory is ours; one with a chip open still stops the
  render, as does any other process over 6 GB. Old guard 2259320 stopped by its pid, new guard 3317244.
- Pre-start look 17:56: no serving worker, no chip open, no docker, Quad's row `free` (1 min old), occupancy free, the
  list names the box; only our scoring (tasks 1460/1461) and a checks process. Restart 17:56:56 (01:56:56Z): driver
  3318288, forwards 1-7 replayed from disk, forward 8 computing. state/since = 2026-12-08T01:56:48Z; the old WAKE
  is kept as state/WAKE.5386-yield2. Watcher: job watch1437b of run 5386 (probe1437.sh WRUN=5386).
- Estimate, not a measurement: forward 8 ends about 19:10-19:20 (4,200-4,700 s; scoring shares the box), then decode
  (time not known), encode, copy and rows: FINAL about 19:50, conservative 20:45.
- Run 5391 (18:25, the coordinator's update of 18:20 on the guard): the render did NOT stop again. Box read 18:25:
  guard 3317244 and driver 3318288 alive since 17:56:52 / 17:56:55, no YIELD row after 17:50, no job/guard.hit, the
  guard file on the box is this folder's (sha256 2645297402d0...). The scoring route ran beside it after the restart
  (its runs/ folder on the box changed 18:05:54) with no stop. Pattern check of the guard's case line: a scoring
  process by its command path /mnt/raid/smarton/fasth3-score/ holding memory is left out; the same path with a chip
  open, the broker validator, an ltx_server worker and `python /mnt/raid/...` (path not first) all stop the render.
  At 18:25: no process over 6 GB but our render (87 GB), no chip open, no docker, no scoring. Guard not changed.
  The folder stays /home/smarton/fasth3-ref1437 (root disk, 92 G, 450 G free): set up 06:50 by the spec's rule; the
  update names /mnt/raid/smarton. Not moved under a running render; at any restart: move it to
  /mnt/raid/smarton/fasth3-ref1437 with a symlink at the old path first. Probe `final` rc 1, watcher 16709 alive.
- If it yields again (state/WAKE names the row): read which process it was; if the box now carries device jobs, move
  the kept forwards (ref/mystic-s44 on the box, 371 M) to yyz2-c28u08 once task 1438's render has left it, set up
  there with bfrun1437.sh / bffetch1437.sh (12 min), and finish there.

## Device twins on blx04, cells dev-S-s44 and dev-O-s44: RENDERED, EXPORTED, READ BY EYE, ROWS POSTED (09:32)
- dev-S-s44: label mys, job 563, Euler, serving's base matmul (AGMM balanced, FF_UP lofi, SDPA lofi, QKV hifi2).
- dev-O-s44: label mysacc, job 582, Euler, serving's accurate matmul (AGMM accurate, FF_UP / SDPA / QKV hifi2).
- Tree f0920c13c067, build e73131f2687c. Their TT_DIT_CACHE_DIR was data/t1418/dit_cache: read only, nothing written.
- Files: /home/smarton/fasth3/private/mystic-ref/ (ROWS.txt, clips/, diff/, crops/, rows/, FILES.txt).
- Notes posted: `ROWS mystic-ref twin default`, `ROWS mystic-ref twin accurate-matmul`. Read: the twins look alike
  at 4x; O's thin lines +6-7 % (eyes 1.27 | 1.35, quills 0.89 | 0.94); no flash, no wall repaint at 4 s on seed 44.

## Scripts (only STATE.md and probe1437.sh are tracked; the rest is on disk in this folder)
- post1437.sh (export, rows, crops, diff videos, table), table1437.py (fixed in run 5246: reads rows/<clip>.<tool>.txt;
  adds the largest whole-frame change rows), crops1437.py (importable), so1437.py (S | O | difference sheets),
  tag1437.py (start picture | clips for any window), pair1437.py, bfenc1437.sh (encode on the box).
- watch1437.sh: run 5246's copy was stopped (`ttp detach --stop`), the fixed one STARTED 16:17 by run 5350
  (job watch1437b: `ttp detach --check tt-project/state/runs/5350/watch1437b.rc`; probe1437.sh names the run as
  WRUN; its 110-minute `ttp obligation` call had the wrong argument order since 09:33 and is fixed; state in
  /home/smarton/fasth3/data/t1437/state). It looks at the box every 5 minutes; at DONE it encodes there, copies the
  clip to data/t1437/ref/mystic-s44/, runs post1437.sh and writes state/FINAL; state/WAKE on FAILED, YIELD, a gone
  driver or no ssh for 90 minutes.

## Left: NOTHING (finished by run 5608; the list below is history)
1. When FINAL is there: read the crops and diff videos of the three clips by eye, then the rows (pair.json too),
   post `ROWS mystic-ref` with the verdict by RULE.txt (L1, L2; L3 a row only) naming hardware, seed, frames, size
   and what is not known; reconcile forwards x seconds + decode; the model-card lines (CARD.txt).
2. Clean the box (the undo command of machine change 7800: the folder is /mnt/raid/smarton/fasth3-ref1437 since run
   5407, with a symlink at /home/smarton/fasth3-ref1437 and a log beside it), close 7800, `ttp obligation receipt o569`.

## Run 5404 (standard wake, 19:14-19:25 PST 12-07): third stop in forward 8, nothing restarted
- 19:12:01 PST the guard stopped driver 3318288 at once: process 3492505, the broker's own
  `run_cluster_validation --cabling-descriptor-path ...` (the box's tt-device-broker server was restarted: its pid is
  now 3489544). Forward 8 had started 17:56 PST and needs about 4,560 s, so it was about a minute from its end.
- Read on the box at 19:15 PST: forwards kept 7 (newest p2-x0-6, p2-fwd-6.json), no p2-fwd-7; the validator is gone,
  no ltx_server worker, no process of the render; other python at nice 19 is tt-project's checks-env (about 1 G each).
  The watcher 16709 ended after writing state/WAKE. Stops so far in forward 8: 17:50 (our own scoring), 19:12 (validator).
- For the deep run that follows: the spec says leave at once only for a warmed serving worker, and for a Quad tray
  test "at the next saved forward". A seconds-long broker validation at a broker restart is neither; with one forward
  left, "the next saved forward" is the end. Decide whether the guard treats the validator as leave-after-the-forward
  (write job/stop) and keeps the at-once stop for a serving worker or a chip opened by anything but the broker; then
  restart from forward 7 (move the folder under /mnt/raid/smarton with a symlink first, as noted above), start a
  watcher, wait about 80 minutes.

## Run 5407 (deep wake, 19:16-19:35 PST 12-07): guard changed, folder moved, forward 8 restarted 19:21 PST
- Decision: the box broker's fabric check (`/opt/tt-device-broker/validator/*/run_cluster_validation`, matched by its
  full path) is no serving worker and no tray test. guard1437.sh now only holds the driver from starting a new piece
  while it runs (job/stop marked `[guard-validator]`, withdrawn when the check is gone for 60 s). Anything else over
  6 GB or with a chip open still stops the driver at once; our scoring stays left out. Simulated on blx04 in a temp
  folder: validator -> driver kept, stop written and withdrawn; an ltx_server worker -> driver stopped, YIELD row.
- Box look 19:16 PST: no process over 6 GB, no chip open, no docker, Quad's row `free` (4 min old), occupancy free,
  the machine list names the box.
- bfmove1437.sh (new; run detached on the box, log /mnt/raid/smarton/fasth3-ref1437.move.log): stopped the old guard
  3317244 by its pid, copied the folder to /mnt/raid/smarton/fasth3-ref1437 (49 s; 65,022 files, names and sizes
  equal, ref/ compared byte for byte), left a symlink at /home/smarton/fasth3-ref1437, did the pre-start look, started
  guard 3837227 and driver 3837300. run.log: forwards 1-7 replayed from disk, forward 8 computing since 19:21:00 PST.
  Machine change 7800 edited (new folder, new undo command). state/since = 2026-12-08T03:19:56Z; the old WAKE is
  state/WAKE.5404-yield3.
- Watcher: job watch1437b of run 5407 (probe1437.sh WRUN=5407), alive 19:23 PST.
- Estimate, not a measurement: forward 8 ends about 20:31-20:38 PST (4,200-4,600 s), then the decode (time not
  known), encode, copy and rows: FINAL about 21:05, conservative 21:45 PST.
- If the wake reads WAKE with a YIELD again: read the row; if the box is free (bfcheck1437.sh, Quad's row), write
  state/since (`date -u +%FT%TZ`), move state/WAKE aside, run on the box
  `setsid nohup bash /home/smarton/fasth3-ref1437/code/bfmove1437.sh > /dev/null 2>&1 < /dev/null &` (safe to run
  twice: it skips the move, does the look, starts guard and driver; its log's last line starts MOVE-), then start the
  watcher again as job watch1437b and set WRUN in probe1437.sh to that run.

## Run 5462 (deep wake, 21:25-21:45 PST 12-07): no route to the box since 20:13 PST; the watcher now rides it out
- Why woken: the probe's stall rule (no new row for 125 minutes). The cause is the route, not the render: `ssh yyz2-d26u02`
  ends "connect to host 127.0.0.1 port 2254: Connection refused"; no loopback forward to any Beanfield box listens on
  blx04 (`ss -ltn`: only 2202); `fasth3-score-bean up`: both scoring hosts do not answer. The watcher's last look that
  worked: 20:13 PST (forward 8 computing, forwards kept 7). No route, key or tunnel is built or repaired by us.
- Not known: whether forward 8 ended (due about 20:31-20:38 PST, estimate), whether the decode ran, whether the box's
  broker reset or cycled the host (its power-cycle step is armed since about 19:23 PST; tt-buddy's notes d3ac5abd398affbd
  and 1495d8c4e9ec1d9c). tt-buddy was asked (note 2112fe0196c16a2c): how a host-CPU job is made known to its broker,
  and whether the host was cycled since 19:21 PST.
- watch1437.sh changed (old job of run 5407 stopped with `ttp detach --stop`; new job watch1437b of run 5462):
  no answer from the box is no WAKE any more until 14 hours without it (state/route.down holds the last time it was
  seen); when the box answers again it notes the route's return with the box's boot time; if the driver is gone with
  no DONE, FAILED or YIELD row and the box booted after state/since, it runs bfmove1437.sh ONCE (state/auto.restart),
  writes state/since and a note, and watches on; a second gone driver wakes as before. Its own cap is 24 h from 21:28.
- probe1437.sh final (WRUN=5462): exit 1 with one fixed line while state/route.down is there or the box was not seen
  for 25 minutes; exit 1 while a DONE row waits for the watcher's encode, copy and rows; else as before (FINAL, WAKE,
  watcher gone, no new row for 125 minutes while the box is seen).
- Left: unchanged (section Left). If WAKE says the host was restarted and the render did not start: read
  /mnt/raid/smarton/fasth3-ref1437.move.log's last line on the box, then the steps at the end of Run 5407.

## Run 5471 (standard wake, 21:44-21:52 PST 12-07): blx04 rebooted about 21:37 PST and killed the watcher; restarted
- Why woken: the probe read "the watcher is gone without FINAL or WAKE". Cause: blx04 itself rebooted (uptime 8 min at
  21:45 PST), which killed job watch1437b of run 5462. Nothing of the task was lost: state under
  /home/smarton/fasth3/data/t1437/state is whole (route.down, since, results.txt of 20:13 PST).
- The route is still down: `ssh yyz2-d26u02 true` at 21:45 PST ends "connect to host 127.0.0.1 port 2254: Connection
  refused". Forward 8, the decode and a possible host cycle on the box stay unread. No route built or repaired.
- Watcher: job watch1437b of run 5471, started 21:45 PST with `ttp detach --resumable` (the daemon starts it again after
  a reboot of blx04, no model run); probe1437.sh WRUN=5471. Its 24 h cap now counts from 21:45 PST; the 14 h no-route
  WAKE still counts from state/route.down (20:13 PST).
- Left: unchanged (section Left).

## Run 5608 (deep wake, 05:25-05:45 PST 12-08): rows and verdict posted, box cleaned, task finished
- Why woken: the watcher wrote FINAL at 05:24 PST (route to the box back; reference clip copied, post1437.sh ran:
  "clips ref-s44 dev-S-s44 dev-O-s44; failures 0"). Table: /home/smarton/fasth3/private/mystic-ref/ROWS.txt.
- Reference: forward 8 ended 20:37 PST 12-07, decode 1,870 s, render ended on its own 21:09 PST; 8 forwards 34,290 s
  (4,286 s each). The host was not cycled (uptime 6 days 9:41 at 05:28 PST 12-08).
- Read by eye (views in /home/smarton/fasth3/data/t1437/look: eyes-f*.png, quill-f*.png, md-sign.png, md-leaves.png,
  d86.png, f86.png; the 4x crops and diff videos under private/mystic-ref): the crops agree with the rows. Device S has
  softer eyelid lines and slightly smeared quills at frames 8, 24, 96; device O looks like the reference. The mean
  frame-difference windows are brightest on S at the sign text and leaf outlines. Frame 86 (largest whole-frame change
  in all three) is a motion beat the reference has too. No darkening after frame 0, kept_min 0.86 in all three.
- Verdict by RULE.txt, posted as notes ROWS mystic-ref 1/3-3/3: device S (as served) is NOT as crisp and steady as
  the float32 reference. L1: eyes 94.1 %, quills 94.8 % of the reference (pass at 97 %): MISS. L2: sign text +20.5 %,
  leaves +28.0 % (miss above +3 %): MISS. Device O: 100.4 % / 100.3 % (all of the crispness back) and +15.4 % / +16.0 %
  (a quarter to under a half of the extra flicker; still a miss by the rule). L3 a row only. Cost of O at 4 s: 0.71 s
  against 0.60 s a steady forward. Not known: other seeds, 10 s, other sizes, which of the three settings carries it.
- Box: the leftover guard 3837227 stopped by its process group, /mnt/raid/smarton/fasth3-ref1437, its .move.log and
  the symlink /home/smarton/fasth3-ref1437 removed and checked gone; machine change 7800 closed. Before that the
  render's state was copied to /home/smarton/fasth3/data/t1437/ref/mystic-s44 (558 MB: 107 lossless frames, per-forward
  latents p2-fwd-*.npy, x0 and x-in files, noise, run.log; the .pt files left out) and box-logs/ (208 K). That folder
  is under machine change 7807 on blx04, which ends 06:56 PST 12-10: copy what a later task needs before then.
- tt-buddy: notes 13bc4682d09b5368 (the question: how a long host-CPU job is made known to its broker), then
  ae3323a8dc7200c9 and a6ad47533113e40b, which correct facts of the first that this run wrote from memory (start 06:50
  PST; not in Quad's file; the fabric check caused the stops of 15:00 and 19:12 PST, our own scoring the one of 17:50).
- Obligation o569: receipt filed. No device job, no notify, no tree change in this run. The old-Eros note to sulphur
  was not sent (old Eros is dropped, user msg 3805).
