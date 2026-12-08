# Task 1469: the LightX2V reference once at video shift 12 (held pose beside the shift 6 run of task 1438)

Cells: rule (done), host, render, rows, look, cleanup. No device job, nothing lands (`no_push`).

## State (run 5614, 2026-12-08 05:55 PST)

- **rule: done** (run 5448). Addendum appended to `/home/smarton/fasth3/private/pulse/held-ref/SETTINGS.txt` at
  20:40 PST 12-07, before anything of the shift 12 render was staged (new file 7,711 bytes, sha256 24a51175...1542;
  its first 3,704 bytes are task 1438's file unchanged). The line: hold gone at shift 12 = held 2 % or less in W and
  in M, both rows readable (mean step 0.3 grey levels or more), and the fur-window sheets and the difference video
  under the colour video show no held frames either; still there = 5 % or more in W or M; between = not decided
  (reported as less or more than at shift 6, never as gone); numbers and look disagree = first-pass miss.
- **host: yyz2-d26u02** (the second choice). The first choice, yyz2-d30u08, is held by Quad: its row read
  `busy #15302 run.sh` 05:37 to 06:27 PST 12-08 and `ttp machines activity` named Quad's task #15302 earlier, while
  tt-buddy's file gives it `free False, blockers ['quad']`. d26u02 at 05:46 PST 12-08: Quad's row
  `free, no Quad run; Quad keeps its own runs off (hold), open`; tt-buddy's file `free True, blockers [],
  idle: no soak, no tray test, no H3 worker`; task 1437's render ended; occupancy "free - may run"; lock shared with
  task 1487's scoring; the change ledger holds only Quad's entries #5837 and #5963 (their undo is never run).
  Box facts: bh-glx-803-d26u02, EPYC 9354P, 64 threads, about 479 GB available, `/mnt/raid` 20,741 GB free,
  weka cores 1 and 2 (outside 4-31).
- **d26u02 is a shared host since 12-08**: the harness's `ttp checks` spill (pytest under
  `/mnt/raid/smarton/tmp/ttp-check.*`), our scoring (`/mnt/raid/smarton/fasth3-score`), FastH3's device tree
  `fasth3-dev1452` and a `tt-device-broker.service` (device jobs go through it). The old look read the harness's
  pytest as a tray test sign and would have refused the box and stopped the render. Run 5614 rewrote
  `bean/busy1469.sh` and `bean/watchdog1469.sh` for that (Decisions) and tested every path with a stand-in process.
- `bean/facts1469.sh` (new) replaces the facts read that killscan flagged; all bean scripts pass `bash -n` and
  `ttp killscan`. `BOXES=<box>` picks the boxes the chain may take.
- Nothing was run on blx04's CPUs in the render's place. `post1469.sh` and `rows1469.py` have never run: they first
  run on the real clip (through the watcher); a failure shows as the post's rc in its note.

## What is in this folder

- `bean/job1469.sh`: the job on the box. Task 1438's job with `--lx-shift 12`, nice 19 on set-up and render, idle I/O,
  refuses over 28 threads, safetensors-only check after the download. Runner `tt-project/t1438/ref1438.py` unchanged
  (it records `"video_shift"` in record.json and the sigmas in run.log: 0.972973, 0.923077, 0.8 at shift 12).
- `bean/stage1469.sh ALIAS`: stages small files; noise and text conditioning are task 1438's own files
  (`/home/smarton/fasth3/data/t1438/noise-s44`, `ref-s44/text-state.pt`), so the request is the same.
- `bean/busy1469.sh`: read-only look at a box (quad soak, other FastH3 render, tray test sign, process not ours; info
  lines for our scoring and the broker's validator).
- `bean/go1469.sh`: the chain on blx04 (pick a box, note to Quad, change record, stage, start, guard, watch).
- `bean/watch1469.sh`, `post1469.sh`, `rows1469.py`: watcher, the rows on blx04 (through fasth3-cpu), side rows.
  Output folder `/home/smarton/fasth3/private/pulse/held-ref-shift12` (never `held-ref`: that is the shift 6 run's).
- `bean/watchdog1469.sh`: on the box, started by the job: stops the render at once on Quad's soak or on a process
  that is not ours twice 30 s apart, asks it to leave at the next saved forward on a tray test sign (the guard on
  blx04 needs the ssh route; this one does not).
- `post1469.sh` writes into the output folder: `ROWS.txt`, `first-pass.txt`, `BESIDE.txt` (shift 12 table, task 1438's
  shift 6 table, and the shift 6 clip measured again in the same run as a control), sheets with shift 12, shift 6 and
  twin rows, `diff-*.mp4` and `stack-*.mp4` (difference under colour), `pair-shift6.mp4`, `pair-twin.mp4`, one raw
  x264 export per clip (`clip-ref12.mp4`, `clip-ref6.mp4`, `clip-twin.mp4`) and `SIDE.txt` (rows1469.py: detail and
  luma at frames 0, 8, 24, 120, bands, sign-text, leaves and fur flicker).
- `probe-start.sh`: model-free start wait (route up, Quad's row free, made with the box answering and with 2.5 h
  left, lock free, no soak; d26u02 only after task 1437's FINAL; passes anyway at `LATE`, 05:30 PST 12-08, so a model
  run decides; reason of each read in `/home/smarton/fasth3/data/t1469/probe-start.state`).
- `probe1469.sh clip|all [CAP] [RATE_BY]`: the render wait (chain `go1469d`, run folder from `chain.run`, box from
  `go.state`).
- Chain exit codes: 5 change record, staging or start failed; 6 a box Quad's row gives us was refused 5 times (or the
  resume box is not free); 7 no box in 3 h; 1 the render died; 2 left or stopped (then launch again with `RESUME=1`:
  it re-checks the box and starts job `bean1469rN` from the saved forwards).

## Decisions

- A start on a box needs: Quad's row starts with "free" and its column 6 does not say "did not answer ssh"; its
  `until` column open or at least 2.5 h ahead; `ttp occupancy BOX --step test` rc 0; `ttp lock --probe`; the look has
  no blocking line; 220 GB available; the weka cores are not in 4-31.
- Guard while it renders (run 5614): Quad's row not free, a Quad soak or a serving worker (`ltx_server.worker`) on
  the box = stop at once (state is kept per forward); `until` less than 90 min ahead = leave at the next saved
  forward, 10 min = stop at once; tray test sign = leave at the next saved forward; a process not ours (the same pid
  at two looks 30 s apart) = stop at once. A device job under the box's broker (any descendant of
  `tt_device_mcp.server`) = the on-box watchdog pauses the render (SIGSTOP on its own pid) and lets it go on after two
  looks in a row without one; paused 40 min on end = stop (frees the memory). The harness's checks and builds, our
  scoring and the broker's validator only inform (`info:` lines). A stop sends SIGTERM then SIGCONT, so a paused
  render ends too. The status read's `dog:` line counts the pauses.
- The render lasts about 4.3 h (78 min a forward; clip after about 5.6 h with set-up, x0 decodes after that).
  Obligation o569 is due 12:00 PST 12-08.

## Exact next step

1. The chain is launched by run 5614 (see the line "chain:" below once it is; if it is missing, launch it after
   re-reading Quad's row and tt-buddy's file):
   `tt-project/harness/bin/ttp detach --resumable --step none --idle-ok "waits on a Beanfield box and on its render" go1469d -- env BOXES=yyz2-d26u02 bash /home/smarton/fasth3/tt-metal/tt-project/t1469/bean/go1469.sh`
2. Wake on `bash tt-project/t1469/probe1469.sh clip` (project root). Then read `/home/smarton/fasth3/data/t1469/`
   (`go.state`, `watch-yyz2-d26u02.last`, `STOPPED`, `CLIP-POSTED`) and the chain's log in its run folder
   (`chain.run` names it).
   - CLIP-POSTED: the rows ran through `post1469.sh` (`fasth3-cpu`); open the crops and the difference video under
     the colour video in `/home/smarton/fasth3/private/pulse/held-ref-shift12` before quoting a number; post
     ROWS held-pose shift12 (at most 3 parts, each under 1,100 characters); model card beside what we run; `du -sh`.
   - stopped or left (rc 2) or died (rc 1): the forwards saved so far are kept on the box; relaunch with
     `RESUME=1` in the env once the box reads free again (same checks), or hand off waiting on the box.
3. Cleanup when the rows are in: `ssh yyz2-d26u02 rm -rf /mnt/raid/smarton/fasth3-t1469` (the literal path),
   `ttp machines change close <id>` (the id is in `change-yyz2-d26u02.txt`), one note to Quad at the end.
4. If the hold goes: follow-up for one device clip at shift 12 (nothing is rendered on a device here).

chain: launched 05:51 PST 12-08 by run 5614 as detached job `go1469d` (log and rc in
`tt-project/state/runs/5614/`, named by `/home/smarton/fasth3/data/t1469/chain.run`). Box yyz2-d26u02; note to Quad
queued 05:51 PST (rc 0); machine change #8184 (`ttp machines change close 8184` after the cleanup); 54 files staged
(commit 1dd2f342aba5); render job `bean1469` started 05:51 PST on the box (venv built 05:52 PST, weights fetching),
log `/mnt/raid/smarton/fasth3-t1469/detach/bean1469.log`. The probe reads "waits on the reference render ..." rc 1.
Likely clip about 11:30 PST (5.6 h on an idle box), later beside load or a pause.

## Run 5672, 12-08 07:35 PST: the render stopped on a false alarm, restarted from forward 1

- 07:21 PST forward 1 of 4 was saved (84.18 min beside the box's other work). 07:26 PST the render left (job rc 75,
  chain rc 2): the box look read a `tray test sign`, pid 2463288, 0 % cpu, user smarton. It was the wrapper of the
  harness's own `ttp detach --remote` (a spilled check with pytest in its arguments; the wrapper is setsid'd, parent
  init, cwd home, so none of the look's "our other CPU work" marks matched).
- Fixes, commit 3947259a741d: `bean/busy1469.sh` reads that wrapper (user smarton, reads `/proc/$$/stat`) and what
  runs below it as `info: the user's other CPU work`, unless it names tt-smi, burnin or stress-ng (tested on blx04
  with two stand-ins: pytest gives the info line, tt-smi still the tray test sign); `bean/go1469.sh` check_box probes
  the box's lock with `--probe --shared` (tasks' scoring and checks hold it shared nearly all the time; the exclusive
  probe read busy). The fixed look is on the box (`bin/busy1469.sh`, sha256 82cb5bdae89cabbc...).
- 07:32 PST relaunched with `RESUME=1`: chain `go1469d` in run 5672 (`chain.run` names it), box job `bean1469r0`,
  run.log line 52 `forward 1: read back from forward00.pt`, forward 2 running. 3 forwards at about 84 min each plus
  the decode: clip about 12:30 PST, the rows after each forward about 75 min later; later if a broker job pauses it.
- Step 1 (rule) is done: the addendum of 12-07 20:40 PST is in `/home/smarton/fasth3/private/pulse/held-ref/SETTINGS.txt`
  from line 37.
- Next step: `bash tt-project/t1469/probe1469.sh clip` passes when `CLIP-POSTED` exists or the chain ended. Then read
  `/home/smarton/fasth3/data/t1469/` (CLIP-POSTED, STOPPED, go.state) and `tt-project/state/runs/5672/go1469d.log`.
  With CLIP-POSTED: open the fur-window sheets and the difference video under the colour video in
  `/home/smarton/fasth3/private/pulse/held-ref-shift12`, then post ROWS held-pose shift12, the model card beside what
  we run, `du -sh`, the cleanup (box folder by its literal path, change entry 8184, the note to Quad). Chain rc 2 or 1
  again: read why in the chain log first, then relaunch with `RESUME=1` (the forwards saved are kept).

## Run 5706, 12-08 08:35 PST: the watcher never read the box; fixed, chain restarted as go1469e

- Woken by the probe ("the watcher has not read yyz2-d26u02 for 61 min"). The render was fine: forward 1 saved
  (84.18 min), forward 2 at block 28 of 50 at 16:31:58 UTC. Box job bean1469r0 (pid 3722861 on the box, cores 4-31)
  was not touched.
- Cause: the watcher's ssh read ended with `[ -e $T/LEAVE ] && echo ...`, so it returned 1 whenever no LEAVE file
  existed and the loop skipped every read. It had read the box only during the false-alarm leave of run 5672.
  Fix in `bean/watch1469.sh`: the read ends with `true`. Also new there: one obligation record per 100 min from the
  block line (a forward now takes over 2 h, see pace).
- The ssh route (Mac bridge, 127.0.0.1:2254) was down for a few minutes near 16:30 UTC. `probe1469.sh` now wakes a
  reader for a silent watcher only when the route has been up for 15 min and the last read is over 25 min old.
- `ttp detach` takes a job name once a run: the chain runs as **go1469e** (run folder 5706, in
  `/home/smarton/fasth3/data/t1469/chain.run`; the name in `chain.name`, which the probe reads). The old chains were
  ended with `ttp detach --stop go1469d`.
- Pace: 101 s a block in forward 1, about 165 s a block since forward 2's block 20. At 16:33 UTC the box had load 39
  on 32 cores: our render (2096 % CPU) and five other nice-19 python processes of user smarton at about 145 % each
  (not this task's; left alone). At this pace: forward 2 ends about 17:32 UTC, forward 3 about 19:50, forward 4 about
  22:07, the clip is measured on blx04 about 22:50 UTC (17:50 EST); about 21:00 UTC if the other jobs end.
- Coordinator's question of 08:30 PST: nothing of this task is or was on yyz2-d30u08 (go.state, the change ledger,
  the state section above).
- Wait: `bash tt-project/t1469/probe1469.sh clip 1796774400` (cap 2026-12-09 00:00 UTC). Next step unchanged: the
  section "Exact next step" from CLIP-POSTED on.

## Run 5865, 12-08 18:10 EST: the rows and the look are in; the hold is still there at shift 12

- **Verdict (rule of 12-07, written before the render): still there.** Held steps W / M: reference at shift 12
  9.8 % / 9.1 % (mean step 1.39 / 3.47); reference at shift 6 (task 1438, re-measured here, equal) 8.5 % / 9.8 %;
  device twin (shift 6) 6.1 % / 11.6 %. M held frames by t mod 4: [0, 1, 0, 14] (shift 6: [0, 1, 0, 15]). 9 of the
  twin's 10 W held frames and 14 of its 19 M held frames are also held at shift 12.
- **Per forward** (the box's own measure of each x0 decode, same tool; `ROWS-box.txt`): shift 12 W 1.8, 4.9, 5.5,
  9.8 %, M 1.8, 6.7, 6.1, 9.1 %; shift 6 W 1.8, 5.5, 6.1, 8.5 %, M 1.8, 6.1, 8.5, 9.8 %. Enters at forward 2 at both.
  x0 after forward 4 equals the final latents bit for bit (x0-f4.yuv is ref.yuv).
- **Look (done, agrees with the numbers):** `sheet-63-75.jpg`: frames 63, 67, 71 at shift 12 have steps 0.7, 1.3,
  1.4 between steps of 7 to 19 (shift 6: 1.1, 1.3, 1.5; twin 0.9, 1.1, 1.5); `difftile-ref-63-75.jpg` has dark
  whole-frame tiles at the held frames; frames 66-69 of `pair-shift6.mp4` (shift 12 left, shift 6 right, colour
  above, difference x8 below; tile in `/home/smarton/fasth3/data/t1469/look/pair-shift6-f66-69.jpg`): frame 67 dark
  in both, 66, 68, 69 bright.
- **Side rows** (`SIDE.txt`, raw x264 export against the start picture, frames 0, 8, 24, 120): shift 12 adds less
  grain than shift 6 (hair scale 1.17 against 1.44 at frame 120, fur window 2.72 against 4.11) and flickers a little
  less (sign text 0.14 against 0.17, leaves 0.11 against 0.15); luma offset whole frame -2.6 against -2.1 at 120.
- **Posted:** ROWS held-pose shift12 parts 1/3 and 2/3 as notes (texts in `/home/smarton/fasth3/data/t1469/notes/`).
- **The box (message id 4245, 18:06 EST):** yyz2-d26u02 is withdrawn for a customer; the harness refuses every ssh
  of a run to it. The render had ended at 17:39 EST. The chain's watcher (go1469e, started before) copies ref-s44 to
  `/home/smarton/fasth3/data/t1469/ref-fetch`; I start nothing on the box. The folder's removal and the close of
  change 8184 go to the coordinator's clean-up task. Not in the copy (the watcher never fetched them, nothing in the
  rows uses them): authors-export.mp4 (835,267 bytes), final-audio-latents.pt (76,413 bytes), text-state.pt and the
  noise files (those came from blx04).
- **No device follow-up:** step 5 names one only if the hold goes; it does not.

## Run 5865, 12-08 18:40 EST: the copy is checked, the task is off yyz2-d26u02, the rows are complete

- The chain go1469e ended rc 0 at 18:31 EST ("phase all done (post rc 0)"); no fetch try failed.
- `bash tt-project/t1469/off1469.sh` (output: `/home/smarton/fasth3/data/t1469/OFF-CHECK.txt`): every check holds. Sizes of
  18 files against the box's listing, sha256 of the 5 raw frame files against the box's own `yuv.sha256`, the 175 PNG
  frames gave ref.yuv byte for byte, and the rows after each forward measured on blx04 equal the box's.
- Rows after each forward on blx04 (ROWS.txt): W 1.8, 4.9, 5.5, 9.8 %; M 1.8, 6.7, 6.1, 9.1 %. Of the finished
  reference's 16 W held frames 3, 7, 9, 16 are held after forwards 1-4; of its 15 M held frames 1, 10, 10, 15.
  Looked at `sheet-forwards-63-75.jpg`: after forward 1 the frames are soft and every step is small (1.3-4.2); from
  forward 2 on, frames 63, 67 and 71 stand between large steps (forward 2: 1.6, 2.3, 2.4 against 6-17; forward 4:
  0.7, 1.3, 1.4 against 7-19), the same frames as at shift 6 (1.1, 1.3, 1.5) and in the device twin (0.9, 1.1, 1.5).
- Posted: note `t1469: off yyz2-d26u02`, ROWS held-pose shift12 3/3 (text: `/home/smarton/fasth3/data/t1469/notes/p3.txt`),
  the end note to Quad (queued as 99bde0671349b031).
- Disk: the 175 lossless PNG frames are deleted; `/home/smarton/fasth3/data/t1469` is 1.4G (the raw decodes ref.yuv and
  x0-f1..3.yuv, 1.08G, are kept: their source box is gone for us), the output folder
  `/home/smarton/fasth3/private/pulse/held-ref-shift12` is 244M.
- Left for the coordinator's clean-up task (update of 18:18 EST): the folder `/mnt/raid/smarton/fasth3-t1469` on
  yyz2-d26u02 and machine change 8184. The harness refuses ssh to the box, so this run could not remove it.
- Not copied from the box and not used by any row: authors-export.mp4, final-audio-latents.pt, watchdog.log, held-*.list.
- Verdict (rule of 12-07): the hold is still there at video shift 12. No device clip at shift 12 is named as a
  follow-up (step 5 applies only if the hold goes). Nothing is left to do in this task.
