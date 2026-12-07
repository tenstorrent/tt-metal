# Task 1436: old Eros CPU reference, part 2 (seed 43 and the reference-picture clip)


## WOUND DOWN 11:20 PST 2026-12-07 (run 5275): old Eros dropped, nothing of this task runs or lies anywhere

User's words (verbatim, message id 3805, about 10:45 PST 12-07): "we can forget about old eros. it's blurry and shimmery."
Everything below this section is history: no step in it is to be taken again.

- Renders ended by the pids their launchers recorded (`bfend1436.sh end`, no clip made):
  A (seed 43, served recipe) on yyz2-c31u02: driver 48947, render 49091, guard 4174537, ended 11:19:58 PST with forward 1
  of 4 kept and forward 2 running for 59 min. B (reference-picture file) on yyz2-b20u20: driver 3759434, render 676770,
  guard 3759437, ended 11:20:23 PST with 3 of 4 forwards kept (4492 / 4490 / 4572 s) and forward 4 running for 63 min.
  The blx04 watcher `post1436w` (pid 3536477) was stopped first with `ttp detach --stop`.
- Boxes: /home/smarton/fasth3-ref1436 looked at (94 G on yyz2-c31u02, 95 G on yyz2-b20u20) and removed. Root disk
  yyz2-c31u02 503 G used / 332 G free before, 409 G / 426 G after; yyz2-b20u20 480 G / 355 G before, 386 G / 449 G after.
  A look over each box's process list found none of ours; yyz2-d35u08 has neither folder nor process of this task.
  ~/.cache and /mnt/raid/smarton on the boxes are Quad's (tray test): not touched.
- Change entries 7856 (yyz2-c31u02) and 7799 (yyz2-b20u20) closed; 7798 and 7828 were closed in run 5252.
- Quad told: reply c28749d7617b8b38 (yyz2-c31u02 free) and reply 25e24f4edddb4709 (the root-disk growth of 10:00-10:45 PST
  was this task's render staging; later FastH3 renders put large files on /mnt/raid/smarton where it is mounted).
- blx04: the trace record went to /home/smarton/fasth3/private/blur-olderos/trace/ (trace-s44.txt, trace-s42.txt,
  diff-s44.png, diff-s42.png, swim-cpu.txt, the note's three parts, the old box's logs in box-d35u08-logs/, the watcher's
  box rows in box-rows/); /home/smarton/fasth3/data/t1436 (118 M, with the kept forward 1 of seed 43) removed.
  Paths under /home/smarton/fasth3/data/t1436 named below no longer exist.
- yyz2-b20u20 is free for the HyperFlow Flash CPU reference (task 1446).
Order o569 (urgent). No tree change (`no_push`). Times are PST (the host clock is UTC: PST = UTC - 8).

## State at 06:40 PST 2026-12-07 (run 5200)

Both renders run. 4 s clips: 107 frames, 1344x768, hedgehog ex4 start picture, the authors' code (ComfyUI) on host CPUs,
float32, 26 threads on cpus 6-31 (weka keeps cpus 1, 2; cpus 0, 3, 4, 5 stay free), one forward per piece, state saved after each.

| cell | box | key on the box | post name | recipe | first forward started |
| --- | --- | --- | --- | --- | --- |
| A-s43 | yyz2-d35u08 | ex4-s43-f107-served4-olderos | cpu-served4-s43 | served: one pass, 4 full-size forwards, Euler, seed 43, file q7a (10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors) | 06:29:12 |
| B-q7r | yyz2-b20u20 | ex4-s44-f107-r2v4-olderos | cpu-q7r-s44 | reference-picture clip: model h3-10eros-r2v, one pass, 4 forwards, Euler, seed 44, the published file 10Eros_Max_h3_ref2va_beta2_pruned.safetensors (sha256 f2b985d2...e455) | 06:29:19 |

- Weights were checked by sha256 on each box (`push.done`). Start noise is the device twin's:
  A 8507da4331f361f4 / 95aa470226dcbd33 (twin S-ex4-4-srv-s43), B 291b63a011ae4d3c / 52374fc7a3026b0c (twin R-ex4-4-ref-s44).
- Estimates from task 1417's rates on the same box type (about 70 min a piece): first RATE rows about 07:40, forward 4 about 11:10,
  clips about 11:20-11:40. B may be slower per forward. Not known until B's first piece ends: whether ComfyUI loads the published
  q7r file cleanly.
- Files on each box only under `/home/smarton/fasth3-ref1436`. Change ledger entries: 7798 (yyz2-d35u08), 7799 (yyz2-b20u20),
  undo `ssh <alias> rm -rf /home/smarton/fasth3-ref1436`, ending 2026-12-10 06:22. Quad was told first (note 5ae9a6fb2442e4e0).
- Boxes of task 1417 and of task 1437 are not ours: left alone.

## What runs without a model

- On each box: `bf1436.sh` (driver, one forward per piece) and `guard1436.sh` (leaves at the next saved forward when `job/stop`
  is set). Rows in `/home/smarton/fasth3-ref1436/results.txt` (NOISE, RATE, DONE, FAILED, YIELD) and `rows.txt` (one per piece).
- On blx04: `bfpost1436.sh`, detached as `post1436w` (log and rc: `tt-project/state/runs/5200/post1436w.log`, `.rc`).
  Every 3 minutes it reads each box's rows into `/home/smarton/fasth3/data/t1436/watch/<BOX>.txt`. At a clip's RATE row it posts
  the `RATE:` note with the finish time marked as an estimate (`watch/<NAME>.rate`, `.eta`; `.rate.fail` if the note failed).
  At each new piece row, and after 100 minutes without one, it records progress on o569 (`watch/progress.last`). At a DONE row
  it encodes on the box (`bfenc1436.sh`: raw x264 veryfast crf 17 mbtree=0), copies the clip to
  `/home/smarton/fasth3/data/t1436/bf/<KEY>/` and runs `post1436.sh`, which leaves the rows' inputs in
  `/home/smarton/fasth3/data/t1436/post/<NAME>/` (DONE there) and the clips, crops, stack and difference videos in
  `/home/smarton/fasth3/private/blur-olderos/ref2/<NAME>/`.
- Wake probe: `bash tt-project/t1436/probe1436b.sh` since run 5225 (the pause checks, then `probe1436.sh`; read-only, no ssh). `probe1436.sh` passes when a clip's rows' inputs are ready or given
  up, a box reports FAILED or YIELD, a RATE note or a progress record was missed, the watcher ended early, or a render is late.

## Next step, by the probe's line

- `<NAME>: rows' inputs ready`: read `post/<NAME>/` (perframe.txt, first.txt, dark.txt, bgkept.txt, swim.txt, pub.txt), look at
  `crops-*.png`, `crops-sign-*.png`, `stack-*.mp4` and `diff-*.mp4`, then post `ROWS olderos-ref2 A` (or `B`) beside the device
  twin measured by the same tools, with the verdict by `RULE-REF4S.txt` as it stands, the kept_min and cam_px_s rows, the model
  card differences (task 1417's NOTES.md), the reconcile line (seconds per forward x 4 + decode = clip time, residue named, from
  results.txt, rows.txt, run.log, done.json) and what is not known. Then `touch /home/smarton/fasth3/data/t1436/probe/<NAME>.rows`,
  keep the forwards for the device-side split (run 5252 below; detached, the tunnel is slow, about 50 MB):
  `rsync -a --include='p2-fwd-*' --exclude='*' <alias>:/home/smarton/fasth3-ref1436/ref/<KEY>/ /home/smarton/fasth3/data/t1436/bf/<KEY>/fwd/`,
  clean the box (`bash tt-project/t1436/bfrun1436.sh <alias> bfend1436.sh end`: it ends what is left by the recorded pids and
  removes /home/smarton/fasth3-ref1436), `ttp machines change close 7856` (A, yyz2-c31u02; 7799 for B, yyz2-b20u20) and tell
  Quad the box is free (`ttp note --to Quad "... [Authored by AI]"`).
- `<NAME>: rows' inputs given up`: read `post/<NAME>/enc.log`, `copy.log`, `post.log`; fix; remove `GIVEUP` and `tries`; restart
  the watcher if it ended.
- `<BOX> reports N FAILED or YIELD rows`: `bash tt-project/t1436/bfstat1436.sh <BOX>`; fix and restart (`bfgo1436.sh`), or post
  the row's text (if the published q7r file does not load in ComfyUI: B cannot be rendered from it, say so); then
  `echo N > /home/smarton/fasth3/data/t1436/probe/<BOX>.bad`.
- `the RATE note of <NAME> was not sent`: post it by hand from `watch/<NAME>.rate.fail`, write `watch/<NAME>.rate`, remove the
  `.rate.fail`.
- `no progress record taken in 115 minutes`: `ttp obligation progress o569 "<state>" --task 1436` (the option after the text),
  then `date +%s > watch/progress.last`.
- `the post watcher ended with clips left`: read its log, restart it detached under a new name and set that rc file in the probe.
- `<NAME> is 45 minutes past its estimated end` or `no RATE row by 08:45`: `bfstat1436.sh`; post the new estimate; then
  `touch probe/<NAME>.late`.

## Run 5225 (08:05-08:30 PST 12-07): render A paused for Quad's tray-test smoke on yyz2-d35u08

- RATE notes were posted by the watcher: A 07:41 (first full-size forward 4161 s, piece 4213 s; clip about 11:30 before the
  pause), B 07:48 (4492 s, piece 4587 s; forward 4 about 11:35, clip about 11:55). `post1436.sh` was already committed (d14aa5807b8e).
- Coordinator update: Quad starts a tray-test smoke on yyz2-d35u08 at about 08:20-08:35 (30-40 min). Render A was paused at
  08:09:25 (16:09:25Z) with SIGSTOP on the pids our own launcher recorded: driver 2670104 (`job/driver.pid`) and its child,
  render 2793261. Both in state T, 0 CPU ticks in 3 s. Forward 1 is kept; piece 2 had run 1801 s. Memory stays held (Quad did
  not ask for it; if it does: end the render by these pids, the driver restarts at the next forward from the kept state).
  Quad was told (reply note 17d1667b440dba32). Change entry 7828 (undo `ssh yyz2-d35u08 kill -CONT 2793261 2670104`).
  Render B on yyz2-b20u20 was not touched.
- New scripts: `bfpause1436.sh show|stop|cont` (on the box, through `bfrun1436.sh yyz2-d35u08 bfpause1436.sh <verb>`; signals
  only the recorded driver pid and its children whose command line is in our folder; `cont` also moves aside a `job/stop` the
  guard wrote during the pause), `bflook1436.sh` (on the box, read-only: BUSY, CHIP and LIKE lines for work that is not ours,
  OURS, LOAD), `bfresume1436.sh` (on blx04, detached as `resume1436`, log and rc in `tt-project/state/runs/5225/`),
  `probe1436b.sh` (the wake probe from now on: the pause checks first, then `probe1436.sh`).
- `bfresume1436.sh` looks once a minute (`/home/smarton/fasth3/data/t1436/pause/looks.log`, `events.log`, `state`). Rule:
  continue when no BUSY, CHIP or LIKE line was seen for 10 minutes, the window starting at 09:00 PST at the earliest (so
  09:10 at the earliest). After the continue it moves `watch/cpu-served4-s43.eta` by the pause, posts the `RATE:` note with
  the new estimate, closes the change entry and records progress on o569. For 90 minutes after it, a CHIP or LIKE line in two
  looks in a row pauses the render again (a new change entry, an `update:` note, marker `pause/repaused`). Still paused at
  11:30 PST: it ends with rc 3.
- If the coordinator passes on Quad's word that the smoke has ended before the watcher continued:
  `bash tt-project/t1436/bfrun1436.sh yyz2-d35u08 bfpause1436.sh cont`; the watcher sees the render running and does the rest.
- Probe lines of `probe1436b.sh` (mark a handled one with `touch /home/smarton/fasth3/data/t1436/probe/pause-<what>.seen`):
  `repaused`: tell Quad the render is paused again (`ttp note --reply e050c3a39695681c`), check the new change entry exists;
  `rate2.fail`: post the note in that file by hand; `ledger.fail`: close or add the change entry by hand
  (`ttp machines change list yyz2-d35u08`); `cont.fail`, `gone`, `the resume watcher ended`, `took no look in 15 minutes`,
  `still paused at 09:50 PST`: read `pause/looks.log` and `events.log`, look once with
  `bfrun1436.sh yyz2-d35u08 bfpause1436.sh show`, then continue by hand when no tray test runs, restart the watcher under a
  new detach name (set `PROBE1436_RRC` or the rc path in `probe1436b.sh`), or, if the render is gone, restart it with
  `bfgo1436.sh` (it resumes at the next forward).
- For the ROWS reconcile line of A: forward 2's seconds and piece 2's seconds include the pause; the pause times are in
  `/home/smarton/fasth3-ref1436/job/pause.log` on the box and in `pause/events.log` (`paused.total` seconds) on blx04.
  Copy `job/pause.log` before the box is cleaned.

## Run 5252 (09:57-10:45 PST 12-07): render A moved to yyz2-c31u02; the background trace

- Coordinator order of 09:57 PST: render A had stood paused since 08:09 with no smoke-ended note from Quad; move it to
  yyz2-c31u02. Done: Quad told first (note bd8ea6fff14067a2) and after (316f80e9dfbf7f3a). The kept state (start noise,
  conditioning, forward 1) went from yyz2-d35u08 to blx04 (`/home/smarton/fasth3/data/t1436/move/ref-small/<KEY>/`, checked
  against the old box's sha256 list `move/<KEY>.sha256`), then to the new box (`bfmove1436.sh`, `bfplace1436.sh`), weights and
  venv fetched there as before. Driver started 10:20 PST (`bfgo1436b.sh`): driver 48947, render 49091, guard 4174537,
  fetch 48952. Forward 1 was replayed from disk, forward 2 started 10:21 PST. Change entry 7856 (undo
  `ssh yyz2-c31u02 rm -rf /home/smarton/fasth3-ref1436`, ends 12-10 10:04 PST).
- Old box yyz2-d35u08: driver 2670104, render 2793261 and guard 2670107 ended by their recorded pids, folder removed at
  10:24:44 PST (`bfend1436.sh end`), entries 7828 and 7798 closed. Its driver.log, pause.log, results.txt and rows.txt are in
  `/home/smarton/fasth3/data/t1436/move/box-d35u08/`.
- /home/smarton/traytest-* on yyz2-c31u02 is Quad's: left alone.
- Rows: the first box's NOISE, RATE and piece 1 rows stand before the new box's own in its results.txt and rows.txt
  (`bfrows1436.sh`). On the new box the pieces count from 1 again: its piece 1 = forward 1 replayed + forward 2. The watcher's
  `watch/cpu-served4-s43.rate` exists, so no second RATE note goes out by itself. A bug found on the way:
  `{ cat A; cat B 2> /dev/null; } > f.new && mv f.new f` never moved when B was missing; fixed with `if [ -e B ]` in
  `bfplace1436.sh` and `bfrows1436.sh`.
- For A's reconcile line: forward 1 4161.3 s (piece 4213 s) on yyz2-d35u08; piece 2 ran 1801 s there before the pause of
  08:09:25 and was lost; pause and move cost 2 h 12 min (08:09 to 10:21). The first move chain failed (rc 4) because ssh
  splits the argument line again (no parentheses, semicolons or quotes in a line passed through `bfrun1436.sh`).
- Estimates posted 10:25 PST (RATE note): A forward 4 kept about 13:50, clip and rows about 14:30 (this replaced 13:30);
  B forward 4 about 11:33, clip and rows about 12:10. `watch/cpu-served4-s43.eta` = 1796682600; `pause/state` = `moved`
  (the pause checks of `probe1436b.sh` are off).
- A measure tool run by hand: the hook refuses `env -i ...` typed as a command (it drops or sets the device mask). Run it
  with the inherited environment (`HOME=/home/smarton/fasth3/data/t1436/home tt-project/harness/bin/fasth3-cpu <venv python>
  -I <tool> <clip>`) or inside a script that passes the mask through as `post1436.sh` does.
- User order of 09:57 PST (message id 3774, HyperFlow Flash) changed nothing in this task: no step of this spec touches it.

### ROWS olderos-cpu background trace (posted 10:35 PST, 3 parts)

Question (coordinator): task 1417's seed-44 CPU clip keeps the sign text far steadier than the device clip (1.24 against 3.48;
seed 42 alike, 2.48 against 2.60). Which device arm of task 1424 (same noise) brings it down?
Tools: `trace1436.py`, `trace1436.sh` (CPU only, `fasth3-cpu`). Tables `/home/smarton/fasth3/data/t1436/trace/trace-s44.txt`,
`trace-s42.txt`; difference sheets `diff-s44.png`, `diff-s42.png`; camera rows `swim-cpu.txt`; the note's text `note/p1..p3.txt`.
The table's measure (`first1420.py`) is the mean frame-to-frame step in two windows fixed on the screen, frames 24 to end:
a picture that moves counts as much as one that shimmers. The trace splits it: step / px a frame the window's picture moves
(phase correlation) / step left after that shift is taken out.

| seed 44, frames 24-end | sign text | leaves | whole frame against CPU, frames 0 / 8 / 24 / 60 / 96 |
| --- | --- | --- | --- |
| CPU (authors' code) | 1.24 / 0.06 / 1.07 | 0.68 / 0.04 / 0.64 | |
| S as served | 3.48 / 0.42 / 1.54 | 2.18 / 0.53 / 1.24 | 2.67 / 8.84 / 17.26 / 27.14 / 34.93 |
| O speed defaults off | 3.50 / 0.45 / 1.41 | 2.38 / 0.63 / 1.19 | 2.04 / 8.36 / 17.37 / 28.57 / 36.48 |
| T1115 the 11-15 tree | 3.58 / 0.46 / 1.38 | 1.81 / 0.40 / 1.09 | 2.00 / 6.06 / 15.02 / 25.97 / 32.21 |
| sdpa2 attention matmul HiFi2 | 4.06 / 0.58 / 1.45 | 2.38 / 0.64 / 1.23 | 2.17 / 8.87 / 17.96 / 29.27 / 37.67 |
| K0 prompt keyframes off | 3.55 / 0.44 / 1.56 | 1.74 / 0.32 / 1.15 | 2.60 / 7.53 / 16.06 / 26.35 / 32.07 |

| seed 42, frames 24-end | sign text | leaves | whole frame against CPU |
| --- | --- | --- | --- |
| CPU | 2.48 / 0.19 / 1.59 | 1.38 / 0.10 / 1.09 | |
| S | 2.60 / 0.23 / 1.61 | 1.49 / 0.22 / 1.10 | 2.47 / 5.76 / 10.52 / 10.24 / 12.27 |
| O | 2.46 / 0.23 / 1.43 | 1.35 / 0.20 / 0.99 | 1.74 / 4.88 / 9.48 / 10.88 / 11.71 |
| T1115 | 2.33 / 0.21 / 1.40 | 1.29 / 0.18 / 0.96 | 1.83 / 4.35 / 8.77 / 11.68 / 13.19 |
| sdpa2 | 2.64 / 0.25 / 1.51 | 1.38 / 0.21 / 1.01 | 1.91 / 5.51 / 10.33 / 10.18 / 12.39 |
| K0 | 3.14 / 0.37 / 1.55 | 1.51 / 0.25 / 1.11 | 2.37 / 4.18 / 6.12 / 7.58 / 13.24 |

- Net shift of the sign window, frames 24-end: seed 44 CPU 4.6 px, arms 34.1-47.7 px; seed 42 CPU 15.5 px, arms 16.9-29.9 px.
- swim.py (cam_px_s / zoom % a second / cam_net_px): seed 44 CPU 1.17 / 0.48 / 3.1, S 4.33 / 2.02 / 5.9, O 4.73 / 2.19 / 7.2,
  sdpa2 4.96 / 2.37 / 6.6, K0 3.62 / 1.73 / 3.2; seed 42 CPU 2.93 / 1.29 / 3.5, S 2.97 / 1.21 / 3.3, O 2.82 / 1.17 / 3.4,
  sdpa2 2.97 / 1.22 / 3.1, K0 3.32 / 1.49 / 2.9 (device rows from task 1424's tools folder).
- Difference sheets: seed 44 CPU: sign and background almost black at frames 8, 24, 60, 96, only the hedgehog moves; every
  device arm: the hedgehog's whole outline and the sign text lit from frame 8 on (camera push-in). Seed 42: all six alike.
- Reading: on seed 44 the gap is mostly a camera push-in that every device arm has from the first frames and the CPU clip has
  not; with the window's shift taken out a smaller gap stays (1.38-1.56 against 1.07 sign, 1.09-1.24 against 0.64 leaves).
  No arm brings the device clip down to the CPU clip. On seed 42 the CPU clip moves too and all arms equal it.
- Not known: what on the device sends seed 44 into the push-in (none of the four switches); whether it is systematic or one
  seed's chance (seed 43's CPU clip is the third seed; its device twin pushes in too, cam_px_s 3.34); which stage.
- Next lever (a device job, outside this task; follow-up in the hand-off): the device's forward 1 against the CPU's kept
  forward 1 from the same input (seed 43: `move/ref-small/<KEY>/p2-fwd-0.npy` with its input hash in `p2-fwd-0.json`), then
  the final latents (`/home/smarton/fasth3/data/t1417/bf/<KEY>/p2-latent-video.npy` for seeds 44 and 42), then the CPU latent
  through the device VAE. On blx04 for seeds 44 and 42: start noise, `cond.npy`, final latent; no per-forward outputs.

## Rows of the device twin A from the same tools (test run of post1436.sh, 06:15)

S-ex4-4-srv-s43: still 23%, flicker 4.03, fur detail f8 1.24 / f24 1.28 / f96 2.79, luma +1.1 / +0.8 / -6.5; static text 3.52,
leaves 1.21; frame 0 against the start picture Y0 = 0.862*pic + 11.8; kept_min 0.63; cam_px_s 3.34. Served old Eros pushes the
camera in (seed 43 until the hedgehog leaves the frame): judge softness on frames 8 and 24 and name the push-in apart.
TT Console LightX2V row: 2.39 / 2.45 / 2.31.

Twin B (R-ex4-4-ref-s44, from the regress record): detail 0.99 / 1.79 / 1.45, kept_min 0.679, render 100.8 s. Its record names
neither its weights nor whether the picture was the cutout. Serving's q7r.safetensors (sha256 5aa6145e...) differs in bytes from
the published file of the same size; serving cuts a non-sheet picture onto a plain backdrop, the authors' code has no such step.

## What differs from task 1417's set-up beyond names

Driver stop flag (exit 4) and a guard started with the driver on every box; imageio-ffmpeg added in the venv step; the ComfyUI
tree fetched from GitHub and checked against blx04's sha256 list (`comfyui.sha256`); q7r fetched in place of q7a on the
reference-picture box; a small-files push script and the `bfgo1436.sh` wrapper; post additions (kept_min and cam_px_s rows, sign
crops, the ref2 folder); the watcher posts the RATE note and the progress records without a model.

## Seen in this run

- `ttp detach` takes no `--step` before the command.
- `ttp obligation progress o569 --task 1436 "<text>"` fails (rc 2); the option goes after the text. The first watcher
  (`post1436`) had it the wrong way and was stopped and replaced by `post1436w` at 06:35.
- `ttp occupancy <yyz2 box> --step test` prints "no source registered for this box".
