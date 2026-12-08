# Task #1445 notes (HyperFlow Flash quality)

Times in PST (host clock is UTC). Data: /home/smarton/fasth3/data/t1445 (ledger #7878). Rule: /home/smarton/fasth3/private/flash/RULE.txt.

## State at 11:30 PST 12-07
- Arm A rig committed (b436b97f7430): drive_flash1445.py, runa1445.sh, chain1445.sh, blx04-submit.sh.
- Chain `flashA1` (label flasha1) launched with ttp detach; blx04 job 623 accepted 11:15:12 PST, not started at 11:30 PST
  (in line behind other tenants). Plan: warm-up + hedgehog stream request seeds 44, 42, 43 at 6 forwards, warm-up +
  tracking shot seed 44. A cold job most likely ends with exit 7 and no clip (the Flash leaf is converted and written
  first); the chain then submits the next job itself (up to 3).
- Chain files: tt-project/t1445/flashA1.results (one line per job), tt-project/state/runs/<run>/flashA1.log and .rc.
  Job log: /home/smarton/fasth3/data/t1445/out/flasha1/batch/run.last.log (tail -c only). Clip records:
  /home/smarton/fasth3/data/t1445/out/flasha1/flashA-<token>.json (call_s, step_t, marks, noise and latent hashes).
- Post step written, not yet run on a clip: `tt-project/t1445/post1445.sh flasha1` (CPU only; exports, diff videos,
  pages, measures, sheets, CRISP-*.txt, BG-*.txt, ROWS.txt through rows1445.py) into /home/smarton/fasth3/data/t1445/post.
  Served rows are read from /home/smarton/fasth3/data/t1429/post (read only).

## Next steps, in order
1. When flashA1 has clips: run `ttp detach post-a1 -- tt-project/t1445/post1445.sh flasha1`, look at the pages and
   sheets first, then post `ROWS flash as-is` with device seconds (call_s of the non-first clips), the gap to 8.0 s and
   `du -sh` of the data folder. Note the time the first clip was read. Delete the .yuv of clips whose rows are written
   (keep the 4 s ones until task #1446 has read them).
2. Chain flashA2: `tt-project/t1445/chain1445.sh flashA2 flasha2 "wmos-n243-f6-t-s42,mos-n243-f6-t-s42,mos-n243-f6-t-s43,wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44,wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42,ex4s-n107-f6-a-s43" - 3`
   (ttp detach flashA2 --idle-ok "waits on the blx04 broker"). The minute the 4 s clips are exported: note
   `flash twins: <clips and start-noise records>` for task #1446 (noise under out/<label>/noise/).
3. Chain flashA3: grids f4 and f8 on seed 44, stream request and tracking shot, each kind after its `w` clip.
4. Port arms S and O once task #1444 names its head (`ttp task FastH3 show 1444`): own detached worktree, own run
   script and label case in chain1445.sh (temp file + mv). Then fourway-4s, vbench-audio (fasth3-score --list), verdict.
5. Model card of VideoRebirthAI/hyperflow-h3-flash: settings beside what we run (not read yet).

## Known traps
- steps1429.py reads sound from `<name>.aud.npy`; the driver writes `<name>.audio.npy`: post1445.sh links one to the other.
- Served tracking shot exists on seed 44 only: seeds 42, 43 are set beside that one (measures, not pixels).
- The weights folder holds the authors' python file: never imported here (safetensors only, through the branch's loader).

## State at 11:55 PST 12-07 (run 5265)

- Chain flashA1: blx04 job 623 accepted 11:15 PST, started 11:46:38 PST; 133 s before its test started (host load average
  248, other projects' check runs); Flash weights read 11:51 PST, converted in memory with 279 s left. Expect exit 7 and no
  clip; the chain submits the next job (up to 3).
- Sequencer `seq1445.sh` (commit 069d66cb4fb1) runs detached as `seq1445` (log and rc in state/runs/5265/seq1445.{log,rc}):
  waits for `flashA1.done`, runs `post1445.sh flasha1` in the background (rc in `seq-post-a1.rc`, output
  /home/smarton/fasth3/data/t1445/post-a1.out, rows /home/smarton/fasth3/data/t1445/post/ROWS.txt), chain flashA2 (4 s twins
  first; it posts the `flash twins:` note itself, marker `seq-twins.noted`; check the notes list that it went out), chain
  flashA3 (grids), then `post1445.sh flasha2 flasha3`.
- Model card read: CARD.md here. Still to name from the first clip's record: guidance and the sampler the branch runs.
- At the next wake: (1) job logs: /home/smarton/fasth3/data/t1445/out/flasha1/batch/run.log (grep T1205; never cat it);
  (2) post.log FAILED lines (/home/smarton/fasth3/data/t1445/post/log/post.log): the post step has not run on real clips before;
  (3) looks first: pages /home/smarton/fasth3/data/t1445/post/clips/*-page.mp4 and the sheets, then ROWS.txt;
  (4) note `ROWS flash as-is` with device seconds, the gap to 8.0 s, the time the first clip was read, du -sh of the data folder;
  (5) delete lossless frames (out/<label>/frames/*.yuv) of clips whose rows are written and that no later sheet needs.
- o569 progress entry due by about 13:35 PST (the chain reports each job with `ttp progress report result`).
- Port arms S and O wait on task #1444's first-clips note (`ttp task FastH3 show 1444`, narrow read) naming its head.

## State at 12:08 PST 12-07 (run 5265)

- Job 623 (chain flashA1, job 1): accepted 11:15 PST, started 11:46:38 PST, ended 11:55:43 PST, exit 7, no clip. Its own
  out-of-time stop: `T1205 main stopped: OutOfTime: leaf of 'transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9':
  330 of 504 tensors still to write; the next job goes on from the files there`. Times (run.last.log, out/flasha1/prep.jsonl):
  run script start-up 133 s (host load 248), 127 s from test start to the transformer load, in-memory conversion of the
  Flash transformer 173.6 s, leaf 174 of 504 tensors (13.21 GB) in 101.8 s (0.585 s a tensor).
- Job 632 = flashA1.2, in line at 12:02 PST behind 630 (task #1442, running) and 631 (sulphur's). It converts in memory
  again (the part leaf cannot be loaded), writes the other 330 tensors (about 193 s) and renders only if time is left:
  about 494 s needed after the test starts against about 437 s in job 623. Driver left as it is (leaf first: every later
  job then loads the leaf). First clip most likely in the chain's third job, about 13:00-13:30 PST.
- Chain flashA1 has 3 jobs at most, so it may end short of its plan. `seq1445.sh` then runs the post step and stops.
  `seq1445b.sh` (detached as seq1445b, log tt-project/state/runs/5265/seq1445b.log) takes over without a model run: chain
  flashA1b (label flasha1, the same plan, 3 jobs), a second post step of flasha1 (rc in seq-post-a1b.rc, output
  post-a1b.out), then chains flashA2, the twins note, flashA3 and their post step as in seq1445.sh. It ends at once when
  chain flashA1 ended clean. The second post step runs beside flashA1b's jobs: record host load beside their seconds.
- Wake probe: `tt-project/t1445/wake1445.sh` (exit 0 when the first Flash clips have rows, a chain stopped for safety,
  both sequencers ended, or at 15:00 PST).
- Next wake: (1) `cat tt-project/t1445/flashA1*.results`, seq1445.log, seq1445b.log; a failed job: its last 20 log lines
  and first error line. (2) post/log/post.log FAILED lines. (3) looks first: post/clips/*-page.mp4 and the sheets, then
  post/ROWS.txt. (4) note `ROWS flash as-is` with seconds, stage split, gap to 8.0 s, host load, du of the data folder,
  and the time the first clip was read. (5) guidance and sampler from the first clip's record into CARD.md.
  (6) o569 progress entry. Port arms S and O: `ttp task FastH3 show 1444` for its head.

## State at 12:49 PST 12-07 (run 5297)

- Chain flashA1 ended clean at 12:26 PST: job 623 failed (exit 7, out of time while writing the leaf), job 632 rendered
  the 5 clips (warm-up, hedgehog stream request seeds 44, 42, 43, tracking shot seed 44; 6 forwards, 10 s).
- Notes posted (times as recorded in state/runs/5297/progress.md): `ROWS flash first-clips` 12:30 PST; `ROWS flash as-is`
  in 3 parts 12:43 PST; its correction 12:45 PST (the note's own text says 12:58 PST: my clock label was wrong).
  o569 progress entry 12:44 PST: the next one is due by 14:44 PST.
- Arm A at 6 forwards against served 8 steps, table /home/smarton/fasth3/data/t1445/post/ROWS.txt:
  hedgehog stream request (3 seeds) holds lines 1, 2, 4, 5, 8 and by eye; small misses on line 3 (held frames 9 % against
  8 %), line 6 (1.6-1.7 grey levels darker at frames 8, 24, 120) and line 7 (last frame 34.1 against 35.9 dB: an offset
  of 3.0 grey levels against the last picture, served 1.6; with the offset removed 36.1 against 36.7 dB).
  Tracking shot seed 44: clear miss on line 8: a one-frame hitch every 24 frames from frame 52 (1.37-1.93 x the median),
  kept 0.051 against 0.095, swim 1.24 x served.
- Measured, not posted in a note yet: served's tracking shot has no peak at those frames (half-resolution frame steps at
  frames 28, 52, ..., 220: served 0.86-1.2 x its median, the same as their neighbours; Flash 1.32-1.93 with neighbours
  0.9-1.29). Script: /home/smarton/fasth3/data/t1445/scratch/look2.py (look1.py: frame steps and the last-frame offset).
- Seconds, warm, job 632, host load 86-94: 15.9 and 16.1 s a 10 s stream clip (6 x 2.19 s); gap to 8.0 s 7.9-8.1 s.
- Shorter grid named in the note (none rendered; the coordinator decides): the author's 4-forward grid on the stream
  request, seeds 44, 42, 43; then 3 forwards.
- Scoring: `tt-project/t1445/score1445.sh` runs detached as `score1445` (log and rc in state/runs/5297/score1445.{log,rc}):
  VBench of the 10 s Flash raw exports and of the served clips of the same requests, logs
  /home/smarton/fasth3/data/t1445/post/vb/<clip>.<fast|ms>.log (one `VB {json}` line each). A rerun scores only new clips:
  `ttp detach score1445b --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1445/score1445.sh`.
- Lossless frames: out/flasha1/frames holds only flashA-ex4s-n243-f6-e-s44.yuv. Keep it and its noise record
  (out/flasha1/noise/flashA-ex4e-n243-s44*) until the Beanfield smoke task has compared (update of 12:10 PST).
- Sequencer seq1445 (run 5265) goes on by itself: chain flashA2 (job 638, first in blx04's line at 12:48 PST), the
  `flash twins:` note (marker seq-twins.noted), chain flashA3, then `bash post1445.sh flasha2 flasha3`.
- Port: task #1444 had named no head at 12:49 PST.

## Next wake (probe: tt-project/t1445/wake1445.sh; it uses markers /home/smarton/fasth3/data/t1445/wake/seen-*)
1. `touch /home/smarton/fasth3/data/t1445/wake/seen-<a2|a3|seq>` for each stage the probe named, so it waits for the next.
2. Chain flashA2 ended: check the twins note went out (seq-twins.noted and the notes list); a failed job: last 20 log
   lines and first error line. Tracking shot seeds 42, 43: `python3 -I scratch/look2.py` on their yuv for the hitch at
   frames 52, 76, ... (seconds); look at the frames. The sequencer's post step of flasha2 runs only after chain flashA3;
   `bash tt-project/t1445/post1445.sh flasha2` may run earlier only while no flashA3 job is running on the device.
3. Post `ROWS flash as-is 3 seeds` (tracking shot seeds 42, 43; start-picture 10 s; the 4 s twins with the 124-frame
   floor caveat), then `ROWS flash grids` after chain flashA3, each with seconds, the gap to 8.0 s and `du -sh`.
4. Rerun score1445.sh for the new 10 s clips; read the VB lines (served against A) into the rows.
5. Delete lossless frames once rows are written (not seed 44's stream clip; the 4 s ones only after task #1446 read them).
6. `ttp task FastH3 show 1444` (narrow grep) for its head: then arms S and O, fourway-4s, verdict. o569 progress every 2 h.

## State at 13:56 PST 12-07 (run 5307)
- Notes posted this run: driver fix; `LOOKS flash as-is, the new clips`; `ROWS flash as-is 3 seeds` (2 parts); acks of the
  coordinator updates of 13:19, 13:29 and 13:42 PST; the 124-frame twin note for task #1446 (seq1445c, 13:46 PST);
  the lost-build note; upstream note 88bad40615cae530 (the stray-worktree sweep removed the locked-by-use build).
  Cells with posted rows: rule, asis-s44, asis-3seeds, asis-motion. Open: grids-4-8 (rows ready, see below), twin 124f.
- Coordinator 13:19 PST: arm A at 6 forwards is no stream candidate (hitch on the tracking shot, darkening on the
  hedgehog); the 4-forward grid on seeds 44/42/43 is the next grid, 3 forwards only if 4 holds; every arm gets the hitch
  row (frame step over the median at frames 28, 52, 76, ... beside the neighbours) and luma rows against the start picture.
- Chain flashA3 = job 644 (4 and 8 forwards, seed 44, both requests). Chain flashA4 = job 654, ended clean 13:46 PST,
  267 s of device, all 10 clips: 4 forwards seeds 42/43 on both requests, the 124-frame twins (tracking shot and hedgehog,
  seed 44, 6 forwards; noise record out/flasha4/noise/flashA-mot-n124-s44*). Its post step runs under seq1445c
  (state/runs/5307/seq1445c.log, .rc; output data/t1445/post-a4.out).
- Hitch rows (tracking shot, arm A on main, seed 44; largest frame step over the median): 4 forwards 1.77 at frame 52,
  6 forwards 1.94 at 52, 8 forwards 1.83 at 196; 6 forwards seed 42 1.84, seed 43 1.59; served 1.29 with no row at
  28, 52, ... More forwards do not shrink it; 4 forwards misses line 8, so no 3-forward arm.
- Seconds (job 644, host load1 69-82): 4-forward stream clip 15.68 s (forward 2.189 s), 8-forward 25.41 s; job 654
  (load 82-102): 4-forward stream clips 11.89 / 12.16 s. Four forwards alone are 8.76 s: over the 8.0 s target.
- Port: task #1444 was cancelled at 13:22 PST; its head 8dd303a1d6d0 failed review (#1455), fix task #1456 runs,
  re-review #1457 queued: the final head will differ (carry rows over by a same-noise check of one clip on it).
  The shared build tt-project/worktrees/t1140-land was removed by the daemon's sweep at 13:23 PST. Own build:
  `buildp1445.sh` -> /home/smarton/fasth3/data/t1445/port/build (marker port/build.done, 0 = clean; port/COMMIT.build),
  detached as buildp1445 (state/runs/5307/buildp1445.log). `runp1445.sh` uses it. The kernel cache copy port/jit was
  made under the old path: the first port job may compile cold (resumable, exit 7).
- `seq1445d.sh` (detached, state/runs/5307/seq1445d.log, .rc): waits for flashA4.done and port/build.done, then chain
  flashS2 (arm S, label flashs2), post of flashs2, chain flashO2 (arm O, label flasho2), post of flasho2
  (data/t1445/post-s2.out/.rc, post-o2.out).
- First pass of the port (job 642 of #1444, arm S, same noise as A): luma PSNR mean 29.24 dB against A, same darkening.
- Scoring: score1445 ran from 12:45 PST (post/vb/<clip>.<fast|ms>.log); rerun score1445.sh for the 10 s clips of
  flasha3/flasha4 and the port clips.

## Next wake (run after 5307)
1. Touch wake/seen-<stage> for each stage read (a4, seqc, s2, o2, seqd, build), and write a later epoch to wake/bound.
2. flashS2 ended: look first (crops, difference videos under post/crops, post/clips), hitch rows with
   `scratch/look3.py` on the port's tracking shots, then `ROWS flash port` (S against served by the rule, O against A,
   swim S against O, seconds from these jobs with the speed defaults named). A failed job: last 20 lines, first error.
3. fourway-4s: A | O | S | task #1446's CPU clips at 107 frames, seed 44 (table and one stacked sheet).
4. vbench-audio for S against served on three seeds; `ROWS flash verdict`. o569 progress every 2 h, receipt at the end.
5. Final port head (task #1456 / #1457): one same-noise clip on it against the 8dd303a1 clip.

## State at 14:09 PST 12-07 (run 5307, hand-off)

- Posted and confirmed in the run's progress record: `ROWS flash grids` (3 parts, 14:00 PST) and `ROWS flash twin 124f` (2 parts,
  14:08 PST). Note texts: /home/smarton/fasth3/data/t1445/scratch/notes/grids?.txt and twin?.txt.
- 124-frame twin (arm A, 6 forwards, seed 44, job 654): the tracking shot hitches at frames 60, 84, 108 (step over the median
  1.50 1.44 1.38; nothing at 28/52/76/100), sheet scratch/twin/mot-n124-s44-joins.jpg (script scratch/hitchsheet.py
  `<clip.yuv> <out.jpg> <frame>...`). The hedgehog twin darkens 0.3 level by frame 24 against 1.8 at 10 s.
- The post step of flasha4 ended 14:06 PST (seq1445c rc 0); post/ROWS.txt now holds the A4 three-seed rows and the twins.
  Its "10 failed steps" are old lines of post/log/post.log (the `dark` step on 107-frame clips, `steps` before its fix).
- VBench fast rows are scored for served and A6 on seeds 42/43/44 and the tracking shot (post/vb/*.fast.log); motion
  smoothness was still being scored (post/vb/*.ms.log).
- Wake probe (commit a3d302e39724): wakes at the end of arm S's post step (`post-s2.rc`, marker wake/seen-posts2), at the end
  of the port sequencer (seq1445d.rc, marker wake/seen-seqd), on a failed build, a safety stop, or the time bound
  (wake/bound = 16:10 PST). Chain ends alone no longer wake. Markers set: seen-a2, seen-a3, seen-seq, seen-a4, seen-seqc.
- My build of the port head was at ninja step 1351 of 1687 at 14:07 PST; seq1445d puts chain flashS2 in line when it ends clean.
- Budget: about $59 of the task's $90 spent at this hand-off; keep each later wake short (hand off by $82).

## Next wake

1. `touch` the marker of what woke you (wake/seen-posts2 or wake/seen-seqd) and write a later epoch to wake/bound.
2. Arm S (out/flashs2, post/crops, post/ROWS.txt): looks first, hitch rows with scratch/look3.py and scratch/top.py on the
   port's tracking shot (does the hitch of main go away on ltx-rt?), then `ROWS flash port` with seconds from my own job.
3. Arm O when seq1445d has ended: O against A from the same noise, background stability S against O.
4. fourway-4s, vbench-audio, `ROWS flash verdict`, the same-noise check on the final port head (tasks #1456 / #1457).
5. o569: progress entry every 2 h (last at 14:09 PST), receipt once the verdict is posted and checked.

## Addendum 14:17 PST 12-07 (run 5307): order o591 (user msg #3897)

- Standing rule: a tree build or firmware precompile on blx04 runs at nice 19 with a low job count (or on the
  Beanfield box the job goes to); VBench scoring goes to the Beanfield CPU hosts FastH3 holds.
- Done for it: the running build of the port head was already at nice 19 on CPUs 24-31,48-63; its ninja (pid 923732)
  was narrowed to CPUs 48-55 at 14:16 PST (step 1642 of 1687, no restart). `buildp1445.sh` now caps a build at
  `BUILD_JOBS` (default 8) jobs. Any later build of this task (the final port head) uses that script unchanged.
- Scoring: `fasth3-score` has no Beanfield route yet (follow-up filed in result.json of run 5307). Before the next
  list (`score1445b`), run `grep -c -i beanfield tt-project/harness/bin/fasth3-score`; never build a route of my own.
- The wake bound is 16:10 PST; o569 progress was recorded at 14:17 PST (next due by 16:17 PST).

## State at 14:50 PST 12-07 (run 5329): superseded by the 15:45 PST section below, it replaces the "Next wake" sections above
What the 14:25 PST update changed (acked):
- Port arms now run on the head that is to land, 10155687b2b4 (task 1456, branch ttp/t1456-flash-land). No second build:
  the land head differs from my built commit 8dd303a1d6d0 only in Python files, so /home/smarton/fasth3/data/t1445/port/build
  serves the tree copy port/tree-10155687b2b4 (runp1445.sh check passed for both arms). Old sequencer seq1445d stopped,
  old-head job 677 cancelled.
- Task 1456's blx04 job (675, label flashx2, ran from 14:39 PST) renders arm S (stream request s44, tracking shot
  s44/42/43) and arm O (stream request s44) on the land head. `adopt1445.sh` reflink-copies its finished row clips into
  my own out/flashs56 and out/flasho56 (names flashS-/flashO-<token>; only clips whose record names the land head; the
  record keeps `adopted_from`). Seconds in adopted records are task 1456's job, not mine: name them so or leave them out.
- Sequencer `seq1445e.sh` (detached from run 5329 as seq1445e; log and rc in tt-project/state/runs/5329/):
  1. watcher: when tt-project/state/runs/5317/chain1456.rc exists, adopt + `post1445.sh flashs56 flasho56`
     -> /home/smarton/fasth3/data/t1445/post-s56.rc (.out beside it);
  2. chain flashS3 (label flashs3; blx04 job 681 submitted 14:37 PST): 4 s twins s44, s42 and stream request s42, s43
     (optional: 10 s start picture s44) -> post-s3.rc; then chain flashS4 only for tracking shots task 1456 left out;
  3. chain flashO3 (label flasho3): 4 s twins s44, s42, tracking shot s44 (optional: stream request s42, s43; s44 too
     when task 1456's is missing) -> final post over all port labels -> post-o3.rc; then seq1445e.rc.
- Cap: T1445_CAP 24 jobs over all `.ran` files (5 used before job 681).

Seed-42 split for task 1446 (posted 14:45 PST as note `ROWS flash twin s42 split`):
- Arm A's 4 s twin on seed 42 has a camera sway that the CPU reference from the same noise does not have: whole-window
  shift against frame 0 up to 4.8 px (sign and leaves windows move together), reference 0.01 px, arm A twin s44 0.01 px,
  arm A 10 s stream clip s42 0.01 px. The sign is as sharp on both. method.py flicker on the 4 s twins: s42 1.61/1.10,
  s43 0.15/0.14, s44 0.14/0.12. Files: /home/smarton/fasth3/data/t1445/scratch/twin/ (shift.py, series.py,
  cropsheet.py, shift-A-ref.jsonl, series-A-ref.jsonl, text-s42-A-ref.jpg, method-A-n107-s4?.json).
- Still owed to task 1446: the same shift row on the 4 s twins of arms S and O on seed 42 (flashS3 / flashO3):
  `fasth3-cpu python_env/bin/python -I scratch/twin/shift.py <clip.mp4>` and method.py on the same clips.

## Next wake (probe: tt-project/t1445/wake1445.sh; markers under /home/smarton/fasth3/data/t1445/wake/)
- post-s56.rc there, no wake/seen-posts56: read arm S tracking shots s44/42/43 first (scratch/look3.py, top.py,
  hitchsheet.py on out/flashs56/frames/flashS-mos-n243-f6-t-s4?.yuv; limit 1.61, served 1.29, arm A 1.94/1.84/1.59), look
  at the sheets, then post `ROWS flash-port hitch` (does the once-a-second hitch stay on ltx-rt's decode?). Touch the marker.
- post-s3.rc there, no wake/seen-posts3: arm S stream seeds 42/43 against served by RULE.txt, twins (shift row for
  task 1446), start the VBench list for S against served (fasth3-score --list; check its Beanfield route first:
  `grep -c -i beanfield tt-project/harness/bin/fasth3-score`). Touch the marker.
- tt-project/state/runs/5329/seq1445e.rc there, no wake/seen-seqe: arm O against A, swim S against O, fourway-4s
  (A | O | S | task 1446's CPU clip, 107 frames, seed 44), `ROWS flash port`, `ROWS flash verdict`, o569 receipt.
- Time bound /home/smarton/fasth3/data/t1445/wake/bound (16:33 PST): o569 progress is due every 2 h (last 14:45 PST).
- A failed job: last 20 log lines and the first error line before any cause is named.

## Addendum 15:03 PST 12-07 (run 5329): the 14:49 PST update (order o591, acked) and the scoring stop
Order of work, one job of mine in blx04's line at a time; no row waits for a VBench score:
1. Seed-42 4 s twins of arms S (job 681, chain flashS3) and O (chain flashO3) on land head 10155687b2b4: shift.py on the
   sign-text and leaves windows (largest px, px a frame) and the method.py flicker rows beside arm A's (4.8 px, 0.19 px a
   frame; 1.61/1.10) and the CPU reference's (0.01 px). Says whether the sway is the author's branch only or the port's
   too, and whether the speed defaults matter (S against O).
2. `ROWS flash-port hitch` from arm S's tracking shots. `hitchw1445.sh` (detached as hitchw1445 from run 5329) adopts
   task 1456's clips every 60 s and, once flashS-mos-n243-f6-t-s{44,42,43} exist in out/flashs56 or out/flashs4, runs
   hitch1445.sh -> post/HITCH-s56.txt, sheets in post/hitch, then writes hitch-s56.rc (rc 3 after 3 h, about 17:45 PST).
   Task 1456's first job 675 ran cold and ended exit 7 with only its warm-up clip; its chain's job 684 is in line
   behind my 681 (line at 15:00 PST: 678 running, then 679, 681, 682, 683, 684, 685, 686).
Arm A seed 42 repeat: no clip on disk answers it. One render exists (out/flasha2, 12:56 PST); task 1446's
hfa-ex4s-n107-f6-a-s42-raw.mp4 is a copy of it (same md5). No job goes to it before 1 and 2.

Scoring (no VBench scoring starts on blx04):
- Run 5297's `score1445.sh` (fasth3-score --list, 18 rows) sent the list to exabox job 262544, which never started; while
  such a job is PENDING the driver scores the list's clips on blx04 one at a time, and no switch turns that off. 12 rows
  were scored on blx04 that way; the 13th (flashA-ex4s-n243-f6-e-s44 motion_smoothness, pid 1052350) was running at 15:00.
- `scorestop1445.sh` (detached as scorestop1445 from run 5329) waits for that clip's `VB ` line, then ends the list with
  `ttp detach --stop` (the hook refuses a plain signal to a job an earlier run detached, and --stop ends the whole
  group, so it must not run before the clip ends). Verify at the next wake: tt-project/state/runs/5329/scorestop1445.rc
  is 0, tt-project/state/runs/5297/score1445.rc exists, post/vb/flashA-ex4s-n243-f6-e-s44.ms.log has its VB line.
- `score1445.sh` now refuses to run without T1445_SCORE_OFFBOX=1. Set it only when fasth3-score has a route that keeps a
  list off blx04 (Beanfield, once task 1461 posts `ROWS scoring route beanfield`), or when the list's exabox job has
  started or ended. Never rerun the old list as is: a row claimed `local` on exabox would fall back to blx04's places.
- Scores on disk (post/vb/*.log): fast dims for all 9 clips; motion_smoothness for flashA stream s42, s43 (s44 when the
  running clip ends). Missing motion_smoothness: flashA tracking shot s44, served hffe5 s44, hffs1 s42/s43/a-s44, hffm1.

## State at 15:45 PST 12-07 (run 5336): READ THIS FIRST

Cells done: rule, asis-s44, asis-3seeds, asis-motion, grids-4-8. Open: port-S, port-O, fourway-4s, vbench-audio, verdict.
Task total at this hand-off about $71; hand off by $82.

What ran in this run
- blx04 job 681 (chain flashS3, arm S on land head 10155687b2b4) FAILED exit 6 at 15:21 PST after 489 s. First error line:
  `RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture` (audio_vae/vocoder_ltx.py:497).
  Cause: my plan put 107-frame and 243-frame clips in one traced process. Its 4 s twins on seeds 44/42 were kept (out/flashs3).
  RULE FROM NOW ON: ONE CLIP LENGTH PER JOB. No driver change; seq1445f.sh's plans follow it.
- seq1445f.sh runs detached (log state/runs/5336/seq1445f.log, rc seq1445f.rc): chain flashO3 (arm O 4 s twins s44/s42,
  blx04 job 691, in line at 15:29 PST behind 684-690) -> post-o3.rc -> chain flashS5 (arm S stream request 10 s s42/s43 +
  what task 1456 left out) -> post-s5.rc -> chain flashO4 (arm O tracking shot s44, ...) -> post-o4.rc.
- Arm S 4 s twin on seed 42 (for task 1446), posted 15:3x PST: slow push-in (text +6.48/+0.05 px, leaves -9.14/+0.08 px at
  frame 106; 0.06 px a frame), not arm A's sway (text -1.22/+4.77 at frame 32; 0.19 px a frame); CPU reference 0.01 px.
  Flicker text/leaves/still: S 0.84/0.58/0.374, A 1.615/1.104/0.474. Seed 44: S still (0.01 px), 0.144/0.128/0.197.
  Files: /home/smarton/fasth3/data/t1445/scratch/twin/{shift-S.jsonl,method-S-n107-s4?.json,text-s42-S-A-ref.jpg,leaves-s42-S-A-ref.jpg}.
  Arm S warm device time at 4 s: 5.7 s a clip (job 681's log).
- `ROWS flash-port hitch` posted 15:4x PST (arm S, task 1456's clips of job 684): 1.66 / 1.78 / 1.59 on seeds 44/42/43 against
  limit 1.61, served 1.29, arm A 1.94/1.84/1.59. Misses on seeds 44 and 42. post/HITCH-s56.txt, post/hitch/. seen-hitch56 touched.
- `ROWS flash fourway 4 s seed 44, three of four` posted: A, S, reference all still; flicker A 0.14/0.12/0.19, S 0.14/0.13/0.20,
  reference 0.10/0.09/0.16. post/FOURWAY-s44.txt, post/fourway/.
- fourway1445.sh [seed...] (new): A | O | S | CPU reference at 4 s: shift.py, method.py, two crop sheets; caches per arm, so
  rerun it when arm O's twins exist: `bash tt-project/t1445/fourway1445.sh 44 42` (about 1 min).

Next, by marker (wake1445.sh names the one that woke you; touch /home/smarton/fasth3/data/t1445/wake/seen-<stage> after reading)
1. post-o3.rc (seen-posto3): run `fourway1445.sh 44 42`, look at post/fourway/text-s42.jpg and leaves-s42.jpg, then post
   (a) for task 1446 the seed-42 row of arm O beside S, A and the reference: is the move also in the port with the speed
   defaults off, and do the speed defaults matter (S against O); (b) `ROWS flash fourway 4 s` (seed 44 table, sheet). Cell fourway-4s.
2. post-s56.rc (seen-posts56b) / post-s5.rc (seen-posts5): arm S rows by RULE.txt against served on the stream request
   (seeds 44 from task 1456, 42/43 from flashS5): post/method, post/pf-fur, post/first, post/bgkept. Cell port-S.
3. seq1445f.rc (seen-seqf): arm O rows against arm A, background stability S against O, `ROWS flash port`. Cell port-O.
   rc 6 = a chain did not end clean: read its job's last 20 log lines and first error line before anything else.
4. VBench (cell vbench-audio): no scoring on blx04 (order o591). List for S against served only through fasth3-score's
   off-box route (`T1445_SCORE_OFFBOX=1`; Beanfield once task 1461 posted `ROWS scoring route beanfield`). No row waits for it.
5. `ROWS flash verdict` by RULE.txt per line and per arm with what is not known; `ttp obligation receipt o569 "<evidence>"`.
o569: a progress line at least every 2 h (`ttp obligation progress o569 "<evidence>"`); wake/bound is 17:20 PST for that.
Chain job cap T1445_CAP=24; 7 used with job 691.

## State at 16:20 PST 12-07 (run 5345): READ THIS FIRST

Budget: the task has spent about $80 of the $82 hand-off line. The next wake reads ONE file
(`head -c 12000 /home/smarton/fasth3/data/t1445/post/FINAL.txt`), posts, records the receipt and hands off, in very few
calls. If that cannot fit: hand off `done` with a `continue:` follow-up that names FINAL.txt and the cells left.

Cells done: rule, asis-s44, asis-3seeds, asis-motion, grids-4-8, fourway-4s. Open: port-S, port-O, vbench-audio, verdict.

Posted in run 5345 (`ttp note`):
- `ROWS flash port 1/3-3/3` (15:57 PST): seed 44, stream request, 10 s, arms S and O on land head 10155687b2b4 against
  served 8-step and arm A. Lines 1, 2, 4, 5, 9 hold for S and O. Misses: line 3 (held 8 % against 7 %), line 6 (S
  2.9/2.7/1.7, O 3.2/3.0/2.1 grey levels darker at frames 8/24/120; A 1.5/1.6/1.4), line 7 (S 33.2, O 33.1 dB against
  36.0; A 34.1). The port is about 1.4 grey levels darker than A after frame 0, with the speed defaults on or off; cause
  not known. Tracking shot S: step 1.67/1.79/1.60 on seeds 44/42/43 (limit 1.61, served 1.29, A 1.94/1.84/1.59).
- First pass seed 44, stream 10 s (16:01 PST): O against A 26.68 dB, PCC 0.9637; S against O 28.37 dB, PCC 0.9754.
- `ROWS flash-port background`, partial (16:05 PST): stream request seed 44 only (still camera, counts no). The row the
  port's re-review needs (S against O on the tracking shot, O as the base, plus the whole-window shift on seeds 42/43)
  is NOT posted yet: it waits on chain flashO4. Coordinator update of 16:00 PST orders it (rule of message id 1532).
- `ROWS flash fourway 4 s 1/2, 2/2` (16:09 PST): post/FOURWAY-s44.txt, FOURWAY-s42.txt, sheets post/fourway/. Seed 44:
  A, O, S and the CPU reference all hold still. Seed 42: the reference holds still; A and O make the same camera move
  (about 5 px at frame 32), S zooms slowly (6-9 px by frame 106). The move is in the author's branch and stays with
  the speed defaults off.
- o569 progress recorded 16:09 PST. final1445.sh records the next one when post-s5.rc appears and then sets
  wake/bound to that time + 6900 s. Bound now: 1796695500 (18:05 PST).

Running detached:
- seq1445f.sh (run 5336): chain flashS5 (arm S 10 s, job 698 in line 16:05 PST) -> post-s5.rc -> chain flashO4 (arm O
  tracking shot seed 44, optional stream seeds) -> post-o4.rc -> state/runs/5336/seq1445f.rc (6 = a chain failed).
- final1445.sh (run 5345, log state/runs/5345/final1445.log): waits for seq1445f.rc, then on CPU: background tool S
  against O (post/BG-SvO.txt), whole-window shift of the 10 s stream clips, first pass (post/look/s56/fp-*.txt), all
  rows in post/FINAL.txt, then /home/smarton/fasth3/data/t1445/final.rc (0, or 3 when the sequencer never ended).
  It also posts arm S's seed 42/43 rows "as measured, not yet judged" and starts the second VBench list
  (post/vb/list-port2.txt) through fasth3-score.
- score1445c (run 5345): post/vb/list-port.txt, 7 clips, exabox Slurm job 262934 on bh-glx-110-a08u14 (21 min).
  VB lines land in post/vb/*.fast.log. I passed no --blx04 switch.

Wake probe (wake1445.sh): wakes on final.rc without wake/seen-final, on seq1445f.rc older than 60 min with no final.rc,
on a safety stop, or at wake/bound.

Next wake, in order:
1. `touch /home/smarton/fasth3/data/t1445/wake/seen-final`; read FINAL.txt. Sequencer rc 6: quote the failed job's last
   20 log lines and first error line (tt-project/t1445/<chain>.log names the job).
2. Look at one or two of the newest crop sheets (post/crops, tracking shot of O) before the rows.
3. Post `ROWS flash-port background` complete (BG-SvO.txt tracking-shot pair: counts, ratio_own, static; shift rows).
4. Post `ROWS flash port S` (seeds 42/43 against served by RULE.txt lines 1-9), `ROWS flash port O` (O against A),
   VBench lines that exist (S against served), audio columns, then `ROWS flash verdict` per line and arm with what is
   not known. Each rows note carries the data folder's size (last line of FINAL.txt).
5. `ttp obligation receipt o569 "<evidence>"`, tp-commit NOTES.md, result.json `done` with the chat `message`.

## Run 5361 (12-07 16:50 PST): final rows read, notes posted, hand-off done

- Read post/FINAL.txt, RULE.txt, HITCH-s56.txt, BG-SvO.txt and four crop sheets (quills S6 s42, centre O6 s44, sign diff S6 s42, eyes S6 s43).
- Posted `ROWS flash-port background`, `ROWS flash port S`, `ROWS flash port O`, `ROWS flash verdict`; receipt on o569.
- Verdict (3-seed means, stream request, against served 8-step): S holds lines 1-5 and its background against O
  (swim ratio 0.89 tracking shot, 0.92 stream; shift at most 0.03 px); misses line 6 (2.9 / 2.8 / 2.4 grey levels
  darker at frames 8 / 24 / 120), line 7 (last frame 33.5 dB against 35.9) and line 8 (hitch 1.68 against 1.61).
  A holds 1, 2, 4, 5; misses 3, 6, 7, 8. O against A on seed 44: 0.7-1.7 grey levels darker, last frame 1.0 dB lower,
  with the speed defaults on or off; cause not known. No arm is a stream candidate (16.4-16.8 s against 8.0 s).
- Still open (follow-ups in result.json): S's and O's VBench rows (post/vb/list-port.txt, exabox Slurm job 262934
  was still queued; logs post/vb/flashS-*.fast.log and flashO-*.fast.log were 0 bytes), the port's darkening
  against the author's branch, served tracking-shot clips on seeds 42 and 43, a 2-3 forward grid for the 8.0 s target.
