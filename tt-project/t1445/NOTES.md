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
