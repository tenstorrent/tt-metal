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
