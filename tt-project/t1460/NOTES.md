# Task 1460 notes: state at the hand-off of run 5341 (17:02 PST 12-07)

## Resume here
1. Wait for the pan sequencer (detached as panseq1460, started 16:56 PST 12-07): tt-project/t1460/probe1460.sh detached
   /home/smarton/fasth3/tt-metal/tt-project/state/runs/5341/panseq1460.rc. It runs tt-project/t1460/seqP1460.sh:
   chain panS (srv load; pan scene ex2, first+last, 10 s 1344x768; S f4-eu and R f3-eu at seed 44, then 42 and 43 if they fit;
   first job 709), then chain panL (L load; L3 f3-eu, same seeds), then postP1460.sh (CPU read). It ends by writing
   tt-project/t1460/seq-pan.done ("panS rc=.. panL rc=.. post rc=..").
2. Read /home/smarton/fasth3/private/fast-vs-full/headturn/pan/ROWS-pan.txt (head -c 3000), bgstab-pan.jsonl and tt-project/t1460/post-pan.log.
   Rule: MOVING-CAMERA BACKGROUND block of /home/smarton/fasth3/private/fast-vs-full/headturn/RULE-headturn.txt, appended 16:35 PST 12-07 before any pan clip existed
   (file sha256 ac5ec410afe7...27a9; head -170 is the older text, sha256 89fbc8b25035...da61). Never rewritten.
   BG-S ratio_mean <= 1.10 and BG-own ratio_own <= 1.10 at each seed read, S as the dense side; a narrow miss is one line at
   one seed inside 1.10-1.20; a pair that does not count (a camera under 0.5 px a frame, or not within 3x) is said and the
   side video /home/smarton/fasth3/private/fast-vs-full/headturn/pan/side-<label>.mp4 decides it.
3. Post "ROWS fast-stream background" (parts under 1,100 characters), then one note to sulphur with the outcome for R and L3
   (ending [Authored by AI]): R and L3 are held until this row.
4. Disk: delete /home/smarton/fasth3/data/t1460/out/*/*ex2fl*.yuv and /home/smarton/fasth3/data/t1460/jitL (11G) once the
   rows are written; post du -sh.
5. tp-commit the t1460 files, tp-commit --check, obligation o569 progress and receipt; result.json.
If a chain failed: head -c 3000 of panS.log or panL.log, the job's last 20 log lines and its first error line. Job cap 10
task-wide (used: 678, 687, 699, 709 and what the pan chains add). postP1460.sh is idempotent: bash tt-project/t1460/postP1460.sh.

## Done
- Chained S, R, F (jobs 678, 687): rows in /home/smarton/fasth3/private/fast-vs-full/headturn/chained/ROWS-chained.txt, posted 16:02 PST 12-07 as "ROWS fast-stream chained".
  R holds 6 of 7 lines, one narrow miss (cheek detail, join 2). R's keys went to sulphur as a candidate with its misses and
  the hold sentence (16:29 PST, note 4711315b9522bf03).
- Chained L, L3 (job 699): rows in /home/smarton/fasth3/private/fast-vs-full/headturn/chained-L/ROWS-chained-L.txt, posted 16:58 PST 12-07 as "ROWS fast-stream chained L L3".
  L3 holds 6 of 7 (cheek detail: join 1 narrow, join 3 a full miss), 7.92 s warm; L holds 5 of 7, 9.82 s warm.
  Note to sulphur with these rows: e515c5fdd8ebf8d3.
- Disk: the 20 lossless chained clips were deleted after the rows were posted; the data folder holds 11G (jitL).
- VBench: no route was up (fasth3-score exit 75); no row waits; list in tmp/score-list.txt.

---- older notes (run 5323) below ----

# t1460: one pass of 3 Euler forwards (R) as the ErosMax stream candidate: the chained test

State at 14:45 PST 12-07 (run 5323).

- Rule written first: `/home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt`, block CHAINED TEST
  (sha256 89fbc8b25035fda3d4221150988413f91f655a382667daac37b052a57929da61). No line is rewritten after a frame is opened.
- Device: ONE blx04 broker job, 678, submitted 14:24 PST (chain `chain`, detached as `chain1460`; state in
  `chain.state`, log `chain.log`). 12 clips: v1t as served, face scene, seed 44, first+last, 10 s 1344x768;
  arms S (`f4-eu`), R (`f3-eu`), F (`f3r1-2e`), four chained clips each (plan-chain.txt: S block, R block, F block).
  Clip k starts on frame 242 of clip k-1; ends alternate fa-last, fa-first, fa-last, fa-first.
  Outputs: `/home/smarton/fasth3/data/t1460/out/srv/` (`<clip>.yuv`, `.json`, `renders.jsonl`, `done` or `stopped`).
- Read (CPU only, through fasth3-cpu): `post1460.sh` = raw exports, `grain1460.py series`, `joins1460.py` (rows by the
  rule), `sheet1460.py` (join1..3.png 3x crops, steps.png), `video1460.py` (joined-<ARM>.mp4, difference video below).
  seq1460.sh runs it after the chain when the file exists; marker `seq-chain.done`, then
  `/home/smarton/fasth3/private/fast-vs-full/headturn/chained/post.done`. Rows: `ROWS-chained.txt` there.
  `dry1460.sh` proved the read on task 1448's clips first (its files under data/t1460/test, removed afterwards).
- Wait probe: `bash tt-project/t1460/probe1460.sh chain` (exit 0 once seq-chain.done exists).
- Next: read ROWS-chained.txt and the sheets (at most 6 a run; pose.png was one), check rows against crops, post
  `ROWS fast-stream chained`, send R's keys to sulphur as a candidate if R holds or misses narrowly and still beats F
  for a stream, score clip 1 of R and S on exabox (`fasth3-score --exabox`), delete the lossless .yuv, post du -sh,
  `ttp obligation receipt o569`.
- R's keys: 3 forwards, MINIMAX_H3_LOWRES_STEPS=0, MINIMAX_H3_SAMPLER=euler (one pass, no refine), stream keys as today.
- Not in these clips: serving's export on stream clips (temporal filter, luma sharpen, frame 0 pinned). No arm is the
  model card's recipe (8 small + learned upscale + 3 refines with LCM).
- Data folder ledger entry: #7980 (ends 12-10 14:23 PST; undo `rm -rf /home/smarton/fasth3/data/t1460`).

## 14:40 PST 12-07 (run 5323): handed off waiting
- Dry run of post1460.sh on task 1448's clips: rc 0 (rows, join sheets, steps sheet, three joined videos of about
  210 MB each); its data folder is removed. post1460.sh is in place, so seq1460.sh runs it when job 678 ends.
- Job 678 was third in blx04's broker line (behind 673, 675, 676) at 14:38 PST.
- On wake: `cat tt-project/t1460/seq-chain.done` (want "chain rc=0 post rc=0"); if the job stopped or failed, quote the
  last 20 lines of /var/log/tt-device-broker/2026-12-07_222443_678.log and its first error line; if post rc is not 0,
  read tt-project/t1460/post-chain.log and rerun `ttp detach post1460 -- bash tt-project/t1460/post1460.sh chain`.
  Then: start scoring of clip 1 of R and S (`fasth3-score --exabox <clips>/srv-fafl-10-f3-eu-s44-c1-raw.mp4 ...`),
  head -c 3000 of ROWS-chained.txt, look at join1..3.png and steps.png (4 sheets; 1 of 6 was used on pose.png in run
  5323, a new run has its own 6), rows post, sulphur note, delete the .yuv, du -sh, o569 receipt.
