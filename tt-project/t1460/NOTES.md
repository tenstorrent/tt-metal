# Task 1460 notes: state at the hand-off of run 5382 (about 18:10 PST 12-07)

## State: all five cells done; nothing left on the device
- Moving-camera background row (pan scene ex2, first+last, 10 s 1344x768, seeds 44 42 43; blx04 jobs 709 and 715; rule block
  MOVING-CAMERA BACKGROUND of /home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt, sha256 ac5ec410afe7...27a9, unchanged):
  rows /home/smarton/fasth3/private/fast-vs-full/headturn/pan/ROWS-pan.txt; posted 17:53 PST 12-07 as "ROWS fast-stream background" (3 parts,
  texts in tmp/rowsP-1..3.txt).
  R (v1t, one pass of 3 Euler) holds both lines at all 3 seeds (BG-S 0.857 0.964 0.970; BG-own 0.842 0.902 1.000), 7.98 s warm.
  L3 misses at all 3 seeds (BG-S 1.226 1.566 2.115); at s44 and s42 its camera hardly moves and the clip fades between the two
  framings (double image). 7.82 s warm. S 10.08 s.
- Look: look1460.sh built six sheets under /home/smarton/fasth3/private/fast-vs-full/headturn/pan/look/ (S | arm frames, difference panels);
  all six were opened (the run's cap) and agree with the rows.
- Note to sulphur (text in tmp/sulphur-bg.txt; id e0c478b5cb03482c): R's hold lifted, keys repeated, L3 and L not for streams.
  It was only queued in our outbox (place 16, the 10-an-hour limit), so at 17:58 PST it was sent once more with the same text
  at high severity: same id, no second copy. At 18:02 PST `ttp note --status e0c478b5cb03482c` read delivered (sulphur's
  daemon read it). Never send it again.
- Coordinator's steps of 18:00 PST: 1 the note above; 2 F's rerun: it had already run (job 678 stopped before F, the chain
  resubmitted F as job 687, ended 15:45 PST), so no new job; its rows were posted again as "ROWS fast-stream F rerun"
  (tmp/rowsF.txt); 3 VBench below; 4 hand off done with the follow-up: one stream clip of R through serving's export once
  sulphur names its tree and keys.
- Disk: the 9 lossless pan clips and jitL deleted; du -sh /home/smarton/fasth3/data/t1460 = 131M. Ledger entry #7980 still open
  (ends 12-10 14:23 PST; undo `rm -rf /home/smarton/fasth3/data/t1460`).
- VBench of clip 1 of R and S (chained, face scene): ran 17:53-18:05 PST by the Beanfield route (yyz2-d26u02), detached as vb1460
  in run 5382; logs /home/smarton/fasth3/private/fast-vs-full/headturn/chained/vb/{S,R}-c1-{fast,ms}.log (`grep '^VB' <log>`).
  Done, rc 0, 4 scored, 0 failed, nothing scored on blx04. R is not worse than S:
  subject_consistency R 0.9870 S 0.9864; background_consistency R 0.9700 S 0.9688; imaging_quality R 0.7037 S 0.7022;
  motion_smoothness R 0.99467 S 0.99468 (level: 0.00001 apart). So no rows post and no further note to sulphur.
- Jobs used task-wide: 678, 687, 699, 709, 715 (cap 10).
- Obligations: o569 receipt filed 18:05 PST 12-07; o591 progress only (no code lands from this task).
- Committed with tp-commit: 96eadfefd482 (look1460.sh, specs, job records, posted rows, notes to sulphur), then NOTES.md.
- Left for a later task (follow-up in the hand-off): one stream clip of R through serving's export (temporal filter, luma
  sharpen, frame 0 pinned), once sulphur names its tree and keys. Read sulphur's code only; nothing changes on a serving box.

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
