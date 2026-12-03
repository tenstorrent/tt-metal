# Task 1249 notes (stream-speed split: one pass 4 against 4+2, 3+3, 6+2; ErosMax v1t, ex4 first+last, seed 44)

Run 4562 (started 10:16 PST 2026-12-03).
- Scripts here are copies of task 1236's first+last-frame set: drive_t1249.py (tokens `f<a>r<b>-2p` name a split,
  MINIMAX_H3_REFINE_STEPS per clip), run1249.sh, chain1249.sh, blx04-submit.sh. Data: /home/smarton/fasth3/data/t1249
  (out, tmp, jit = reflink copy of task 1230's kernel cache; task 1236's jit folder was gone). Tree, build, cases,
  frames and dit_cache are task 1236's (/home/smarton/fasth3/data/t1236, tree 51a4e808fa4c, build e73131f2687c).
- RULE-SPLIT.txt written 10:26 PST before any clip existed (sha256 in RULE-SPLIT.sha256). Never rewrite it.
- Job 474 accepted by blx04's broker 10:24:20 PST, 5 jobs ahead (468 running task 1200; 469 task 1239, 470 task 1123,
  471 task 1247, 473 quad). Marker /home/smarton/fasth3/private/urgent-2848-submitted set 10:24:20 PST.
- Chain: `ttp detach chain1249` of run 4562 (pid file chain1249.pid; log chain1249.log; results chain1249.results;
  chain1249.done when it ends). Cap 3 jobs.
- Ledger: blx04 changes 7205 (data folder, ends 12-10) and 7206 (result folder).

- 10:31 PST coordinator's line rule applied: LINE note filed 10:35 PST; fewer than two FastH3 jobs were queued ahead
  of 474, so nothing was pulled. 10:41 PST floor rule: only matters if chain1249 resubmits (FLOOR: / FLOOR-REFUSED:).
- Obligation o478: progress filed 10:36 PST; receipt once TABLE-SPLIT.txt and the notes exist.
- GRID-NOTES.txt (from the code; append the records' video_sigmas / refine_video_sigmas when they exist).
- measure1249.py (rows | look | all | brief) and post1249.sh (export | rows | look | all) were self-tested end to end
  on a synthetic fixture built from the two input pictures (no model clip); the fixture is deleted.
  Results folder: /home/smarton/fasth3/private/stream-split (clips, warmup, rows, sheets, crops, pairs).
- after1249.sh runs detached in run 4562 (`ttp detach after1249`, pid 3599879, log and rc in the run folder): waits
  for chain1249.done, then `fasth3-cpu bash post1249.sh all`, then files the first rows as one `ttp note`
  (measure1249.py brief). If it is gone without a result, run step 2 below by hand.
- Commits (fasth3-opt): 7d027077b845 scripts+rule, 700a03c7ea3f grid notes+measure+post.
- At 10:41 PST: 473 (quad, not ours) running since 10:37:56 PST, 474 first in the queue.

Next step when chain1249.done exists:
1. Read chain1249.results and /home/smarton/fasth3/data/t1249/out/v1ts/ (records `<clip>.json`, frames `<clip>.yuv`).
   A failed job: quote its last 20 log lines and first error line. Check noise_sha256 is the same in every arm.
2. If after1249 did not do it: `tt-project/harness/bin/fasth3-cpu bash tt-project/t1249/post1249.sh` (export x264
   veryfast crf 17, no sharpen; rows per RULE-SPLIT.txt; look files), then `ttp note` the first rows.
3. Look at pairs/quad.mp4 frames, crops and sheets; apply RULE-SPLIT.txt (g). Delete the .yuv dumps after the measures.
4. Write TABLE-SPLIT.txt there, one `ttp note --to sulphur`, `ttp obligation receipt o478`, result.json with
   P/S/H/L/F/E/J/X.
