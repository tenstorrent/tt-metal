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

Next step when chain1249.done exists:
1. Read chain1249.results and /home/smarton/fasth3/data/t1249/out/v1ts/ (records `<clip>.json`, frames `<clip>.yuv`).
   A failed job: quote its last 20 log lines and first error line.
2. `tt-project/harness/bin/fasth3-cpu bash tt-project/t1249/post1249.sh` : export (x264 veryfast crf 17, no sharpen),
   rows per RULE-SPLIT.txt into /home/smarton/fasth3/private/stream-split/, then delete the .yuv dumps.
3. Write TABLE-SPLIT.txt there, `ttp note` the rows, one `ttp note --to sulphur`, result.json with P/S/H/L/F/E/J/X.
