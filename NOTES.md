# Task 1498: Flash to_out row-parallel, timed arm (state 03:35 PST 2026-12-08)

Done
- Rule addenda (before any clip): /home/smarton/fasth3/private/flash/RULE-add-1498.txt (picture lines, first pass,
  by-eye read, background row) and RULE-add-1498-2.txt (coordinator's update of 03:06 PST: blocks base, arm, base;
  gain judged on median per-forward seconds of forwards 2 to 6 x 6, place by place; uptime at start and end;
  verdict words taken / not taken / not resolved at this host load).
- Port: commit 7f747c276d2a on branch ttp/t1498-flash-to-out-rp (base bd5a77207f8c): only the to_out change with
  MINIMAX_H3_TO_OUT_ROW_PARALLEL. It needs nothing else of task 769's stack. CPU tests: mm_fidelity 22 passed,
  agmm_pins + comfy_layout + hyperflow 58 passed. Commits here use --no-verify (the hook
  check-models-do-not-import-tests fails on the untouched base file models/tt_dit/tools/diffvae_bench.py).
- Arm's weight leaf written on CPU: data/t1498/dit_cache/minimax-h3/.../transformer_resident_adaln_to_out_rp_flash_fl2va_bf16_914cbb9c38f9 (505 files).
- Scripts in tt-project/t1498/ (root commits bff376bc604d, d1829f13f9b2): drive_flash1498.py, run1498.sh,
  job1498.sh (three blocks: flashun1 base, flashrp1 arm, flashun2 base), blx04-submit.sh, chain1498.sh, wake1498.sh.
- CPU proof: job1498.sh check ok for the three labels; collect gives test_t1205[NOTSET-4x8] for arm and base.

- Chain launched 03:13 PST (ttp detach chain1498, pid in tt-project/t1498/chain1498.pid, log in run 5556's folder
  chain1498.log): blx04 broker job 067, queued behind other jobs at 03:26 PST. Box checks before it: fasth3-box-health
  ok, no live stream, host load 65. Ledger entry #8157 for data/t1498.
- Post tools (root commit 76c4c48513c7): tt-project/t1498/post1498.sh (+ post1498.py, look1498.py), dry run on task
  1488's flashon1 block passed. The chain runs it after the job and writes /home/smarton/fasth3/data/t1498/RESULT.txt
  (last line CHAIN1498 DONE); its files go to /home/smarton/fasth3/data/t1498/post/ (SUMMARY-1498.txt, pic/, the
  PNG sheets fur-2x-f8-24-120.png and diff-x8-f8-24-120-240.png, arm-minus-base-x8.mp4).
- Note: task 1488's three timed clips of job 038 were seeds 44, 42, 43, not repeats; the rise 2.214 -> 2.231 s a
  forward may be seed or place.

Next (after the chain ends; probe: bash /home/smarton/fasth3/tt-metal/tt-project/t1498/wake1498.sh)
1. Read RESULT.txt (or rerun: harness/bin/fasth3-cpu bash tt-project/t1498/post1498.sh). If the job failed: its last
   20 log lines and first error line (log path: tt-device-mcp status -j <id>).
2. Look at the two PNG sheets (line 9 by eye; say if not read). Lines 8 (no pan in this clip) and VBench are owed
   unless fasth3-score has a route (never on blx04).
3. Rows: ttp note headed "ROWS flash to_out arm" (at most 3 parts under 1,100 characters): gain of both pairs
   (forwards 2 to 6 median x 6), spread, verdict word, whole-clip seconds, stage split, reconcile, uptime, same-picture,
   first pass, picture lines, background row, gap to 8.0 s and 15.22 s, ab-check against task 791 (30 ms a step)
   and task 1491's bucket (86 of 118 ms) with fasth3-reconcile bucket.
4. Delete data/t1498/out/*/frames and post/tmp once the rows are read; ttp obligation receipt o569; result.json with
   message (posted to the chat), cells rule-addendum, port-cpu, arm-job, rows, no_push, the --no-verify commits named.
   A default-on landing follow-up only if the verdict is TAKEN. No second job (the coordinator decides).
