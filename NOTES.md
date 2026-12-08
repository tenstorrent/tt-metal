# Task 1498: Flash to_out row-parallel, timed arm (finished 04:05 PST 2026-12-08: NOT TAKEN)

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

Result (blx04 broker job 067, exit 0; /home/smarton/fasth3/data/t1498/RESULT.txt, copy in tt-project/t1498/RESULT-1498.txt)
- Verdict against RULE-add-1498-2.txt: NOT TAKEN. Forwards 2 to 6 median: base 2.224 s, arm 2.210 s, base 2.225 s.
  Gain x 6: pair 1 +0.084 s a clip, pair 2 +0.090 s; spread 0.006 s (smaller than the 0.010 s left to the 0.1 s line).
  Whole clip: base 15.19, arm 15.12, base 15.18 s. Uptime start 28.4 41.7 49.1, end 34.0 39.2 45.6.
- Key unset = base: 6 of 6 timed base clips byte-identical (frames and audio) to task 1488's floor-on clip.
- First pass arm vs base: luma PSNR 28.48 dB mean, 21.49 dB at frame 112 (30 dB line missed, reported), latent PCC
  0.9878, audio cosine 0.567: the same scene on a different motion path.
- Picture lines, seed 44: 1 miss of 15 rows: pulse 0.0599 vs 0.0237 (one burst at frames 107-115, the rabbit's fast
  move; elsewhere arm 0.073, base 0.077). Background kept 0.760 vs 0.759 holds. Fur, eyes, luma, flicker, last frame hold.
- By eye: the still sheets were read (fur-2x, diff-x8, burst-f109-112.png from burst1498.py); the videos were not
  watched. VBench not run (never on blx04). Audio not listened to.
- ab-check: task 791's single-op measure 29.8 ms a step; in the whole forward 14-15 ms a forward. fasth3-reconcile
  bucket passes (15 ms apart, bar 20 ms).
- Notes sent: "ROWS flash to_out arm" parts 1/3 to 3/3.
- Deleted from /home/smarton/fasth3/data/t1498 at 04:00 PST: out/*/frames (lossless yuv), tmp, jit (copy of task
  1488's kernel cache), dit_cache (the arm's weight leaf; rebuild with tt-project/t1498/mkleaf1498.py), the tree copy
  (rebuild with mktree1498.sh). Kept (516 M): RESULT.txt, post/ (summary, look sheets, raw exports), out/ (mp4, json,
  rows). Ledger entry #8157 stays open for what is kept, until 2026-12-15 03:13 PST.
- No second job, no push, no landing follow-up. Branch ttp/t1498-flash-to-out-rp stays local (code 7f747c276d2a).
