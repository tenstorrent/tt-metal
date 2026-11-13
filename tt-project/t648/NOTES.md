# t648 notes (resident AdaLN tables, MINIMAX_H3_ADALN_PRECOMPUTE)

Branch ttp/t648-redesign-fasth3-s-h3-adaln-table-speed-u, worktree tt-project/worktrees/t648, head d88df9bc4f2
(design commit) on c06bef22682 (#647's commit, for the release/recapture repro). Not pushed.

Running (detached, run 2528): build648 (release build, ionice -c3), then chain648.sh:
gate on build648.rc == 0 and cpu648.sh (host tests by exact id, log t648/cpu648.log), then broker jobs one at a time:
repro-on, turbo-on, turbo-off, eros-on, eros-off (3 seeds 0,1,2 per arm in one pipeline, test_t648_drive.py),
then compare648.py -> t648/compare648.txt. Results per unit: t648/chain648.results; data /home/smarton/fasth3/data/t648/out_<cell>_<arm>.
Wake: ttp detach --check state/runs/2528/chain648.rc.

Next: read compare648.txt (verdicts + denoise breakdown lines; speed = turbo seed 0 gen after the warm gen, on vs off).
Decide the default (adaln_precompute_enabled in adaln_schedule_minimax_h3.py, currently "1").
Then rebase onto newest origin/ltx-rt (should hold #645 and #647; drop c06bef22682 if #647 landed), incremental build
if C++ changed, cpu648.sh, CHAIN_MODES=e2e-on CHAIN_ROUND=final chain648.sh (unmodified test_turbo_end_to_end), ttp checks,
ttp push --own-branch --detach. result.json needs `message` for chat c3897f6 and o54 receipt.

## Job sizing redo (run 2550, 2026-11-13 14:55 PST; coordinator update 14:40 PST)
- blx04's broker kills any job at MAX_TIMEOUT_SEC 1500 s. turbo-on job 637 (and #647's 649) ran ~1566 s and were killed
  busy; after 649 chip 13 was lost, the broker power-cycled and blx04 rebooted 14:15 PST. chain648 (run 2545) stopped.
- Where 637's time went (log timestamps): model load+convert ~9.5 min (no TT_DIT_CACHE_DIR), denoise warm ~2.5 min,
  VAE decode canvas warm 3:49 (93 canvases), audio decode length warm ~11 min (12 x ~61 s), then still warming at the kill.
- Now: run648.sh sets TT_DIT_CACHE_DIR=data/t648/dit_cache/<turbo|eros> (shared by both arms: the AdaLN tables are
  runtime buffers, not Parameters), MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (decode warms only compile programs; same in
  both arms), budget 1380 s; cells split by seed (part a: seed 0, part b: seeds 1,2). Submits are normal jobs, -t 1500.
- chain648.sh stops the whole chain, no retry, if our job's broker log or a later broker row shows a chip off the bus,
  a failed post-job verify/reset or a power-cycle (marker chain648.safety_stop). Relaunched as CHAIN_ROUND=r2.
- Applies to #647 too: its e2e job needs the same cache + decode-warm skip (job 649 was still on the audio warm at 1500 s).
