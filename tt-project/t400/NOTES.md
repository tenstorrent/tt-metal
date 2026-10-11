# t400: FastH3 precomputed AdaLN, 5-seed on/off A/B on blx01 (follow-up of #288/#399)

## 2026-10-11 14:45 PDT (run 1524)
- Code: ttp/t400-adaln-seeds 5adb7443150 = ttp/t288-adaln-ab 9acec520340 (fix) + test-only commit: the turbo test
  reads MINIMAX_H3_TURBO_SEED and MINIMAX_H3_TURBO_REPLAYS (timed replays, one perf table each).
- blx01 tree: /var/tmp/fasth3/t400/b (worktree of t48 repo, t284 Release build reused; setup400-blx01.sh, rc=0).
  Inputs: /var/tmp/fasth3/t400/kf_t2va_f0.png (md5 6c1be34b..., = t330/mp4), CALIBRATED_FOX_PROMPT, HyperFlow 8-step.
- #399 cleanup deleted /var/tmp/fasth3/t288 and the transformer_precomputed_adaln cache, so on-cache rebuilds it
  (ionice -c3 nice 10, -t 600, unmeasured cold). Arms: -t 400 (job 730 took 244.5 s with 1 replay; +1 replay ~15 s;
  +50%), pytest timeout 370, warm deadline 300 (job 730 warmup done at 180 s).
- setsid wrapper kept in run400.sh: device-lint requires it; pytest runs under timeout --foreground -k 10 inside it.
- Chain: chain400.sh on-cache off-s0 on-s0 off-s1 on-s1 ... off-s4 on-s4 (ttp detach chain400); log chain.log,
  ends "T400_DONE <rc>", and runs analyze400.py first (summary.md, mp4/, stills mp4/s<N>_off_vs_on_*.png off|on).

## Next step
Read chain.log (job ids, any retries/skips/drops) and summary.md; look at every still; recommend.
Then delete blx01 /var/tmp/fasth3/cache/dit-h3hf/minimax-h3/transformer_precomputed_adaln and /var/tmp/fasth3/t400
(worktree: git -C /var/tmp/fasth3/t48 worktree remove --force /var/tmp/fasth3/t400/b).

## 2026-10-11 15:50 PDT (run 1534)
- Run 1524's chain (jobs 741-760) failed: on-cache passed (job 741, 197 s), but every arm hit the 300 s warm deadline.
  Cause: the new blx01 tree /var/tmp/fasth3/t400/b had no JIT kernels (1254 compile lines in job 743 vs 0 in #399's
  job 730); each failed job filled more (743/747 died in audio warm, 758 in vision merge, 760 in Denoising).
  Then off-s1's retry was refused by lint: blx01 / at 89% (cap 88%).
- Drop: job 751 (on-s0, ours) hit -t 400 (exit 124) at 22:14 UTC; post-job gate unhealthy, fabric-check 753 failed,
  broker hold 754 22:16 UTC, broker health-gate job 755 (the broker's own recovery), recovered 22:20:46 UTC. Chips not
  named in the broker log. We reset nothing.
- Freed blx01 / (85% now): removed /var/tmp/fasth3/t272 (done task's build tree; code is on g15blx02 branch
  ttp/t272-...) and /var/tmp/fasth3/cache/tt-metal-cache (29 GB plain JIT cache of finished LTX tasks, last write Oct 8).
- off-s0 and on-s0 specs now -t 600, pytest 560, warm deadline 520 (cold JIT); the rest stay -t 400.
- Chain restarted: ttp detach chain400b (run 1534), same chain.log, ends "T400_DONE <rc>".
