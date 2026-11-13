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
