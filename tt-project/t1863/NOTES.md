# t1863 notes
Done (no device job, no push):
- 1 send.sh collect waits for the rc file to be final (grace, default 30 s) before booking 137; test: templates/broker-box/test-collect.sh (PASSED, 11 checks, ~14 s). Harness commit 87377501.
- 2 send.sh usage has the detach form and the proof line. Same commit.
- 3 h3-host-tests.sh lists test_minimax_h3_shape_cache.py. Harness commit 5c168a20.
- 4 t1851/patch1851.py clones the noise rows at the draw (noise_clone_s), hash after the clip; head comment says seed 42 video row must read 3fde982783. Commit b510f0e2f369 (fasth3-opt).
Open: item 3's check run `ttp checks --target origin/ltx-rt --worktree tt-project/worktrees/t1863-ltxrt --fresh` (run 7276, output tt-project/state/runs/7276/checks.out, log checks.log). It waits while a live stream holds blx04.
Next: when `ttp checks --result tt-project/state/runs/7276` passes, grep checks.log for test_minimax_h3_shape_cache (31 passed). Then `git worktree remove tt-project/worktrees/t1863-ltxrt`.
