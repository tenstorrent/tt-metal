# t646 notes (PR-2b 65295: #645's conv3d fused-residual fit fallback)

Worktree tt-project/worktrees/t646, branch ttp/t646-pr-2b-65295-port-645-s-conv3d-fused-resi, head ebd707f4019 =
#645's 7e3e32abbc7 cherry-picked (clean) onto PR head c82af820e5f; the test docstring and the commit message were edited:
this branch's reader handles halo without the shard (reader_vol2col.cpp:440), so without the fix it would silently
drop to the direct path rather than crash. clang-format clean. Not pushed (the review publishes it to the PR branch).

Running (run 2534): build646 (Release, 24 cores), then cpu646.sh (exact CPU ids + collect-only of test_conv3d_residual.py).
Next: read state/runs/2534/cpu646.log; `ttp checks`; edit the "Build and tests" lines in t646/body.md (new head, commands);
`ttp gh-queue run -- pr edit 65295 --repo tenstorrent/tt-metal --body-file t646/body.md` (exit 75 = queued, re-ask later).
Title already lists all three options; keep it.
