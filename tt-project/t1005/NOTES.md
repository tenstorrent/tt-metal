# t1005: Tier 1 minimax-h3 run on draft PR 66680

- 00:30 PST 12-01: main's Minimax H3 Memory Test passed (scheduled run 46573192284). Merged main (6e05edfdd307) into the branch cleanly: head a428516beb69, pushed with `ttp push --own`.
- Host tests of the PR's 3 new tests, exact ids, passed on that head (3 passed). The root checkout's compiled ttnn is stale, so the run used a temp copy of the branch's ttnn Python files, t926's compiled library and `--noconftest`, with the unavailable `CompiledProgram` import stubbed.
- `gh workflow run models-t1-unit-tests.yaml --ref <branch> -f model=minimax-h3` queued once for the workstation (00:3x PST). Do not queue it again.
- Next: wait on ci-probe.sh (exit 0 when the dispatched run has ended), then read each job and compare with main's newest scheduled run.
