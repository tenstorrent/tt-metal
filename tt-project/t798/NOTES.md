# Task 798 notes (PR 66703: merge main, re-test, hand to review)

State at 01:05 PST 2026-11-27 (run 3019).

## Done
- Worktree `tt-project/worktrees/t798`, branch `ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap`.
- Merge commit `31ec69e3a220e8798e255b529a8522b303253ea7`: parents `4dd213821298` (old PR head, still the
  head on origin) and main `4212b8a95a88`. Not published.
- One conflict, `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`: kept the PR's comment and
  `_CALL_TORCH_THREADS = 8`, then main's `class MiniMaxH3Pipeline(PipelineAPIMixin):`. The import and the
  `@cap_torch_threads(_CALL_TORCH_THREADS)` decorator on `__call__` merged by themselves.
- Main has no thread setting on `__call__`. Its half-the-CPUs caps on `build_vsa_geometry` and
  `VSAPrepass.update` (#66767) only lower, so they stay as they are.
- Tests on the merged tree: `test_torch_threads.py` 10 passed, `test_minimax_h3_hyperflow.py` 24 passed
  (34 passed in 7.03 s). pre-commit on the 3 PR files: all hooks passed.
- PR description for the new head: `tt-project/t798/pr-66703-description.md`.
- Ponytail review (fresh opus subagent): no block findings.

## Test command (this branch's Python, task 701's ttnn build)
```
T=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t701
env PYTHONPATH=$PWD:$T/ttnn:$T/tools LD_LIBRARY_PATH=$T/build_Release/lib TT_METAL_HOME=$T TTP_NO_DEVICE=1 \
  PYTHONDONTWRITEBYTECODE=1 /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. \
  --confcutdir=. -q -p no:cacheprovider models/tt_dit/tests/unit/test_torch_threads.py \
  models/tt_dit/tests/unit/test_minimax_h3_hyperflow.py
```

## What holds it
`ttp checks` stops before any check: "ttp push refused: commit 416d26c84000
(.github/scripts/test_llk_pr_review.py) holds a private key shape". That commit is tt-metal main's own
#66231 (a test string with a key header line, no key). The harness's early leak scan reads the main
commits a merge brings in. Never rewrite that commit. Same fault as task 797's upstream note
`aa17ecfd98b657a0`; no second note was filed. `ttp push --own` runs the same scan, so the review could
not publish either.

## Next step (once `ttp upstream --fixed aa17ecfd98b657a0` passes)
1. In the worktree: `git fetch origin main` and `git merge-tree --write-tree HEAD origin/main`. Only if it
   reports a conflict, merge main again (a merge commit, no rebase) and re-run the tests above.
2. `ttp checks --detach -- "<the test command above, with absolute paths>"`, then
   `ttp checks --result $TTP_RUN_DIR`.
3. Hand off done for the independent review, which publishes with `ttp push --own --detach`.

## Follow-ups to list in the done hand-off (after the publish)
- Update the PR description from `pr-66703-description.md` (fix the head sha if the review adds commits).
- Dispatch once each on the new head, at most 3 runs, never a perf or benchmark workflow: `PR Gate`
  (.github/workflows/pr-gate.yaml) and `(Tier 1) Models Unit Tests`
  (.github/workflows/models-t1-unit-tests.yaml) with model `minimax-h3`.
- Wait with `ttp ci`; triage failures against main.
- Then `ttp note --reply 838abb69bbf8079e "<new head, CI state>"` to sulphur.
- The PR stays a draft: no `gh pr ready`, no reviewer requests.

## State at 07:20 PST 2026-11-27 (run 3118)
- `ttp checks` no longer stops at the key-shape scan (harness 0.2.1635; note `aa17ecfd98b657a0` is still
  open, no fix recorded). Detached checks started on head `31ec69e3a220`, run dir `state/runs/3118`;
  result: `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/3118`.
- origin/main is now `af1ab71e15da`, 29 commits past the merged `4212b8a95a88`. None touches
  `models/tt_dit/`, so the head still merges cleanly; no second merge made.
- `ttp push --own` was not tried (the review publishes); whether its scan still refuses is not known.
