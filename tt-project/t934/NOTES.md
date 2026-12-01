# t934: the one last Tier 1 minimax-h3 run on draft PR 66703

State at 01:10 PST 2026-12-01 (run 3925): the run is NOT dispatched. 2 of 3 CI runs used.

- PR: https://github.com/tenstorrent/tt-metal/pull/66703 (draft). Remote head of its branch
  `ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap`: still 1b93111a0417.
- Head to publish: aee545deaf5a49a3092b3e8e9d4e265b8170ce70 on local branch
  `ttp/t934-draft-pr-66703-one-last-tier-1-minimax-h` (main merged at 32bf00314244, no conflict;
  the PR's own diff unchanged). Never add a commit to that branch: the PR branch may only move to
  the exact head the review passed. It never goes to ltx-rt.
- Why it is not published: #934 carries the label `untrusted_input`, so its run may move the PR
  branch only to a head an independent review of #934 passed
  (`harness/runtime/ttp/untrusted.py`, `reviewed_pr_pushes`). Run 3925 read no gh or CI data
  before `ttp push --own --detach` and was refused all the same (exit 6,
  `state/pushes/t934-20261201-084433-1273184.log`). Run 3921's hand-off proposed a `continue:` hop
  that carried the change, which the daemon counts as a split: no review, so no reviewed head.
- Route: #934 hands off `done` with no `continue:` hop. Its review publishes aee545deaf5a onto
  the PR branch with `ttp push --own --detach` if it passes.

## Next, once `git ls-remote origin refs/heads/ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap` shows aee545deaf5a

1. Dispatch once (the task needs the coordinator's `untrusted_write` label for this gh write):
   `gh workflow run models-t1-unit-tests.yaml -R tenstorrent/tt-metal --ref ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap -f model=minimax-h3`.
   The first call queues (exit 75); the same call again returns its answer once; never issue it
   after an answer. This is the third and last CI run allowed on this PR.
2. Wait model-free: `retry_when` `bash tt-project/t934/ci-probe.sh` (exit 0 once the dispatched
   Tier 1 run on aee545deaf5a has ended; it finds the run by head sha, event and workflow file).
   The Memory Test took 52 min on main's fix branch.
3. Read the run's jobs (`gh api repos/tenstorrent/tt-metal/actions/runs/<id>/jobs?per_page=100`),
   report each job's result, and bring the PR description's CI section up to date
   (`tt-project/t842/pr-body-new.md` is the text now on the PR).

If the review publishes another head than aee545deaf5a, pass that sha to `ci-probe.sh`.
