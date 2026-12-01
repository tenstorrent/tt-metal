# Task #1089: the last Tier 1 minimax-h3 run on draft PR 66703

PR: https://github.com/tenstorrent/tt-metal/pull/66703 (draft; stays a draft)
Branch: `ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap`, head aee545deaf5a49a3092b3e8e9d4e265b8170ce70

## State after run 3949 (03:07-04:00 PST 2026-12-01)

- Step 1 passed: `git ls-remote origin refs/heads/ttp/t726-...` shows aee545deaf5a.
- No Tier 1 run exists on that head (`tt-project/t934/ci-probe.sh`: "not listed yet", 03:20 PST).
- Step 2 is NOT done. The one call
  `gh workflow run models-t1-unit-tests.yaml -R tenstorrent/tt-metal --ref ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap -f model=minimax-h3`
  was refused on this host, before it reached the workstation queue (rc 1):
  `gh (tt-project): refused: 'ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap' is not the head of an open PR this project owns in tenstorrent/tt-metal`
  Nothing was queued, so the third run is still unused (2 of 3 used).
- Cause (harness runtime `ttp/prbabysit.py`, `guard`): a dispatch passes only when
  1. the ref is the branch of an open PR in the project's owned-PR record. Only the `pr-watch`
     schedule's sweep writes that record, and `pr-watch` is off since 2026-11-10 (its note: gh was
     logged out on blx04 in the 11-08 cleanup), so PR 66703 (opened later) is not in it;
  2. the workflow is listed in config `pr_babysit.dispatch` for the repo. It is `{}` now, so the
     next check would refuse as well.
- Filed for the coordinator (order #494): two `missing-entry` notes, one for
  `pr_babysit.dispatch` = `{"tenstorrent/tt-metal": ["models-t1-unit-tests.yaml"]}`, one for switching
  `pr-watch` on.
- Not used: `ttp gh-queue run -- workflow run ...` (task #842's route on 11-27). It skips the guard
  above; this task's spec names only `gh workflow run`, so that route needs the coordinator's word.

## Next step

1. `bash tt-project/t1089/guard-probe.sh` exits 0 once both entries are in (local, read-only).
2. Then issue the dispatch call above once (exit 75 = queued: the same call again returns the
   answer; never issue it again after an answer).
3. Wait with `bash /home/smarton/fasth3/tt-metal/tt-project/t934/ci-probe.sh` (reads the newest
   Tier 1 workflow_dispatch run on aee545deaf5a; exit 0 once it completed). The Memory Test took
   52 min on main's fix branch.
4. Read the jobs (`gh api "repos/tenstorrent/tt-metal/actions/runs/<id>/jobs?per_page=100"`), report
   run id, URL, each job's result, what fails and whose failure it is, and update the PR
   description's CI section (current text: `tt-project/t842/pr-body-new.md`), keeping its closing lines.

## Run 3939 (the earlier run of this task)

It lasted about 20 s and was stopped by a shutdown (exit.json: rc 143, "stopped": "shutdown"). Its
two reads outside the task folders (a `find` under `~/.tt-project`, an `ls` of `~/.claude/plugins`,
both killed, exit 137) changed nothing; it made no gh call and no dispatch.
