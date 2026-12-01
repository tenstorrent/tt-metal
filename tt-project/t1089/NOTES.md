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

## Run 3956 (03:46-04:00 PST 2026-12-01): the coordinator's 03:40 PST answer and the read pass

Coordinator: `pr_babysit.dispatch` now lists `models-t1-unit-tests.yaml` for tenstorrent/tt-metal
(checked: `ttp config FastH3 pr_babysit`). pr-watch stays off: gh stays logged out on this host
(the 11-08 cleanup), and a sweep over every open PR would queue fix rounds on the seven stopped LTX
drafts. Order: read the harness runtime once and say whether PR 66703 can be recorded as ours
without a full sweep. Answer: no. Paths below are under `tt-project/harness/runtime/ttp/`.

- The guard owns a PR only through project kv `pr_babysit`: an entry with `open` true and `branch`
  equal to `--ref` (`prbabysit.py:63-65` `owned`, `:132-134` the refusal). `prguard.py:993-995` calls it.
- One writer of that record: `prbabysit.sweep` (`prbabysit.py:390`, `:415`; the only `set_kv(KEY` of
  that key in the runtime), called only from `watchers.watch_prs` (`watchers.py:928-929`), i.e. from
  a pr-watch run.
- pr-watch has no per-PR or per-branch scope and no exclude: it takes every task-named PR not last
  seen merged or closed (`watchers.py:113-125`, `:857`); `watchers.purview_extra` only adds PRs
  (`watchers.py:168-175`); the schedule payload carries timing keys only (`watchers.py:97-110`, `:341`).
- A sweep would not need a gh login (logged out with the workstation route it reads public PRs
  anonymously, `watchers.py:860-861`, `:892`, `:781-826`), but per PR it runs `_check_findings`
  (`watchers.py:930`, `:1231`) and `daemon.pr_findings_owner` then queues "Fix PR findings" tasks
  (`daemon.py:22919-22980`) with no per-PR exclude: the LTX drafts would get fix rounds.
- No `ttp` command records one PR: `cli.py` never names `prbabysit`, `pr_babysit` or `watch_prs`, has
  no kv command, and `ttp schedules run` refuses anything but a command schedule
  (`schednow.py:42-43`; pr-watch is kind `watcher`).
- The one path that reaches the workstation without the record is
  `ttp gh-queue run -- workflow run models-t1-unit-tests.yaml --repo tenstorrent/tt-metal --ref ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap -f model=minimax-h3`
  (`cli.py:3116-3129` -> `ghqueue.py:582-595`). It does not record the PR: it skips `prguard.check`
  (the ownership record, the `pr_babysit.dispatch` list, `no_post_prs`, the duplicate-run check and
  the `pr_dispatched` receipt). The workstation still checks the form, the policy and that the ref
  heads an open PR its gh user opened, not the default branch (`ghqueue.py:843-857`, `:268-302`).
  Not taken: it goes around the guard that refused, and the coordinator's answer did not order it.
- Handed off `blocked` with these cites and the follow-up `upstream: the CI dispatch guard needs a
  pr-watch record, which a host without a gh login cannot make while workers' gh goes through the
  workstation queue`. No gh call, no dispatch (2 of 3 used), no config or schedule change.

## Next step

1. The coordinator's word on the route: either the `ttp gh-queue run -- workflow run ...` call above
   for this one dispatch, or the harness fix (a way to record one PR), after which the spec's
   `gh workflow run ...` call passes the guard. `guard-probe.sh` is no longer the wait condition.
2. Issue the one dispatch once (exit 75 = queued: the same call again returns the answer; never
   issue it again after an answer). Before it, `bash tt-project/t934/ci-probe.sh` must still say
   "not listed yet" (no run on the head).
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
