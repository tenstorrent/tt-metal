# t1103: the one re-run of the Tier 1 dit-common [wh_n150] job on PR 66680's head a428516beb69

PR: https://github.com/tenstorrent/tt-metal/pull/66680 (draft, branch `ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre`).
Before it: `../t1097/NOTES.md` (attempt 1 of the run; main's reference lines).

## Before the re-run (08:16-08:18 PST 12-01)

- `pr view 66680 --json headRefName,headRefOid,isDraft,reviewRequests,state`: head
  a428516beb6914bfc6aa9f8e17bc8457fcc45194 (unchanged), draft true, no review request, open.
- Run 46652176674: completed/failure, attempt 1. Nobody had re-run it.

## The one re-run (08:19 PST 12-01). NEVER re-run or dispatch again.

- The spec's first form, `run rerun 46652176674 -R tenstorrent/tt-metal --job 142665439619`, was refused by
  the harness guard before it reached GitHub (08:17 PST): "`--job` is not allowed here (only an optional
  --failed)" (`ghqueue._rerun`). Nothing was queued.
- The spec's fallback, `workflow run models-t1-unit-tests.yaml ... -f model=dit-common`, is word for word the
  call #1097 made at 05:01 PST. The queue keeps a write's answer 24 h under a key made of the call's words
  (`~/.tt-project/gh-outbox/8b34f335975e0d13f63d1eebd549b30f.done`, checked 08:18 PST), so that call would
  only hand back run 46652176674's URL and dispatch nothing until 05:02 PST 12-02. Not used.
- Used instead, the form the guard allows: `ttp gh-queue run -- run rerun 46652176674 -R tenstorrent/tt-metal
  --failed </dev/null`, queued 08:19:01 PST, answered 08:19:28 PST with rc 0 (`rerun.out`). It re-runs the
  run's two failed jobs with attempt 1's build: no rebuild, 2 jobs against the dispatch's 7. The
  `[bh_quietbox_2]` job runs again with it (the dispatch would have run it too); it is expected to fail as on
  main (115 min limit, `test_group_norm`).
- Attempt 2 (`jobs-attempt2-at-start.tsv`, read 08:20 PST), both started 08:19:29 PST:
  - `[wh_n150]` job 142793593658 on runner `tt-metal-ci-vm-149` (attempt 1's was `tt-metal-ci-vm-170`):
    https://github.com/tenstorrent/tt-metal/actions/runs/46652176674/job/142793593658
  - `[bh_quietbox_2]` job 142793593309 on runner `qb2-120-p05t09`:
    https://github.com/tenstorrent/tt-metal/actions/runs/46652176674/job/142793593309

- Read 08:26 PST: on attempt 2 the `[wh_n150]` job passed "Set up runner" (the step that failed on attempt 1)
  at 08:22 PST and its test step started about 08:25 PST. So tests do run this time.

## The wait

- Probe: `bash /home/smarton/fasth3/tt-metal/tt-project/t1103/ci-probe.sh` (about 40 s, writes nothing; exit 0
  once the run's attempt 2 completed, or after 11:30 PST 12-01 whatever its state; 1 otherwise; before
  09:25 PST it asks the queue nothing). Tested 08:20 and 08:31 PST: `attempt 2: in_progress/`, exit 1.
- It waits for the whole attempt, not only `[wh_n150]`, so the description is written once with both jobs'
  final results. Expected: `[wh_n150]` about 09:35 PST (71 min on main), `[bh_quietbox_2]` and so the run
  about 10:17 PST (cut at 115 min); conservative 11:30 PST.
- If the wake came from the deadline with the run not completed: do not re-run. Read the run once, say what
  is stuck; if `[wh_n150]` has ended, go on with its result and describe `[bh_quietbox_2]` as still running.

## Next step (the wake)

1. `bash tt-project/t1103/fetch.sh` (1 min for the small reads, tested 08:28 PST into a scratch folder, plus
   the log tail; again until it exits 0). It writes `run.tsv`,
   `jobs.tsv`, `job-<id>.json` and `annotations-<id>.tsv` of the two test jobs, `pr-head.json`, and
   `log-tail-142793593658.txt`: ONE ranged read of the `[wh_n150]` log's last 100 KB. Never a larger range,
   never the `[bh_quietbox_2]` log.
2. Judge:
   - `[wh_n150]` success and the summary line reads `658 passed, 3755 skipped`: the 3 new tests passed in CI
     (main's same job: 655 passed, 3755 skipped; the head collects 4413 items against main's 4410).
   - `[wh_n150]` failed in "Set up runner" again (test step `skipped`): say so and stop; no second re-run.
   - `[wh_n150]` failed in its test step: its annotations name each failed test. One main's job does not show
     is the change's own: quote the line, follow-up 'fix: PR 66680 <check name> on head a428516beb69'.
   - `[bh_quietbox_2]`: set its annotations beside `../t1097/main-annotations-142393400859.tsv` (`The action
     has timed out.` and `test_group_norm[blackhole-8-input_shape5-1-fabric1d-mesh_device0]`). The same two:
     main's. Any other failure row: quote it and name the same follow-up.
3. Description: for the pass case `pr-66680-description.pass-draft.md` is ready (287 prose words; only the
   'Tests' section differs from `../t1097/pr-66680-description.md`): check its numbers against the files,
   copy it to `pr-66680-description.md`, `bash tt-project/t1103/bodycheck.sh <file>` (the guard's cap is 300
   prose words; no 'run <id>' text), check `pr-head.json` still says head a428516beb69 and draft, then
   `ttp gh-queue run -- pr edit 66680 -R tenstorrent/tt-metal --body-file - < file` (exit 75, the same call
   again), read back with `ttp gh-queue run -- pr view 66680 -R tenstorrent/tt-metal --json
   body,headRefOid,isDraft,reviewRequests </dev/null > readback.json` and compare the body.
4. `tt-project/harness/bin/tp-commit "tt-project: t1103 ..." tt-project/t1103/<files>`; `tp-commit --check`;
   result.json (`no_push`, cells rerun, result, description).
   In the final hand-off also: `context_gaps` (the guard allows `run rerun` only with `--failed`; an identical
   `workflow run` call within 24 h hands back the earlier run's URL with rc 0 and dispatches nothing) and one
   follow-up titled `upstream: gh-queue hands a repeated 'workflow run' its 24 h old answer as if it had
   dispatched` (say so on stderr, or give `gh-queue run` a way to ask for a new dispatch).

## Result (read 10:18-10:22 PST 12-01). Task finished: nothing is left to run.

- Attempt 2 of run 46652176674 ended 10:16 PST: completed/failure (`run.tsv`, `jobs.tsv`), head a428516beb69.
- `[wh_n150]` job 142793593658 (runner `tt-metal-ci-vm-149`): **success**, 08:19-09:29 PST; every step passed,
  the test step ran 08:24-09:29 PST (`job-142793593658.json`). Log: `collected 4413 items`,
  `658 passed, 3755 skipped, 2 warnings in 3874.22s (1:04:34)`, and the 3 new tests each on a `PASSED` line
  (`new-tests-lines.txt`). Main's same job: 655 passed, 3755 skipped. Annotations: warnings only.
  So the 3 new shape-cache tests passed in CI on the PR's head.
- `[bh_quietbox_2]` job 142793593309: failure as on main. Its test step ran 08:21-10:16 PST (115 min, cut);
  its two failure annotations are the two in `../t1097/main-annotations-142393400859.tsv`: `The action has
  timed out.` and `test_group_norm[blackhole-8-input_shape5-1-fabric1d-mesh_device0]` (`TT_FATAL` at
  `groupnorm.cpp:322`). No other failure row. Not the change's.
- The log read: the `Range: bytes=-100000` header was not honoured (HTTP 200, Content-Length 4590045): the one
  read returned the whole 4.6 MB log. `log-tail-142793593658.txt` keeps its headers and last 12 KB only.
- Description: `pr-66680-description.md` (the pass draft unchanged; 287 prose words, `bodycheck.sh` ok). Before
  the edit the live body was word for word `../t1097/pr-66680-description.md` (`before.json`). Applied with
  `pr edit 66680 --body-file -` at 10:20 PST (`edit.out`); read back 10:22 PST (`readback.json`): the live body
  equals the file, head a428516beb69, draft, no review request, open.
- No follow-up fix is needed: no failure is the change's own.
- The kept 12 KB tail starts after the pytest summary line (job clean-up steps only). The summary line and the
  3 `PASSED` lines are in `new-tests-lines.txt`, copied from `fetch.sh`'s output on the whole log; the whole log
  stays at the job's link.
