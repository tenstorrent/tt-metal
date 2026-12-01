# t1097: one Tier 1 `model=dit-common` run on PR 66680's head a428516beb69

PR: https://github.com/tenstorrent/tt-metal/pull/66680 (draft, branch `ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre`).

## Before the dispatch (04:59-05:01 PST 12-01)

- `pr view 66680 --json headRefName,headRefOid,isDraft`: head a428516beb6914bfc6aa9f8e17bc8457fcc45194, draft true.
- `.github/workflows/models-t1-unit-tests.yaml` at that head: `workflow_dispatch` input `model`, type choice, `dit-common` is option line 29.
- Dispatched runs on that head before ours: only 46607724301 (`model=minimax-h3`, completed success, created 00:31 PST). No dit-common run queued or running.

## The one dispatch (05:01-05:02 PST 12-01)

- First try, 04:59 PST: `ttp gh-queue run -- workflow run ...` with the tool's stdin open hung for 2 min and was killed; it queued nothing (no `.q`, `.taken` or `.done` of it in `~/.tt-project/gh-outbox`). Cause: `workflow run` is in prguard's `STDIN_COMMANDS`, so `gh-queue run` reads stdin to its end before it queues. Every `workflow run` call here needs `</dev/null`.
- The dispatch, queued 05:01:59 PST (exit 75, key 8b34f335975e0d13f63d1eebd549b30f), answered 05:02:22 PST (rc 0):
  `ttp gh-queue run -- workflow run models-t1-unit-tests.yaml -R tenstorrent/tt-metal --ref ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre -f model=dit-common </dev/null`
  -> https://github.com/tenstorrent/tt-metal/actions/runs/46652176674 (run id 46652176674).
- This is the one run. NEVER dispatch again. The answer is kept for 24 h, so the same call again until 05:02 PST 12-02 only re-reads it; after that it would dispatch a second run.

## State at 05:08 PST 12-01

- Run 46652176674 is in progress: `resolve-skus`, `check-harbor` and the artifact metadata jobs ended success, `Build Release ubuntu 22.04` started 05:02:59 PST; the two test jobs ("TT-DiT common unit tests, shared amongst all models." [wh_n150] and [bh_quietbox_2]) are not listed yet.
- Main's newest scheduled run of the same workflow (read 05:05 PST): 46573192284 on main 32bf00314244 (20:05 PST 11-30), failure. Its dit-common jobs: 142393400777 [wh_n150] success (71 min); 142393400859 [bh_quietbox_2] failure after 117 min (the job limit is 115 min). The 4 scheduled runs before it (46501952683, 46350851215, 46304266527, 46223109440) are failures too. The next scheduled run starts 12:00 PST 12-01.
- So on main the [wh_n150] job now passes (it failed on 11-27 with the two tests main 6e05edfdd307 has since fixed), and [bh_quietbox_2] still fails.

## Main's reference: the failure lines (read 05:09-05:13 PST 12-01)

Scheduled run 46573192284 (https://github.com/tenstorrent/tt-metal/actions/runs/46573192284), main 32bf00314244:

- [wh_n150] job 142393400777, success. Its log ends `655 passed, 3755 skipped, 2 warnings in 3977.68s (1:06:17)`. Main has no `test_minimax_h3_shape_cache.py`: that file is this PR's.
- [bh_quietbox_2] job 142393400859, failure. Its annotations (`main-annotations-142393400859.tsv`):
  - `The action has timed out.` (117 min; the limit is 115).
  - `models/tt_dit/tests/unit/test_normalization.py` `test_group_norm[blackhole-8-input_shape5-1-fabric1d-mesh_device0]`: `RuntimeError: TT_FATAL @ /work/ttnn/cpp/ttnn/operations/normalization/groupnorm/groupnorm.cpp:322: channels_tile_aligned || row_major_sharded info: Invalid channel configuration: Number of channels (16) must be a multiple of the tile width (32) unless the input is ROW_MAJOR and sharded.`
- So a [bh_quietbox_2] failure in our run with these two lines is main's. Any other failed test is not shown by main's newest scheduled run.

Reading a job through the queue:

- Annotations (`check-runs/<job id>/annotations`): small, each failed test with its error line. `fetch.sh` saves them.
- Full log (`actions/jobs/<job id>/logs`): the 71 min [wh_n150] log came back whole (4.6 MB, 36,051 lines; test lines read `<time> models/tt_dit/tests/unit/<file>::<test> ` then `<time> PASSED`). The 117 min [bh_quietbox_2] log did not: `gh timed out after 120s on the workstation` (rc 124), and it held the queue's batch for 2 min. Do not ask for a [bh_quietbox_2] log again.

## The wait

- Probe: `bash /home/smarton/fasth3/tt-metal/tt-project/t1097/ci-probe.sh` (about 30 s; exit 0 once run 46652176674 completed, or after 11:00 PST 12-01 whatever its state, so a stuck run or a dead gh route still wakes the task; 1 otherwise). On completion it writes `run.tsv` (id, status, conclusion, head sha, updated). It does not run `fetch.sh` (2-3 min, too long for a probe).
- Expected end: about 07:30 PST (build, then 71 min and up to 115 min of tests in parallel); conservative 11:00 PST.
- If the wake came from the deadline (no `run.tsv`, or the run not completed): do not dispatch again. Read the run once (`ttp gh-queue run -- run view 46652176674 -R tenstorrent/tt-metal --json status,conclusion,jobs </dev/null`), say what is stuck, and wait again with a later deadline in the probe, or report a cancelled or stuck run as the result.

## Next step (the wake) - done, see Result below

1. `bash tt-project/t1097/fetch.sh` (2-3 min; again until it exits 0). It writes `jobs.tsv` (our run), `main-runs.tsv`, `main-run.id` and `main-jobs.tsv` (main's newest completed scheduled run and its dit-common jobs), `annotations-<job id>.tsv` (each dit-common test job of our run) and `main-annotations-<job id>.tsv` (main's dit-common jobs that did not end success; 142393400859's is here already). If main's newest completed scheduled run is no longer 46573192284, use the new one: the spec says main's newest.
2. Count the jobs of `jobs.tsv`: passed, skipped, failed. For each failed dit-common job set the `failure` rows of its annotations beside main's job of the same name. A failure main's job also shows is main's: name the test and stop there. One main's does not show: quote its annotation line (the error line); if the annotation is not enough, the [wh_n150] log can be read (`ttp gh-queue run -- api repos/tenstorrent/tt-metal/actions/jobs/<id>/logs </dev/null > file`, exit 75 first, the same call again after a minute).
3. Did the PR's 3 tests run? In the [wh_n150] log: `grep -a -A6 'test_minimax_h3_shape_cache.py::' file | grep -a -E 'shape_cache|PASSED|FAILED|SKIPPED'`. On [bh_quietbox_2] only the annotations can say (no failure row naming the file); if that job timed out, say in the description that its log could not be read and what is known.
4. Copy `../t1096/pr-66680-description.md` to this folder, replace the "Not run on this head" bullet of 'Tests' with the result (run URL, jobs passed, skipped, failed, whose each failure is), keep the ending (`🤖 Generated with ...` and `[Authored by AI]`), apply with `ttp gh-queue run -- pr edit 66680 -R tenstorrent/tt-metal --body-file - < file`, then read the live body back (`pr view 66680 -R tenstorrent/tt-metal --json body --jq .body </dev/null`) and diff it. Check first that the PR's head is still a428516beb69 and it is still a draft.
5. `tp-commit` this folder's files; `tp-commit --check`; result.json with the run URL, the counts, each failure with its owner, the new 'Tests' lines; `no_push`.

## Result (07:12-07:40 PST 12-01)

[Run 46652176674](https://github.com/tenstorrent/tt-metal/actions/runs/46652176674) ended 07:10 PST: failure.
18 jobs: 7 passed, 9 skipped, 2 failed (`jobs.tsv`). On the head's 136 check runs these two are the only
failures (`checks.tsv`); the one the watcher saw at 06:40 PST is the `[wh_n150]` job.

- `[wh_n150]` [job 142665439619](https://github.com/tenstorrent/tt-metal/actions/runs/46652176674/job/142665439619),
  05:13-05:15 PST: infrastructure, no test ran. Runner `tt-metal-ci-vm-170` failed in step 2 "Set up runner";
  the test step is `skipped` (`job-142665439619.json`). Log lines (`log-142665439619.txt`, 172-197):
  `Failed to mount Mount Weka filesystem MLPerf.` / `error: Another client container is already attached to the
  target cluster` / `Job failed. See "journalctl -xe" for details.` / `##[error]Process completed with exit code 1.`
  / `##[error]Value cannot be null. (Parameter 'ContainerId')`. Main's same job in
  [run 46573192284](https://github.com/tenstorrent/tt-metal/actions/runs/46573192284) (job 142393400777) passed:
  655 passed, 3755 skipped. So this is neither main's nor the change's; it needs a re-run (not done here: the
  task's one run is used).
- `[bh_quietbox_2]` [job 142665439704](https://github.com/tenstorrent/tt-metal/actions/runs/46652176674/job/142665439704),
  05:13-07:10 PST: main's. The same two failure lines as main's job 142393400859 in run 46573192284:
  `The action has timed out.` (test step 115 min) and `test_group_norm[blackhole-8-input_shape5-1-fabric1d-mesh_device0]`
  `RuntimeError: TT_FATAL @ /work/ttnn/cpp/ttnn/operations/normalization/groupnorm/groupnorm.cpp:322`
  (`annotations-142665439704.tsv`, `main-annotations-142393400859.tsv`).
- The 3 new tests (`test_minimax_h3_shape_cache.py`): CI has not shown them run. `[wh_n150]` ran no test. On
  `[bh_quietbox_2]` they were collected (4413 items against main's 4410) but the parts of the log read (first
  14 min, last 38 min; `bh-log-extract.txt`) do not name them, the job timed out inside
  `test_ring_joint_attention.py`, and no failure annotation names them. pytest orders this folder by device
  fixture group, not by file name, so the file's place in the alphabet says nothing.

Description: rewritten to 295 prose words, because today's body guard caps a PR body at 300 words and refuses
`run <id>` text (the live one had 1210 words and one such ref). Dropped: the 'Merge with main' section (one
sentence kept), the per-check lists of the 'Tests' section and most of 'Evidence'. Applied 07:36 PST, read
back 07:37 PST: same as `pr-66680-description.md`; head a428516beb69, draft, no reviewer (`readback.json`).

Lesson, log reads over the queue: a ranged read of a job log is slow on the workstation (500 KB took about
2 min; 700 KB and 1.6 MB ranges hit its 120 s limit) and the calls run one after another, so my four 1.6 MB
reads held the queue's batch from 07:17 to 07:26 PST with other tasks' calls behind them, and two more reads
took 07:28-07:32 PST. Ask for 100 KB or less, one at a time; for a pass count read only the log's last range
(the pytest summary line). The two raw parts are in the run folder (state/runs/3983), not in git.

Left: one re-run for `[wh_n150]` (follow-up in the hand-off).
