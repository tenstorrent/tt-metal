# t842: CI on draft PR 66703's final head

State at 19:35 PST 2026-11-27 (run 3316): both CI runs have ended and the one failure is triaged.

- PR: https://github.com/tenstorrent/tt-metal/pull/66703 (draft, open). Published head
  1b93111a0417. No commit was added by this task.
- CI on 1b93111a0417:
  - static checks: success, https://github.com/tenstorrent/tt-metal/actions/runs/46036187224
  - PR Gate (dispatched 17:28 PST): success, 9 jobs passed, the rest skipped,
    https://github.com/tenstorrent/tt-metal/actions/runs/46093259820
  - (Tier 1) Models Unit Tests, model=minimax-h3 (dispatched 17:28 PST): failure,
    https://github.com/tenstorrent/tt-metal/actions/runs/46093269520
    - "TT-DiT MiniMax-H3 component unit tests [bh_sc1]": success
    - "Minimax H3 Memory Test [wh_llmbox]": failure after 4 minutes (17:39-17:43 PST), job
      https://github.com/tenstorrent/tt-metal/actions/runs/46093269520/job/140821615235
  - Skipped on the draft's pull_request event: PR Gate 46036187547, Merge Gate 46036187741,
    LLK perf gate 46036187514 (expected; not failures).
- 2 of at most 3 CI runs used. The third is kept for after main's fix (below).

## Triage of "Minimax H3 Memory Test [wh_llmbox]": not ours, main fails the same job

Both tests in the job fail with the same line (log saved as `ci-logs/job-140821615235.log`):

    OSError: [Errno 30] Read-only file system:
    '/mnt/MLPerf/huggingface/tt_dit_cache/MiniMaxAI/MiniMax-H3/minimax-h3/vision_tower'

The warm-up loads the Qwen3-VL vision tower through the weights cache
(`_prepare_vision_tower` -> `residency.load` -> `utils/cache.py load_model`). The shared CI
cache has no `vision_tower/TP4_0_SP8_1_mesh4x8_bf16` entry, so the load converts the weights and
tries to write them; the job mounts /mnt/MLPerf read-only, so the write fails. That load path came
with main's #66950 (c947577e109, "Add device residency manager for tt_dit", 11-25 20:46 PST). The
PR touches neither the cache, the vision tower nor the mount: it only caps torch threads inside
`MiniMaxH3Pipeline.__call__`.

The same job fails on main's own scheduled Tier 1 runs and on our other PR branch, each in 4 to 7
minutes:

| run | branch, sha | job | result |
| --- | --- | --- | --- |
| 46060941920 (schedule, 12:03 PST 11-27) | main 698a59b165ad | 140718790712 | failure, 12:13-12:20 PST |
| 45937701396 (schedule, 20:03 PST 11-26) | main ce7d111b5cdd | 140307841108 | failure, 20:33-20:38 PST |
| 46053043562 (dispatch, 10:55 PST 11-27) | ttp/t711-... 80b3cbcb1f3e | 140692660502 | failure, 11:05-11:10 PST |
| 46093269520 (dispatch, 17:28 PST 11-27) | this PR 1b93111a0417 | 140821615235 | failure, 17:39-17:43 PST |

A branch `autotriage/minimax-h3-vision-cache-1127` exists upstream with a successful Tier 1 run
(45968958776, 00:51 PST 11-27): somebody is already on it. The entry's test docstring says a cache
miss needs a dispatch with mlperf-read-only=false to populate the shared tree; that write to
shared CI storage is the test owner's (models team), not this task's.

A rerun now would fail the same way, so the third CI run is not spent. Left: once main's
scheduled Tier 1 run shows this job green, merge main in if the fix is in code (never rebase) and
dispatch '(Tier 1) Models Unit Tests' with model=minimax-h3 once more.
`tt-project/t842/main-memtest-probe.sh` is the model-free start gate for that: exit 0 once the job
concluded success in main's latest completed scheduled Tier 1 run (it keeps the judged run in
`main-memtest.state` and looks for a newer one every 3 h).

The PR description got a "CI" section with these results at 19:33 PST (`pr-body-new.md` is the
text sent). The PR is a draft with no reviewer requested. The two job logs are in `ci-logs/`
(not in git).

## Reads that work on the workstation gh route

The first call queues the read and exits 75; the same call a minute or two later prints the
answer, once.

    ttp gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs/<run>/jobs?per_page=100" --jq '.jobs[] | [.id, .name, .status, (.conclusion // "")] | @tsv'
    ttp gh-queue run -- api "repos/tenstorrent/tt-metal/actions/jobs/<job>/logs" > <file>

Do not wait with `ttp ci` here (upstream note ad4821cdf5e2e6c2): `ttp ci --branch` said "done"
while both runs were in progress, and `ttp ci --run <id>` cannot read a run on this route.
`tt-project/t842/ci-probe.sh` and `ci-finish.sh` were this task's model-free wait.
