# t842: CI on draft PR 66703's final head

State at 17:37 PST 2026-11-27 (run 3269).

- PR: https://github.com/tenstorrent/tt-metal/pull/66703 (draft, open). Published head
  1b93111a0417. Main at 75db82b5c57e added nothing under `models/tt_dit`, where all 3 PR files
  live: no merge needed.
- The workstation's gh route now takes `gh workflow run` with `-f key=value` (bridge on 0.2.1646);
  upstream note 71cf256f840c452d is acked and closed.
- CI on 1b93111a0417:
  - static checks: success, https://github.com/tenstorrent/tt-metal/actions/runs/46036187224
  - PR Gate (dispatched 17:28 PST): https://github.com/tenstorrent/tt-metal/actions/runs/46093259820
  - (Tier 1) Models Unit Tests, model=minimax-h3 (dispatched 17:28 PST):
    https://github.com/tenstorrent/tt-metal/actions/runs/46093269520
    Its two test jobs: "Minimax H3 Memory Test" (wh_llmbox, up to 180 min) and
    "TT-DiT MiniMax-H3 component unit tests" (bh_sc1).
  - Both were in progress at 17:35 PST.
  - Skipped on the draft's pull_request event: PR Gate 46036187547, Merge Gate 46036187741,
    LLK perf gate 46036187514 (expected; not failures).
- 2 of at most 3 CI runs used. Never dispatch either again unless a fix commit needs its one rerun.

The wait (model-free):

- `tt-project/t842/ci-probe.sh` is the `retry_when`: one read of both runs' states; exit 0 once
  both have ended, 1 while one runs, 75 while the read is queued for the workstation.
- `tt-project/t842/ci-finish.sh` is the `on_pass_cmd`: it reads both runs' conclusions and job
  lists and writes the `done` hand-off only when both runs concluded success, every job passed or
  was skipped and both minimax-h3 test jobs passed. Anything else exits 1 with the job tables,
  which wakes the task to triage.

Do not wait with `ttp ci` here (reported upstream): on the workstation gh route
`ttp ci --branch` said "done: 86 checks on 1b93111a0417 completed" while both runs were in
progress, and `ttp ci --run <id>` never passes because `gh run view` is not on the route's
allowlist. These reads work (the first call queues the read and exits 75; the same call a few
minutes later prints the answer, once):

    ttp gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs/46093259820/jobs?per_page=100" --jq '.jobs[] | [.id, .name, .status, (.conclusion // "")] | @tsv'
    ttp gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs/46093269520/jobs?per_page=100" --jq '.jobs[] | [.id, .name, .status, (.conclusion // "")] | @tsv'

If a job failed: triage it against main's latest run of the same job. Ours gets a fix as a new
commit on the branch (`ttp checks`, `ttp push --own --detach`) and one rerun; main's own or a flaky
one is named with the main run that shows it. Never Tier 1 without `model`; never a perf workflow;
the PR stays a draft. #833's plan also told sulphur the result:
`ttp note --reply 838abb69bbf8079e "<head, CI result>"`.
