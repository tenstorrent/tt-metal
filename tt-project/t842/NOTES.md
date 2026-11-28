# t842: CI on draft PR 66703's final head

State at 17:40 PST 2026-11-27 (run 3269).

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
  - Skipped on the draft's pull_request event: PR Gate 46036187547, Merge Gate 46036187741,
    LLK perf gate 46036187514 (expected; not failures).
- 2 of at most 3 CI runs used. Never dispatch either again unless a fix commit needs its one rerun.

Next step, once both runs have ended (from a worktree of the PR branch):

    B=ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap
    ttp ci --repo tenstorrent/tt-metal --branch $B --no-hang     # exit 75 = read queued, run again
    ttp gh-queue run -- run view 46093259820 --repo tenstorrent/tt-metal --json conclusion,jobs
    ttp gh-queue run -- run view 46093269520 --repo tenstorrent/tt-metal --json conclusion,jobs

Triage each failed job against main's latest run of the same job: ours gets a fix as a new commit
on the branch (`ttp push --own --detach`) and one rerun; main's own or a flaky one is named with the
main run that shows it. Then tell sulphur the result:
`ttp note --reply 838abb69bbf8079e "<head, CI result>"`. Never Tier 1 without `model`; never a perf
workflow; the PR stays a draft.
