# t842: CI on draft PR 66703's final head

State at 09:45 PST 2026-11-27.

- PR: https://github.com/tenstorrent/tt-metal/pull/66703 (draft, open; no comments, no reviews).
  Published head 1b93111a0417 (review of #833 pushed it). Main at 8141e91c5136 added nothing under
  `models/tt_dit`, where all 3 PR files live: no merge needed.
- CI on 1b93111a0417: static checks passed
  (https://github.com/tenstorrent/tt-metal/actions/runs/46036187224). PR Gate (46036187547), Merge Gate
  and LLK perf gate skipped on the draft's pull_request event.
- Both dispatches were sent once each through the gh route and refused on the user's workstation
  before gh ran (nothing was dispatched, 0 CI runs):
  "refused on the workstation: its bridge runs an older release (it reports no version) that does
  not take `gh workflow run` like this; update tt-project on the workstation (rerun its install
  line, docs/install.md, Update), then run `ttp bridge setup <box>` there to restart its gh-pull
  service on the new release, then retry (this host runs 0.2.1645)"
- blx04's side of upstream note 71cf256f840c452d works (it takes `-f model=minimax-h3`); the
  workstation's bridge is the part left. Regression recorded on that note.

Next step, once the workstation's bridge is updated (the user's step on his workstation), from a
worktree of the PR branch, each call once, then the same call again to read its answer:

    B=ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap
    ttp gh-queue run -- workflow run "PR Gate" --ref $B --repo tenstorrent/tt-metal
    ttp gh-queue run -- workflow run "(Tier 1) Models Unit Tests" --ref $B --repo tenstorrent/tt-metal -f model=minimax-h3

Then wait with `ttp ci --repo tenstorrent/tt-metal --branch $B --no-hang` and triage each failure
against main's latest run of the same job. Never Tier 1 without `model`; never a perf workflow.
