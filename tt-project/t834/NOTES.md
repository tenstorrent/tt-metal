# t834: babysit draft PR 66680 (H3 denoise preamble reuse)

State at 08:20 PST 2026-11-27 (run 3142).

- PR: https://github.com/tenstorrent/tt-metal/pull/66680 (draft, open, mergeable: no conflict with
  main at 08:18 PST). Head on origin and on the PR:
  80b3cbcb1f3e (merges main at 4212b8a95a88). Main is at c435b291ec8a; nothing it added since
  touches `models/tt_dit`, where all 4 PR files live, so no second merge is needed.
- Title and description: read back at 08:06 PST, equal to task 797's files
  (`tt-project/t797/pr-66680-title.txt`, `pr-66680-description.md`). Nothing posted by this task.
- No comments, reviews or reviewer requests on the PR.
- CI on 80b3cbcb1f3e (101 checks, all ended):
  - `[post-commit] all - Static checks, linters etc.`: passed (run 46026567801).
  - `PR Gate` (run 46026568491) and `Merge Gate` (46026568527): skipped. PR Gate skips on a draft's
    pull_request event and needs a manual dispatch.
  - `(Tier 1) Models Unit Tests`: never ran on this head.
- CI dispatch is not possible yet (same wall as task 833 on PR 66703):
  - `PR Gate`: one dispatch queued at 08:12 PST, answered "refused on the workstation:
    `gh workflow run` is not on the workstation's allowlist". Nothing ran.
  - Tier 1 needs its `model` input, and the route takes no inputs. Never dispatch it without
    `model`: the default is `all`, every model on every SKU.
  - Upstream note (filed by task 833): 71cf256f840c452d. Probe: `ttp upstream --fixed 71cf256f840c452d`.
- CI runs used: 0 of 3.

Next step, once that probe passes:

1. `ttp gh-queue run -- workflow run "PR Gate" --ref ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre
   --repo tenstorrent/tt-metal` (same call again for the answer).
2. Tier 1 with `model=minimax-h3`, then `model=dit-common` (the PR changes the shared
   `models/tt_dit/utils/tracing.py`), in the form the fixed route takes. That is 3 runs: a rerun
   after a fix of ours uses `run rerun <id> --failed`, not a new dispatch.
3. `ttp ci --repo tenstorrent/tt-metal --branch ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre`;
   triage each failure against main's latest run of the same job.
4. If the upstream fix was checked by this task first, `ttp upstream --ack 71cf256f840c452d "<evidence>"`.

The PR stays a draft: no `gh pr ready`, no reviewers, no merge, no device job, no speed measurement.
