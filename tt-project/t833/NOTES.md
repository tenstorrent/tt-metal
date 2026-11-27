# t833: babysit draft PR 66703 (MiniMax H3 8-thread cap)

State at 08:50 PST 2026-11-27.

- PR: https://github.com/tenstorrent/tt-metal/pull/66703 (draft, open, mergeable). Published head
  31ec69e3a220 (merges main at 4212b8a95a88). Main was at c435b291ec8a; nothing it added touches
  `models/tt_dit`, where all 3 PR files live.
- Follow-up (1) of the review: commit 1b93111a0417 on branch
  `ttp/t833-babysit-draft-pr-66703-review-825-s-two-` drops "(see utils/torch_threads.py)" from the
  comment at `_CALL_TORCH_THREADS`. Comment only. 34 CPU tests pass, pre-commit passes, `ttp checks`
  4 of 4. Not on the PR branch yet: this task's run may not push there (label untrusted_input), so
  its review publishes it.
- Follow-up (2): description updated on GitHub from `pr-66703-description.md` (no "(blx06)", ends
  with the Claude Code footer and "[Authored by AI]"). Read back and confirmed.
- CI on 31ec69e3a220: static checks passed (run 46025785051). PR Gate (46025785784) skipped: it
  skips on a draft's pull_request event and needs a manual dispatch.
- CI dispatch is not possible yet:
  - `PR Gate`: queued here, then "refused on the workstation: `gh workflow run` is not on the
    workstation's allowlist" (the workstation's bridge is older than this host's allowlist).
  - `(Tier 1) Models Unit Tests` with `-f model=minimax-h3`: refused here, the route takes no
    inputs. Never dispatch it without `model`: that runs every model on every SKU.
  - Reported upstream; fingerprint 71cf256f840c452d (`ttp upstream --fixed 71cf256f840c452d`).
- No review or bot comments on the PR. Sulphur told (note 066e612a5fbea8af).

Next step, once the review has published 1b93111a0417 and the upstream fix is in: dispatch `PR Gate`
once on the PR branch, and Tier 1 with `model=minimax-h3` if inputs are allowed; wait with `ttp ci`;
triage failures against main's latest run of the same job. At most 3 CI runs. Never a perf workflow.

Test command (this branch's Python against task 701's ttnn build):

    T=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t701
    env PYTHONPATH=$PWD:$T/ttnn:$T/tools LD_LIBRARY_PATH=$T/build_Release/lib TT_METAL_HOME=$T TTP_NO_DEVICE=1 \
      PYTHONDONTWRITEBYTECODE=1 /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. \
      --confcutdir=. -q -p no:cacheprovider models/tt_dit/tests/unit/test_torch_threads.py \
      models/tt_dit/tests/unit/test_minimax_h3_hyperflow.py
