# t581: PR 60209 readiness (user #410). Updated 2026-11-02 01:58 PST

Branch ttp/t581-pr-60209-readiness-merge-origin-main-int (local, not pushed yet), head 8320e547935:
- 1dafeee87fd: merge of origin/main 3c8681218b0 into origin ttp/ltx23-main-pr 2981ef5d2a9 (first parent). No textual conflicts.
  #580's "7 conflicts" did not reproduce; GitHub also said MERGEABLE.
- 8320e547935: test_rope_active_core_source.py gets the stub `using ArgValue = uint32_t;` (main #62552 changed the factory's
  range_args type; the test compiled the factory code against its stubs and failed without it).

Checks run (CPU only, no device):
- pre-commit on all 27 PR files: pass, no edits. git diff --check origin/main HEAD: clean. py_compile: ok.
- 22 CPU tests pass (--noconftest + expect_error plugin): test_rope_active_core_source, test_ltx_seeded_noise,
  test_ltx_stage_prompts, test_ltx_export_latency.
- No LTX25_VIDEO_VAE_CONV_DEFAULT and no /var/tmp/fasth3 in the PR diff.
- C++: no build dir for this tree; CI builds it.

BLOCKER for the push (ttp push --own runs push_checks): project.json push check 2
`python_env/bin/python -m pytest ... models/tt_dit/tests/unit/test_ltx_*.py` fails at conftest import:
main's tt_py_test_utils_common imports ttnn.comparison (main #59638), and python_env's ttnn is the root build
(fasth3-opt aaed7effa37, 2026-10-27), which lacks it. Any main-merged tree fails it; not a PR fault.

Next step once the check is fixed: in this worktree / branch, `ttp push --own --detach` (publishes onto ttp/ltx23-main-pr,
fast-forward of 2981ef5d2a9), then `gh pr edit 60209 --repo tenstorrent/tt-metal --body-file tt-project/t581/pr60209-body.md`,
then confirm CI started on the new head. Keep the PR in draft.
