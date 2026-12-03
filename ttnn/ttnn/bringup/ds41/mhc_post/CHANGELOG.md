# ttnn.bringup.ds41.mhc_post

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/mhc_post_ttnn` (it stays for glm53 and xing40); C++ only @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_mhc_post`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The Python builder (mhc_post.py, mhc_post_program_descriptor.py, __init__.py), the `_mhc_post_ttnn_program_descriptor` binding, the generation documents, the goldens, other models' cases, and the unit tests that need the builder (test_mhc_post, cpp_parity, dataflow_knobs, perf, streams). Left: `comb_transposed=False`, the non-fast / v2=False arms (a later cleanup: DS41 always passes fast=True, v2=True).
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/mhc_post_ttnn`.
