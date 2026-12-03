# ttnn.bringup.ds41.ckv_bfp4, ttnn.bringup.ds41.bfp_round (bfp_pack)

- Origin: moved from the legacy Python fork `ttnn/ttnn/bringup/ckv_bfp4_ttnn` (deleted): the Python ProgramDescriptor ops ckv_bfp4 and bfp_round (rule 21: DS.4 ports them to native ops). The package is named bfp_pack, not after an op, so it shadows none (ttnn.bringup.ds41.ckv_bfp4 / bfp_round are registered by ds41/__init__.py PYTHON_OPS) @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_bfp_pack`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The ckv_bfp4_rows alias (the C++ op is ../ckv_bfp4_rows). The kernels include ds41/common/kernels/ckv_round_bfp4.hpp.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/ckv_bfp4_ttnn`.
