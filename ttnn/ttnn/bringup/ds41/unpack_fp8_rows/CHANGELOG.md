# ttnn.bringup.ds41.unpack_fp8_rows

- Origin: moved from the native op `ttnn/cpp/ttnn/operations/unpack_fp8_rows` (`ttnn.unpack_fp8_rows`, NC.5) and the Python alias `ttnn/ttnn/bringup/fp8_rows_ttnn`; all deleted with the registration @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_unpack_fp8_rows`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The Python alias and its `_PREPARED` view (the program-key record stays as `ttnn._ttnn.operations.bringup.ds41.unpack_fp8_rows_program_keys()` for the tests). The model's `common_values` doc probe (tt/index_keys.py) is deleted: this copy always has the option. The compute kernel includes ds41/common/kernels/ckv_round_bfp4.hpp.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/fp8_rows_ttnn`.
