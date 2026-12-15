# ttnn.bringup.ds41.block_gather

- Origin: moved from the native op `ttnn/cpp/ttnn/operations/block_gather` (NC.6) and the Python alias `ttnn/ttnn/bringup/block_select_ttnn` (shared with block_keys / block_max_bf16); all deleted with the registration. The alias's golden suite (test_block_select.py, all three ops) is in tests/unit here @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_block_gather`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The Python alias. The C++ API moved to `ttnn::bringup::ds41::`.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/block_select_ttnn`.

### block_max_bf16 deleted (MW.1)
- What: README: the block maxima come from the score op's `block_max_output` (main's); `ttnn.bringup.ds41.block_max_bf16`
  (ds41/block_max_bf16) and its strip_major cases in tests/unit/test_block_select.py (block_gather) removed.
- Why: OWNER 2026-12-15 (deepseek_v41_flash_d_p MW.1): one maxima mechanism, main's (its writer fixed, at parity).
- Needed by: deepseek_v41_flash_d_p MW.1.
- Files: README.md (and ../block_gather/tests/unit/test_block_select.py).
