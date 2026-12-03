# ttnn.bringup.ds41.pair_pool

- Origin: moved from the native op `ttnn/cpp/ttnn/operations/pair_pool` (`ttnn.pair_pool`, DS41's NC.5 port) and its Python alias `ttnn/ttnn/bringup/pair_pool_ttnn`; both deleted with the op's registration in ttnn-nanobind/__init__.cpp and operations/CMakeLists.txt @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_pair_pool`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The Python alias package. The C++ API moved from `ttnn::` to `ttnn::bringup::ds41::`.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/pair_pool_ttnn`.
