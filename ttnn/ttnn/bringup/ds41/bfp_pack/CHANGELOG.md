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

### Ported to native C++ (DS.4, rule 21)
- What: `ckv_bfp4` and `bfp_round` are native device operations (bfp_pack.{hpp,cpp}, device/bfp_pack_device_operation.hpp,
  device/ckv_bfp4_device_operation.cpp, device/bfp_round_device_operation.cpp, bfp_pack_nanobind.cpp; CMake target
  ttnn_op_bringup_ds41_bfp_pack), bound as `ttnn.bringup.ds41.ckv_bfp4` / `bfp_round` (ds41/namespace_nanobind.cpp). The
  program is the Python program() / round_program() line for line: the kernels (kernels/ -> device/kernels/, unchanged),
  the stock reader by default, compile-time args, defines (incl. the rounded output's CKV_ROUNDED_OUT replacing
  CKV_BLOCKS), CBs, cores (row-major, merged with compact), per-core or common runtime args, the compute config. The key
  holds the structure; row0 / page0 and every buffer address are runtime args (override_runtime_arguments), so a call
  at a new row or buffer builds nothing. Removed: ckv_bfp4.py, __init__.py, the PYTHON_OPS entries, the retired
  `prepared` (ignored since P1.8) and `dynamic_row0` (no caller) options and their fork tests; the refusals are
  TT_FATAL (RuntimeError) now.
- Why: OWNER 2026-12-03 (DS.1 owner decision 2): ported, CKV_FORMAT=bfp4_rows and WINDOW_KV_FORMAT=bfp8_* stay.
- Measured (8x4, models/demos/deepseek_v41_flash_d_p/tests/test_ds4_native_ports.py, the Python route kept in
  tests/ds4_python_routes.py): every chip byte-identical to the Python route on 7 ckv_bfp4 cases (bfp4 records
  160 / 1280 / 2560 rows, rounded, compact, row0 96 / 128; bfp8 window blocks 160 / 5120 rows, prefix) and 4 bfp_round
  cases (bfp4 / bfp8, new and in place, compact); repeats identical; program cache growth on a repeat 0.
- Core map: data movement + one compute kernel on the same cores (no matmul): ckv_bfp4 min(bands, grid) cores, bfp_round
  min(tiles, grid) cores, inside max_grid.
- Needed by: deepseek_v41_flash_d_p DS.4
- Files: the whole folder
