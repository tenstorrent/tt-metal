# ttnn.bringup.ds41.ckv_bfp4_rows

- Origin: moved from the native op `ttnn/cpp/ttnn/operations/ckv_bfp4_rows` (MB.4 / NC.5) and the Python package `ttnn/ttnn/bringup/ckv_bfp4_ttnn` (its Python ckv_bfp4 / bfp_round are in ../bfp_pack); all deleted with the registration @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_ckv_bfp4_rows`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The Python alias and `_ROWS_PREPARED` (the count stays as `ttnn._ttnn.operations.bringup.ds41.ckv_bfp4_rows_programs_built()`). The kernels' private copy of ckv_round_bfp4.hpp: they include ds41/common/kernels/ckv_round_bfp4.hpp.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/ckv_bfp4_ttnn`.

### Option targets: n packs in one program (PF.4)
- What: new entry `ttnn.bringup.ds41.ckv_bfp4_rows_targets(srcs, rows, src_row0s, ns, row0s, max_grid=None)`: n
  `ckv_bfp4_rows` calls (each its own src / record table / rows) in ONE program. The bands of every target are split
  over the grid as one band list (reader / writer: define CKV_ROWS_TARGETS = n, each target's address, first row and
  band count as common args after the single form's; compute unchanged, the band total). Only n enters the program
  key; addresses and rows are re-applied on every hit. The single form (`ckv_bfp4_rows`) is unchanged (its kernels
  take the targets loop only under the define).
- Why: OWNER 2026-12-03 (PK.1 fix 4): a packed chunk's history packs were one call a segment and source (6 a segment,
  48 on 8 x 1k), ~25-50 us of host enqueue each on the 8x4.
- Bit identity: ttnn/ttnn/bringup/ds41/ckv_bfp4_rows/tests/unit/test_ckv_bfp4_rows_targets.py, 8x4: every chip's
  tables equal the single calls' byte for byte (two value sets, an empty target, ND-sharded slab), one program for
  both value sets, deterministic.
- Needed by: deepseek_v41_flash_d_p PF.4 (tt/history_gather._pack_targets, PACKED_SEG_WRITES=multi)
- Files: ckv_bfp4_rows.hpp/.cpp, ckv_bfp4_rows_nanobind.cpp, device/ckv_bfp4_rows_device_operation{_types.hpp,.cpp},
  device/ckv_bfp4_rows_program_factory.cpp, device/kernels/{ckv_bfp4_rows_args.hpp, ckv_bfp4_rows_reader.cpp,
  ckv_bfp4_writer.cpp}, tests/unit/test_ckv_bfp4_rows_targets.py
