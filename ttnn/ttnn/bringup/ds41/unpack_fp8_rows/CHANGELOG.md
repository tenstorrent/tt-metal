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

### Option targets: n decodes in one program (GP.2)
- What: new entry `ttnn.bringup.ds41.unpack_fp8_rows_targets(rows, outs, row_los, row_his, batches, out_row0s,
  max_grid=None)`: n `unpack_fp8_rows` calls (each its own rows tensor / batch / range / out buffer / out row) in ONE
  program on the whole grid with common values. The bands of every target are split over the grid as one band list
  (reader / writer: define UNPACK_TARGETS, each target's address, first page and band count as common args after the
  single form's, MAX_TARGETS = 32 slots, zeros past n; compute unchanged, the band total). Only the option's presence,
  the grid and the rows spec enter the program key (not n, not the out shapes: the outs are DRAM interleaved, their
  accessor is shape-free); addresses and ranges are re-applied on every hit. The single form is unchanged (its kernels
  take the targets loop only under the define; its key gains a constant `false`). The prepared-key record gains a
  `targets` flag before `common_values`.
- Why: OWNER-delegated GP.2 (PK.2 fix 6): a glued packed chunk decoded every segment's index-key history and tail one
  call a segment and source (6 a segment, 48 on 8 x 1k), ~26-85 us of host enqueue each on the 8x4.
- Bit identity: tests/unit/test_unpack_fp8_rows_targets.py, 8x4: every chip's out tiles equal the single calls'
  (whole_grid, common_values: the model's call) byte for byte, two grids, three value sets / counts (two targets into
  one buffer at disjoint rows, an empty range, buffers of two sizes, ND-sharded rows), no program built after the
  first a grid, deterministic.
- Needed by: deepseek_v41_flash_d_p GP.2 (tt/index_keys.batched, PACKED_GLUE_BATCH=multi)
- Files: unpack_fp8_rows.hpp/.cpp, unpack_fp8_rows_nanobind.cpp, device/unpack_fp8_rows_device_operation{_types.hpp,
  .hpp,.cpp}, device/unpack_fp8_rows_program_factory.cpp, device/kernels/{unpack_fp8_rows_args.hpp,
  unpack_fp8_rows_reader.cpp, unpack_fp8_rows_writer.cpp}, tests/unit/test_unpack_fp8_rows_targets.py
