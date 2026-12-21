# ttnn.bringup.ds41.embedding

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/embedding` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`
- Entered as: a copy to extend
- Python: `ttnn.bringup.ds41.*` (was `ttnn.bringup.*`)
- Made for: deepseek_v41_flash_d_p DS.2

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_embedding`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on.
- Why: the symptom it fixes or the feature it adds.
- Needed by: deepseek_v41_flash_d_p <task>
- Files: <paths inside this folder>
-->

### Moved from the legacy flat fork; upstream's runtime_rows and the tilized-indices program removed (DS.2)
- What: copy of `ttnn/ttnn/bringup/embedding` (fork_op.py --from), the legacy folder and its bind deleted. Removed the
  `runtime_rows` option (no DS41 call passes it, B0 capture): its program factory
  (device/embeddings_fused_runtime_rows_program_factory.{cpp,hpp}), its 3 kernels
  (embeddings_tilize_{reader,writer}_runtime_rows.cpp, tilize_chunked_runtime_rows.cpp), the untilize_force_native
  arm of the wrapper, and the custom program hash (it differed from the default only for runtime_rows).
  Removed the tilized-indices program (TILE ids: no DS41 call, B0 capture: every call's ids are uint32 ROW_MAJOR)
  with its kernel embedding_ind_tilized.cpp; a TILE ids tensor is refused at the factory choice.
- Why: OWNER 2026-12-03, every custom op of DS41 in ttnn/ttnn/bringup/ds41, cleaned to what DS41 uses (DS.1 B1).
- Needed by: deepseek_v41_flash_d_p DS.2
- Files: embedding.{hpp,cpp}, embedding_nanobind.cpp, sources.cmake, device/embedding_device_operation{.hpp,.cpp,_types.hpp}

### kernel_lib copies (MT.1)
- What: tilize_chunked.cpp includes ds41/common/kernel_lib/tilize_helpers.hpp (ds41_compute_kernel_lib::tilize, tilize_config).
- Why: OWNER 2026-12-07, self-contained model PR: the ds41 ops must not depend on kernel_lib content that differs from main (ds41/common/kernel_lib/README.md). Same code, same calls in the same order: no behaviour change.
- Needed by: deepseek_v41_flash_d_p MT.1
- Files: device/kernels/compute/tilize_chunked.cpp

### Checked against main @ 05a10441d31 (FK.1)
- What: no change. Main's source folder has no commit between the fork's sync `d8954a394ca` and `05a10441d31`
  (`git log d8954a394ca..05a10441d31 -- <source>` is empty; the fork_op.py copies at both shas are identical), so the
  fork is already main @ 05a10441d31 + its deltas. The diff vs main (files, lines, one line per delta) is in
  results/FK.1_report.md.
- Why: OWNER 2026-12-14 (agent rule 24): every fork of a main op is latest main + a thin diff.
- Needed by: deepseek_v41_flash_d_p FK.1
- Files: none

### index_stride option and UINT8 rows on the ROW_MAJOR path (PW.1)
- What: new argument `index_stride` (int, default 1 = the op as before, the same program and hash value for every
  existing call). r > 1: output row i is weight row ids[r i] / r (uint32 ROW_MAJOR ids of one batch, a GENERIC
  interleaved ROW_MAJOR output; the reader walks r id positions an output row, compile-time define INDEX_STRIDE).
  The weight may be UINT8 on the ROW_MAJOR (non-tilized) path (a byte copy of whole rows; BFLOAT16 otherwise, as before).
- Why: OWNER 2026-12-21: the served compressed KV is 4-bit records and every served write moves them as they are. The
  model's server-order / lane index rows are token offsets (two a ratio-2 compressed row); with index_stride r the same
  index rows pick whole 320 B records of a [rows, 320] uint8 tensor, no second index table and no bf16 detour.
- Needed by: deepseek_v41_flash_d_p PW.1 (tt/compressor.record_rows)
- Files: embedding.{hpp,cpp}, embedding_nanobind.cpp, device/embedding_device_operation{.cpp,.hpp,_types.hpp},
  device/embeddings_rm_program_factory.cpp, device/kernels/dataflow/embeddings.cpp

### keep option (MK.1)
- What: new argument `keep` (ttnn.Tensor, default None = the op as before: no tensor parameter, no define, the same
  program and hash value for every existing call). A [.., R, 1] bfloat16 TILE interleaved column over the weight rows
  (R >= the weight's rows): an output row whose weight row w has keep[w] == 0 (+-0.0) is written as zero bytes
  instead of the row. Only GENERIC embeddings with an interleaved ROW_MAJOR output (validated). Reader: compile-time
  define KEEP_ROWS (+ KEEP_ALIGN, the keep buffer's alignment); per emitted row it reads the KEEP_ALIGN-byte piece of
  keep's tile w / 32 holding element (w % 32, 0) (one read a piece: consecutive rows share it) into a private
  scratchpad, and a zero row is filled by NoC reads of the core's MEM_ZEROS region instead of the weight read (the
  equal-token copy then copies the zero row: the same weight row, the same keep). keep's values and address are
  runtime data (a tensor binding), only its presence is in the program hash.
- Why: OWNER 2026-12-21: the packed 4-bit served write zeroes the padding rows AFTER the SP gather, as the 16-bit path
  masks its gathered rows; done in the record move the writes already run (tt/compressor.record_rows), so no per-chip
  keep (PW.1's ttnn.mesh_partition, ~0.25 ms of host a call, SR.2) and no extra op.
- Measured (8x4, tests/perf/test_mk1_mask_probe.py in deepseek_v41_flash_d_p, median of 20, ms a call): record move
  with keep host 0.088-0.095 / to device end 0.192-0.237 vs without keep 0.088-0.092 / 0.185-0.232 (n 2048-8192
  source rows, 3392-13632 output rows); byte-identical on all 32 chips to PW.1's masked-before-gather records moved
  without keep (ratios 1, 2, 4; padding rows of several segments, negative values, repeated rows).
- Needed by: deepseek_v41_flash_d_p MK.1 (tt/compressor.record_rows, tt/packed_glued.GluedCall._compress)
- Files: embedding.{hpp,cpp}, embedding_nanobind.cpp, device/embedding_device_operation{.cpp,.hpp,_types.hpp},
  device/embeddings_rm_program_factory.cpp, device/kernels/dataflow/embeddings.cpp
