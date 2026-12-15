# ttnn.bringup.ds41.topk_large_indices

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/topk_large_indices` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`
- Entered as: a copy to extend
- Python: `ttnn.bringup.ds41.*` (was `ttnn.bringup.*`)
- Made for: deepseek_v41_flash_d_p DS.2

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_topk_large_indices`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on.
- Why: the symptom it fixes or the feature it adds.
- Needed by: deepseek_v41_flash_d_p <task>
- Files: <paths inside this folder>
-->

### Moved from the legacy flat fork (DS.2)
- What: copy of `ttnn/ttnn/bringup/topk_large_indices` (fork_op.py --from), the legacy folder and its bind deleted.
  Nothing removed: the options deepseek_v41_flash_d_p does not pass (valid_length_tensor, valid_length_offset,
  subdevice_id, valid_end_tensor, dram_read_noc) are the stock op's own, kept so the copy stays diffable to main's op.
  tests/cases.py and tests/source_baseline.json carried as they were (DS41's cases only).
- Why: OWNER 2026-12-03, every custom op of DS41 in ttnn/ttnn/bringup/ds41 (DS.1 B1).
- Needed by: deepseek_v41_flash_d_p DS.2
- Files: the whole folder (mechanical renames); history before the move: git log of ttnn/ttnn/bringup/topk_large_indices.

### Rebased onto main @ 05a10441d31; k 512 two-level selection (IX.4)
- What: the fork's files are main's `ttnn/cpp/ttnn/operations/experimental/topk_large_indices` @ `05a10441d31`
  (fork_op.py's mechanical rewrite) plus the DS41 deltas, a 3-way merge (base = main @ `d8954a394ca`, the fork's last
  sync). Main's #68623 two-level selection (block_max_tensor, two_level_cutover; #68627 / #68933 LLK) comes with it.
  Deltas over main (each small, separable): (1) the K' 512 split segmented body (device/kernels/topk_segment_move.h,
  compute.cpp `split_segments` / `has_acc` for K 512, program factory: split_whole_rows / has_acc keyed `!= K1024`);
  (2) SFPU_CONTROL reset at the kernel's end (DS41-416); (3) NEW: `selection_k(k, two_level)`: a two-level program
  selects at K' 2048 for any k <= 2048 and returns the first k ranks of its exact top 2048 (main: k in (1024, 2048]),
  every K'-dependent choice (body mode, row split, long rows, hash classes) takes it; (4) the device op's
  `ttnn::experimental` entry calls the fork's device op by its full name (a namespace fix of the mechanical copy).
- Why: OWNER 2026-12-14 (agent rule 24): every fork of a main op = latest main + a thin diff. (3): DeepSeek-V4.1's
  index top-k is k 512; main's two-level path replaces PB.BM's block chain (block_max_bf16 + top blocks + block_gather
  + top-k + block_keys) with one op.
- Needed by: deepseek_v41_flash_d_p IX.4 (INDEXER_TOPK_TWO_LEVEL).
- Files: CMakeLists.txt, device/kernels/{compute,reader,writer}.cpp, device/kernels/topk_large_indices_two_level.hpp
  (main's), device/kernels/topk_large_indices_runtime_args.hpp (main's), device/topk_large_indices_device_operation*,
  device/topk_large_indices_program_factory*, topk_large_indices_nanobind.cpp (main's).

### Narrow two-level selection for k <= 512 (TK.1)
- What: a two-level program (block_max_tensor) at k <= 512 selects 512 blocks and sorts its 16,384 candidates at K'
  512 (main / IX.4: 2048 blocks, 65,536 candidates at K' 2048 for every k). `selection_k(k, true)` is 512 for k <= 512,
  else 2048; the two-level geometry (topk_two_level::chunk_keys and everything derived from it: table pages, staging,
  width range) comes from the kernel define TOPK_TWO_LEVEL_CHUNK_KEYS (the program's K'; default 2048) and, on the
  host, from the `*_for(K')` functions; the width range at K' 512 is [16416, 524288]. The K' 512 indices row is
  untilized in rank order, so the stage-3 remap reads it slice for slice (two_level_map_slices); a two-level K' 512
  program creates the scratch CB the remap writes into. Main's kernels otherwise unchanged; stage 2 / 3 run on the
  fork's K' 512 split segmented body (delta 1).
- Why: OWNER 2026-12-15: one mechanism, main's. DeepSeek-V4.1's index top-k (k 512) took 0.81 ms a call at 1M on the
  K' 2048 program (DS41-569) vs 0.65 for PB.BM's chain (top blocks + block_gather + top-k + block_keys). Narrowed:
  0.24 / 0.44 ms a call at 131k / 1M (chain 0.52 / 0.65; 8x4, tests/perf/test_mw1_probe.py), ids equal to the chain's
  up to ties at the 512th value; the chain and ttnn.bringup.ds41.block_gather / block_keys were deleted.
- Needed by: deepseek_v41_flash_d_p TK.1 (INDEXER_BLOCK_TOPK=two_level).
- Files: device/kernels/topk_large_indices_two_level.hpp, device/topk_large_indices_program_factory.{hpp,cpp},
  device/topk_large_indices_device_operation.cpp; tests/unit/test_two_level_narrow.py (mesh test; run on the resident
  runner through models/demos/deepseek_v41_flash_d_p/tests/test_tk1_two_level_narrow.py).
