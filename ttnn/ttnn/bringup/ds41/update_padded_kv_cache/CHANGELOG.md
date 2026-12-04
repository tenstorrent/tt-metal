# ttnn.bringup.ds41.update_padded_kv_cache

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/update_padded_kv_cache` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`
- Entered as: a copy to extend
- Python: `ttnn.bringup.ds41.*` (was `ttnn.bringup.*`)
- Made for: deepseek_v41_flash_d_p DS.2

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_update_padded_kv_cache`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on.
- Why: the symptom it fixes or the feature it adds.
- Needed by: deepseek_v41_flash_d_p <task>
- Files: <paths inside this folder>
-->

### Moved from the legacy flat fork (DS.2)
- What: copy of `ttnn/ttnn/bringup/update_padded_kv_cache` (fork_op.py --from), the legacy folder and its bind
  deleted. Nothing removed: DS41 calls both forms (scalar: ratio-1 window caches; tensor: compressed caches, with the
  input row window on packed chunks); the rope / scales inputs it never passes are upstream's split-latent and
  scaled-fp8 paths, interleaved with the copy path in the kernels' compile-time args (left for a later cleanup).
- Why: OWNER 2026-12-03, every custom op of DS41 in ttnn/ttnn/bringup/ds41 (DS.1 B1).
- Needed by: deepseek_v41_flash_d_p DS.2
- Files: the whole folder (mechanical renames); history before the move: git log of ttnn/ttnn/bringup/update_padded_kv_cache.

### Option targets: n windowed writes in one program (PF.4)
- What: new entry `ttnn.bringup.ds41.update_padded_kv_cache_targets(cache, input, slots, kv_actual_globals,
  valid_globals, input_row_offsets, input_rows, layer_idx, num_layers, cluster_axis, tp_axis=None, max_grid=None)`:
  n writes of windows of one input into one cache in ONE program (attribute `targets`, flattened [slot, kv, valid,
  offset] x n). The kernels loop the single-target body over the targets (define NUM_TARGETS = n; reader common args
  10 + 2 t, writer 12 + 3 t; override_runtime_arguments patches them). Only n enters the program key. Plain page
  copy of an interleaved input only; distinct slots (refused otherwise); every value checked as the scalar form checks
  its one (validate_targets). ROW_MAJOR caches take any start (one page a row; the scalar form's 32-token check is
  for its TILE unit). The scalar and tensor forms are unchanged (the loop exists only under the define; the hash adds
  the target count 0).
- Why: OWNER 2026-12-03 (PK.1 fix 4): a packed chunk's served writes were one call a segment and cache role (8 a
  segment, 64 on 8 x 1k), each with its scalar picks or a per-segment slice, ~25-50 us of host enqueue each.
- Bit identity: tests/unit/test_targets.py, 8x4: every chip's whole cache equals the per-segment windowed tensor-form
  calls byte for byte (bf16 512 TP-dedup and uint8 192 rows; chunk-aligned, mid-chunk, 16-row starts, clamps inside a
  stripe, the last chunk; two value sets, one program).
- Needed by: deepseek_v41_flash_d_p PF.4 (tt/compressor.TtServedRows._write_lanes_multi, PACKED_SEG_WRITES=multi)
- Files: update_padded_kv_cache.hpp/.cpp, update_padded_kv_cache_nanobind.cpp,
  device/update_padded_kv_cache_device_operation.{hpp,cpp}, device/kernels/dataflow/{reader,writer}_update_padded_kv_cache.cpp,
  tests/unit/test_targets.py
