# Port Report — sharded_to_interleaved_partial

## Outcome

**PORTED** — `ShardedToInterleavedPartialProgramFactory` (the op's only factory) is on
`ProgramSpecFactoryConcept`. Build green; the op's tests give the same results before and after the port
on a Wormhole n150 (details under [Testing](#testing)).

The sibling op `interleaved_to_sharded_partial` is not part of this change. The two ops share no factory
and no file the port edits (the one kernel they have in common, `eltwise_copy_metal2.cpp`, is reused
unchanged), so they port independently. Its audit is GREEN and it remains for the next pass.

## Provenance

- **Recipe docs (this port):** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial`
- **Audit docs (inherited):** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`

## TTNN ProgramFactory

### Concept realized
`ProgramSpecFactoryConcept`, as the audit chose. `create_descriptor` is replaced by
`create_program_artifacts` in the same struct; the variant in the device-op header is unchanged. No
override existed and none was added, so the framework refreshes both tensor bindings (`input`, which backs
the borrowed `in` DFB, and `output`) on every cache hit — the same two addresses the legacy descriptor
adapter refreshed (the `c_0` borrowed-buffer address and writer RTA 0).

In-place output: `output_tensor` is the caller's `cache_tensor`. One `TensorParameter` (`output`) is
declared, from `output_tensor`; there is no separate parameter for `tensor_args.cache_tensor`.

### Device-op-class edits
- Pybind entry points removed: none (none existed).
- Custom compute_program_hash: none (default reflection hash) — untouched.
- No other device-op file changed. Diff touches only the factory `.cpp` / `.hpp`.

### Open items
- Relaxation candidates: none considered (sheet value `none`; kept strict).

## Handoff points

none — no capitulation, no boundary-rule violation, no kernel-lib gap, no pybind surface removed.

## Successes

- **Caution: Porting a shared kernel, rung 1** (`port_patterns.md`). All four kernels already had
  `_metal2` forks beside them. Reading the forks' named-arg sets first made the host side a pure renaming
  exercise, and the brief's per-fork mapping (legacy RTA slot → fork name) was exact. No kernel file is in
  the diff.
- **Compiler options** (`metal2_port.md` §Compiler options). `grep -n opt_level` on the legacy factory
  returned nothing, which the section explains still means O3 for the compute kernel; the port sets it
  explicitly (`program_factory.cpp:209`).
- **Generated docs / no `.md` citation rule.** The ported comments state the reason in place (e.g. why the
  writer drains `in` when there is no format change) instead of pointing at an artifact.

## Friction

- **Confusion — the existing binder of these forks diverges from the recipe.** The already-ported
  `data_movement/sharded/sharded_to_interleaved` factory (the forks' first consumer) passes
  `disable_dfb_implicit_sync_for_all = true` to the DM config helpers and carries an `arch == QUASAR`
  branch for the compute config. The recipe (§Hardware configuration, "Gen2 is out of scope") says Gen1
  only, default helpers, no Quasar branch. This port follows the recipe:
  `create_reader_datamovement_config()` / `create_writer_datamovement_config()` with no arguments and a
  plain `ComputeHardwareConfig{}`. Gen1 behaviour is identical either way (the flag only touches the Gen2
  config), but the two near-identical factories now differ in their Gen2 settings. Worth a decision on
  which is intended.
- **Gap — test discovery for this op.** The brief listed only the `test_sharded.py` tests. A broad search
  also found callers in `test_comparison_mode_context.py`, `matmul/test_experimental.py`,
  `test_interleaved_to_sharded.py` (error path) and the Falcon7b mixed-precision unit tests. Several of
  those skip or fail on this machine for reasons unrelated to the op (see Testing). An audit-time list of
  "tests that actually run on N150" would save the porter a 50-minute baseline run.

## Open items for downstream

- **Shared kernel touches (all rung 1 — reused existing forks, no file created or edited):**

  | fork reused | legacy original | legacy binders still left |
  |---|---|---|
  | `ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_sharded_metal2.cpp` | `reader_unary_sharded.cpp` | `experimental/slice_write` (2 factories), `tests/ttnn/unit_tests/gtests/test_generic_op.cpp` |
  | `ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/writer_unary_sharded_blocks_interleaved_start_id_metal2.cpp` | `writer_unary_sharded_blocks_interleaved_start_id.cpp` | none — this was the last op binder; the original can be retired |
  | `ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/writer_unary_stick_layout_sharded_blocks_interleaved_start_id_metal2.cpp` | `writer_unary_stick_layout_sharded_blocks_interleaved_start_id.cpp` | none among ops (named in `tests/tt_eager/.../test_reshard.py`) |
  | `ttnn/cpp/ttnn/kernel/compute/eltwise_copy_metal2.cpp` | `eltwise_copy.cpp` | `data_movement/copy` (`copy_same_memory_config_program_factory.cpp`); `interleaved_to_sharded_partial` (not yet ported) |

- **`eltwise_copy_metal2.cpp` has drifted from its original.** The original now calls `ckl::copy`
  (#55584); the fork keeps a hand-written `copy_tile` / `pack_tile` loop. Both wait, reserve, pop and push
  one tile at a time with no data-format reconfig, so behaviour should match, and the format-change test
  cases pass. Bound as is; the drift is for the fork's owner.
- **Row-major writer fork waits for a different count than the legacy kernel.** The legacy row-major
  writer waited for and popped `shard_height` (the clipped row count); the fork waits for and pops
  `block_num_units`, which this port sets to `num_units_per_shard` (the full shard the reader pushed), as the
  brief directs (`program_factory.cpp` row-major branch). On the last, partial height shard the fork waits
  for more rows than the legacy kernel did; all of them were already pushed, so it does not hang. Path
  unreachable today (validate forces TILE, `device_operation.cpp:24`).
- **Carried audit anomalies (not touched by the port):**
  1. `output_mem_config` is hashed but never read (`device_operation_types.hpp:15`).
  2. `output_dtype` only feeds a no-op check; the output format comes from the cache tensor's dtype
     (`program_factory.cpp`, `output_data_format`), so a mismatching `output_dtype` is silently ignored.
  3. The cache tensor is barely validated (on device / allocated / interleaved / width are unchecked,
     `device_operation.cpp:25-36`).
  4. Row-major path ignores `slice_index` (writer `start_id = h0`, no `starting_idx_h`), so a row-major
     partial write would land in slice 0. Unreachable today.
  5. `is_l1_aligned = true` is a constant, so `dst_is_dram` / `is_blackhole` only feed a dead branch.
- **Possible cleanups for a later pass (not port work):** the reader's `num_tiles_per_core` RTA is the same
  on every core and could be a common runtime arg; the factory still reads through `ttnn::Tensor`
  (`dtype()`, `buffer()`, `padded_shape()`) rather than the extracted `MeshTensor`.
- **Dropped legacy plumbing, by subject:** the anonymous-namespace `push_s2i_partial_cb_pair` helper and
  its CB descriptors (replaced by `DataflowBufferSpec`s); the writer's `TensorAccessorArgs` CTAs and its
  `Buffer*` RTA 0 (replaced by the `dst` tensor binding); the row-major writer's RTA 1 `tensor_w`, which
  the legacy kernel never read. No `TT_FATAL` was lost (the census over the op directory shows no change).

## Testing

Wormhole n150 (one device). Every run used `TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'`
(confirmed `True`) and `TT_METAL_WATCHER=10`. Same test list before (pre-port tree, `63777b7017f`) and
after the port.

| test | before | after |
|---|---|---|
| `test_sharded.py::test_sharded_partial_op` (8) | 8 pass | 8 pass |
| `test_sharded.py::test_block_sharded_partial_op` (8) | 8 pass | 8 pass |
| `test_sharded.py::test_width_sharded_partial_op` (8) | 8 pass | 8 pass |
| `test_sharded.py::test_partial_sharded_op_binary` (8) | 8 pass | 8 pass |
| `matmul/test_experimental.py::test_sharded_partial_op` (1) | error: device open timed out (>300 s) in fixture setup, before the op ran | pass |
| `test_interleaved_to_sharded.py::test_sharding_rejects_zero_width_and_wrapping_slices` (5) | 5 pass | 5 pass |
| `test_comparison_mode_context.py::test_sharded_to_interleaved_partial_with_output_dtype_in_comparison_mode` | skipped (fast runtime mode) | skipped in the main run; **pass** in a separate run with `enable_fast_runtime_mode: false` |
| Falcon7b mixed-precision `test_softmax` (5) | 1 pass, 4 fail | 1 pass, 4 fail (same) |
| Falcon7b mixed-precision `test_falcon7b_attnention_sliced`, `test_falcon7b_attention_softmax_sequence` (6) | skipped (issue #5882) | skipped |

Totals: before 38 passed / 4 failed / 1 error / 7 skipped; after 39 passed / 4 failed / 7 skipped. The 4
Falcon `test_softmax` failures are `TT_THROW "Invalid subtile broadcast type"` in
`binary_ng_device_operation.cpp:250`, on both trees, and are not in this op. The partial tests call the
op once per slice with the same shapes, so they exercise cache hits with the legality checks on. No
Watcher errors in the logs.

No C++ gtest targets this op (`unit_tests_ttnn --gtest_list_tests` has partial tests only for
`interleaved_to_sharded_partial`).
