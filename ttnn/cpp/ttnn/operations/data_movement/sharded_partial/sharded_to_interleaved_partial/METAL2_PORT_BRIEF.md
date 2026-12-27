# Metal 2.0 Port Brief — `data_movement/sharded_partial/sharded_to_interleaved_partial`

> Audit cleared all gates. This is your actionable input; the full record is in `METAL2_PREPORT_AUDIT.md`.

**Gates cleared:** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes` *(carry this line into the port report's Provenance section)*

**Code audited at:** `63777b7017f` (`main`, 2026-12-03).

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`). Carry them forward:

- **Current concept:** `descriptor` — `ShardedToInterleavedPartialProgramFactory::create_descriptor` (`device/sharded_to_interleaved_partial_program_factory.cpp:47-247`).
- **Op-owned tensors:** none.
- **Target concept:** `ProgramSpecFactoryConcept`. No `override_runtime_arguments` to translate. The framework's binding refresh covers both tensor addresses on a cache hit; every other value (including `starting_idx_h`, from the hashed `slice_index`) is fixed per cache entry.
- **Gate-cleared, confirmed absent:** a `TensorParameter relaxation` that is neither `none` nor an analysis pointer (value is `none`) · `get_dynamic_runtime_args`. No custom hash, no pybound `create_descriptor`.

## Construct — to do

**Tensor bindings** (per binding):

- `input` — **clean** (borrowed DFB). `c_0` is backed by the input buffer (`program_factory.cpp:126-133`) → `DataflowBufferSpec::borrowed_from` the input `TensorParameter`. No address argument to remove.
- `output` — the caller's `cache_tensor` — **Case 1** (via `TensorAccessor`). Writer RTA[0] `Buffer*` (`program_factory.cpp:218`) + `TensorAccessorArgs(*dst_buffer)` CTAs (`:163`) → a `TensorParameter` bound to the writer fork's `tensor::dst`. Both the RTA and the accessor CTAs go away.

**TensorParameter relaxation:** `none` — every slot strict.

**TensorAccessor 3rd arg:** none.

**CB endpoints:** all legal (1:1).
- No format change: `c_0` — reader PRODUCER, writer CONSUMER.
- Format change (`input dtype != cache dtype`, `program_factory.cpp:112`): `c_0` — reader PRODUCER, compute CONSUMER; `c_16` (`:135-146`, plain, not borrowed) — compute PRODUCER, writer CONSUMER. Keep `c_16` and the compute kernel conditional on the format change, as today.

## Watch for

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** every kernel is borrowed and every one already has a `_metal2` fork beside it (bound by the ported `data_movement/sharded/sharded_to_interleaved`) — **rung 1, bind the forks, don't re-fork**:
  - `ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_sharded_metal2.cpp` — `dfb::in`, RTA `num_tiles_per_core`.
  - `ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/writer_unary_sharded_blocks_interleaved_start_id_metal2.cpp` (TILE) — `dfb::out`, `tensor::dst`, RTAs `block_height_tiles`, `block_width_tiles`, `unpadded_block_height_tiles`, `unpadded_block_width_tiles`, `output_width_tiles`, `block_num_tiles`, `start_id_offset`, `start_id_base` (legacy RTA[1..8] in that order: `shard_h`, `shard_w`, `shard_height`, `shard_width`, `tensor_w`, `num_units_per_shard`, `h0 * tensor_w + w0`, `starting_idx_h`).
  - `ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/writer_unary_stick_layout_sharded_blocks_interleaved_start_id_metal2.cpp` (row-major) — `dfb::out`, `tensor::dst`, RTAs `block_height`, `block_num_units`, `block_width_bytes`, `padded_block_width_bytes`, `input_width_offset_bytes`, `start_id`. **`block_num_units` has no legacy counterpart**: supply `num_units_per_shard` (the rows the reader pushed). Map the rest from legacy RTA[2..6] (`shard_height`, `shard_width`, `padded_shard_width`, `w0`, `h0`). Legacy RTA[1] `tensor_w` is never read; drop it.
  - `ttnn/cpp/ttnn/kernel/compute/eltwise_copy_metal2.cpp` (format change) — `dfb::in`, `dfb::out`, CTA `per_core_tile_cnt`. Its body has drifted from the original (hand-written `copy_tile` loop vs the original's `ckl::copy`); both are one tile at a time with no format reconfig. Bind it as is and say so in the report.

  Other legacy binders — **sunset list, not authorization to convert any kernel in place**: `reader_unary_sharded.cpp` ← `experimental/slice_write` (×2), `test_generic_op.cpp`; `ttnn/kernel/compute/eltwise_copy.cpp` ← `data_movement/copy`. After this port the two `writer_unary_*_interleaved_start_id.cpp` originals have no legacy op binder left; deleting them is not part of this port.
- **Indexed-collection args:** none.
- **In-place output.** `create_output_tensors` returns `cache_tensor` itself (`device_operation.cpp:65-69`), so `tensor_args.cache_tensor` and `tensor_return_value` are the same tensor. Declare **one** `TensorParameter` for it; don't add a second for `cache_tensor`.
- **Row-major path cannot be reached** (validate forces TILE, `device_operation.cpp:24`) but must be carried (`program_factory.cpp:83-91`, `:168-171`, `:228-235`). It has a latent bug (no `starting_idx_h`; see audit Misc anomalies #4) — don't fix it in the port.
- **Tests:** `tests/tt_eager/python_api_testing/unit_testing/misc/test_sharded.py` — `test_sharded_partial_op`, `test_block_sharded_partial_op`, `test_width_sharded_partial_op`, `test_partial_sharded_op_binary` all call this op (paired with `interleaved_to_sharded_partial`). Run them with `TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'`.
- **Do not use `ttnn/cpp/ttnn/operations/experimental/quasar/`** as a reference; any `_metal2` file there is not a fork in this sense.
