# Port Plan — sharded_to_interleaved_partial

Port plan for `data_movement/sharded_partial/sharded_to_interleaved_partial`, ported from the
`ProgramDescriptor` API to Metal 2.0. Written during the inventory and planning steps; committed
alongside the port for review.

Line numbers refer to the pre-port tree (`63777b7017f`).

## Legacy Inventory

### Legacy factory shape
- Concept: `ProgramDescriptorFactoryConcept` — `ShardedToInterleavedPartialProgramFactory::create_descriptor`
  (`device/sharded_to_interleaved_partial_program_factory.cpp:47-247`), held in the device-op's
  `program_factory_t` variant (`device/sharded_to_interleaved_partial_device_operation.hpp:20`). Not the
  direct-descriptor shape, so exception 3 does not apply.
- Variants: single factory. Two runtime-selected paths inside it: TILE vs row-major writer source
  (row-major cannot be reached: validate forces TILE, `device_operation.cpp:24`), and an optional compute
  kernel when the input and output data formats differ (`convert_df`).
- Custom `compute_program_hash`: none — default reflection-based hash (no `attribute_values` / `to_hash`).
- No `override_runtime_arguments`.

### Kernels
| unique_id | source | core_ranges | CTAs (positional) | CTAs (named) | RTAs | CRTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|---|---|
| reader | `eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp` | `used_cores` | `[0] src0_cb_index (=c_0)` | none | `[0] num_units_per_shard` (same on every core) | none | none | O2 (unset, DM) | `ReaderConfigDescriptor{}` |
| writer (TILE) | `data_movement/sharded/device/kernels/dataflow/writer_unary_sharded_blocks_interleaved_start_id.cpp` | `used_cores` | `[0] out_cb_index (c_0 or c_16)`, `[1..] TensorAccessorArgs(*dst_buffer)` | none | `[0] dst_buffer (Buffer*)`, `[1] shard_h`, `[2] shard_w`, `[3] shard_height`, `[4] shard_width`, `[5] tensor_w`, `[6] num_units_per_shard`, `[7] h0*tensor_w+w0`, `[8] starting_idx_h` | none | none | O2 (unset, DM) | `WriterConfigDescriptor{}` |
| writer (row-major, unreachable) | `data_movement/sharded/device/kernels/dataflow/writer_unary_stick_layout_sharded_blocks_interleaved_start_id.cpp` | `used_cores` | same as TILE writer | none | `[0] dst_buffer`, `[1] tensor_w`, `[2] shard_height`, `[3] shard_width`, `[4] padded_shard_width`, `[5] w0`, `[6] h0` | none | none | O2 (unset, DM) | `WriterConfigDescriptor{}` |
| compute (only when `convert_df`) | `ttnn/cpp/ttnn/kernel/compute/eltwise_copy.cpp` | `used_cores` | `[0] num_units_per_shard` | none | none | none | none | O3 (unset, compute) | `ComputeConfigDescriptor{}` (all defaults) |

`grep -n opt_level` on the factory: no hits. Writer RTAs are set only on the `height_shards × width_shards`
cores of the shard → core mapping (`:203-237`), which is exactly `used_cores`.

### CBs
| index | total_size | core_ranges | data_format | page_size | tile (if set) | buffer |
|---|---|---|---|---|---|---|
| `c_0` | `num_units_per_shard * input_page_size` | `used_cores` | input dtype's format | `input_page_size = align(input_unit_size, src_buffer->alignment())` | not set | `src_buffer` (borrowed) |
| `c_16` (only when `convert_df`) | `num_units_per_shard * output_page_size` | `used_cores` | output dtype's format | `output_page_size = align(output_unit_size, dst_buffer->alignment())` | not set | none |

No GlobalCircularBuffer (`push_s2i_partial_cb_pair`, `:25-43`, never sets one).

### Semaphores
none

### Tensor accessors
| host site (file:line) | originating Tensor | RTA slot (host) |
|---|---|---|
| `program_factory.cpp:163` `TensorAccessorArgs(*dst_buffer)` → writer CTAs from slot 1 | output (= `cache_tensor`, in-place) | writer RTA 0 (`:218`, `Buffer*`) |

The input is not reached through an accessor: it backs `c_0` (`:126-133`).

### Work split
- No `split_work_to_cores`. One shard per core: `used_cores` is the shard grid trimmed to the
  `height_shards × width_shards` cores that hold data (`:97-109`). The writer's per-core args come from
  the shard → core mapping loop (`:203-237`).

### Shared kernels
All four kernel sources are borrowed; each has a `_metal2` fork beside it (checked by `ls` of each
original's directory). Rung 1 (reuse) for all four.

| legacy source | fork | fork's binding vocabulary | other legacy binders (census) |
|---|---|---|---|
| `eltwise/unary/.../reader_unary_sharded.cpp` | `reader_unary_sharded_metal2.cpp` | `dfb::in` (PRODUCER); RTA `num_tiles_per_core` | `experimental/slice_write` (2 factories), `test_generic_op.cpp` |
| `data_movement/sharded/.../writer_unary_sharded_blocks_interleaved_start_id.cpp` | `..._metal2.cpp` | `dfb::out` (CONSUMER), `tensor::dst`; RTAs `block_height_tiles`, `block_width_tiles`, `unpadded_block_height_tiles`, `unpadded_block_width_tiles`, `output_width_tiles`, `block_num_tiles`, `start_id_offset`, `start_id_base` | none after this port |
| `data_movement/sharded/.../writer_unary_stick_layout_sharded_blocks_interleaved_start_id.cpp` | `..._metal2.cpp` | `dfb::out` (CONSUMER), `tensor::dst`; RTAs `block_height`, `block_num_units`, `block_width_bytes`, `padded_block_width_bytes`, `input_width_offset_bytes`, `start_id` | none after this port (named in `test_reshard.py`) |
| `ttnn/cpp/ttnn/kernel/compute/eltwise_copy.cpp` | `eltwise_copy_metal2.cpp` | `dfb::in` (CONSUMER), `dfb::out` (PRODUCER); CTA `per_core_tile_cnt` | `data_movement/copy` |

None of the forks gates on an `#ifdef`. The forks are already bound by the ported
`data_movement/sharded/sharded_to_interleaved`, so they are read-only to this port.

### Flags
- The row-major fork reads `block_num_units`, which the legacy row-major kernel has no counterpart for:
  the fork waits for and pops the full shard (`num_units_per_shard`) where the legacy kernel waited for and
  popped `shard_height` (the clipped count). Supply `num_units_per_shard`, as the brief says. Path
  unreachable; noted in the report.
- `eltwise_copy_metal2.cpp`'s body is a hand-written copy loop while the original moved to `ckl::copy`.
  Same per-tile wait / reserve / pop / push, no format reconfig. Bound as is.

## TTNN ProgramFactory

- **Concept (inherited from audit)**: `ProgramSpecFactoryConcept`
- **Custom `compute_program_hash`**: none
- **Implementation notes**: in-place output. `create_output_tensors` returns `cache_tensor` itself, so
  `tensor_args.cache_tensor` and the `output_tensor` parameter are the same tensor. One `TensorParameter`
  (`output`) bound from `output_tensor`; no second one for `cache_tensor`. No pybind `create_descriptor`
  to remove.

## Planned Spec Shape

- **KernelSpecs**: `reader` (fork of `reader_unary_sharded`), `writer` (TILE or row-major fork, picked at
  construction the way legacy picks it), `compute` (only when `convert_df`). DM `hw_config` via
  `ttnn::create_reader_datamovement_config()` / `create_writer_datamovement_config()` (legacy used the
  default Reader / Writer descriptors). Compute: Style B — all fields default →
  `ComputeHardwareConfig{}`, plus `compiler_options.opt_level = O3`. No `unpack_modes` entry: the
  compute kernel has `enable_32_bit_dest = false`, so the Float32 rule does not trigger.
- **DataflowBufferSpecs**:
  - `in` — `entry_size = input_page_size`, `num_entries = num_units_per_shard`, format = input format,
    `borrowed_from = input`.
  - `out` — only when `convert_df`. `entry_size = output_page_size`, `num_entries = num_units_per_shard`,
    format = output format. Not borrowed.
- **SemaphoreSpecs**: none.
- **TensorParameters**: `input` (`input.tensor_spec()`), `output` (`output_tensor.tensor_spec()`). Strict
  (relaxation `none`).
- **WorkUnitSpecs**: one, `{reader, writer[, compute]}` on `used_cores`.

### DFB endpoints (re-derived from the kernels)
| path | `in` | `out` |
|---|---|---|
| no format change | reader PRODUCER (`push_back`), writer CONSUMER (`wait_front`/`pop_front`, accessor `out`) | — |
| format change | reader PRODUCER, compute CONSUMER | compute PRODUCER, writer CONSUMER |

Matches the brief. No self-loop, no multi-binding.

## Preserved Multiplicity

none — no work-split multiplicity in legacy (one `KernelDescriptor` per kernel role).

## Dropped Plumbing

| legacy location (file:line) | legacy form | Metal 2.0 replacement |
|---|---|---|
| reader CTA 0 (`:155`) | `src0_cb_index` (`c_0`) | `DFBBinding{in, "in", PRODUCER}` |
| reader RTA 0 (`:188`) | positional `num_units_per_shard` | named RTA `num_tiles_per_core` |
| writer CTA 0 (`:162`) | `out_cb_index` (`c_0` or `c_16`) | `DFBBinding{in or out, "out", CONSUMER}` |
| writer CTA 1.. (`:163`) | `TensorAccessorArgs(*dst_buffer).append_to(...)` | `TensorBinding{output, "dst"}` |
| writer RTA 0 (`:218`) | `dst_buffer` (`Buffer*`) | `TensorBinding{output, "dst"}` (address injected by the binding) |
| TILE writer RTA 1-8 (`:220-227`) | positional | named: `block_height_tiles`, `block_width_tiles`, `unpadded_block_height_tiles`, `unpadded_block_width_tiles`, `output_width_tiles`, `block_num_tiles`, `start_id_offset`, `start_id_base` |
| row-major writer RTA 1 (`:229`) | `tensor_w` (never read by the legacy kernel) | dropped — the fork has no such arg |
| row-major writer RTA 2-6 (`:230-234`) | positional | named: `block_height`, `block_width_bytes`, `padded_block_width_bytes`, `input_width_offset_bytes`, `start_id`; plus `block_num_units = num_units_per_shard` (fork-only) |
| compute CTA 0 (`:182`) | positional `num_units_per_shard` | named CTA `per_core_tile_cnt` |
| compute kernel hard-coded `c_0` / `c_16` | magic indices in kernel | `dfb::in` / `dfb::out` (fork) |
| `CBDescriptor` c_0 `.buffer = src_buffer` (`:126-133`) | borrowed CB | `DataflowBufferSpec{.borrowed_from = input}` |

## Applied Patterns

- Conditional / optional resource bindings: `out` DFB and the compute kernel exist only when `convert_df`;
  the writer's `out` accessor binds `in` or `out` accordingly. No kernel-side `#ifdef` needed — every
  kernel binds a fixed set of names on each path.
- Caution: Porting a shared kernel — rung 1 (reuse) for all four kernels.
- Pass DFB handles directly to LLKs — already done inside the compute fork.

## Deferred / Flagged

- None new during planning. Audit misc anomalies carried to the report.
