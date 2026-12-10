# Port Plan — interleaved_to_sharded_partial

Port plan for `data_movement/sharded_partial/interleaved_to_sharded_partial`, ported from the
`ProgramDescriptor` API to Metal 2.0. Written during the inventory and planning steps; committed alongside
the port for review. Line numbers below are in the **legacy** `device/interleaved_to_sharded_partial_program_factory.cpp`
(`744c9227364`) unless stated.

## Legacy Inventory

### Legacy factory shape
- Concept: `ProgramDescriptorFactoryConcept` with an `override_runtime_arguments` (`create_descriptor`, `:51-428`; override `:430-484`). Methods live on `InterleavedToShardedPartialProgramFactory`, the single alternative of `program_factory_t` (`device/interleaved_to_sharded_partial_op.hpp:19`) — not the direct-descriptor shape.
- Variants: single. Runtime kernel-source selection on two axes: input layout (TILE / row-major) × output buffer type (L1 / DRAM), plus an optional compute kernel when the data format changes.
- Custom `compute_program_hash`: present at `device/interleaved_to_sharded_partial_op.cpp:92-123` — left intact.

### Kernels
All sources under `ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/` (borrowed). All on `shard_spec.grid`.

| unique_id | source (legacy) | CTAs (positional) | RTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|
| reader (TILE) | `dataflow/reader_unary_sharded_blocks_interleaved_start_id.cpp` | `{input_cb_index, num_cores}` + `TensorAccessorArgs(src)` (`:192-193`) | `{src_buffer, shard_h, shard_w, padded_offset, num_units_offset, units_per_shard, curr_idx_h+curr_idx_w, starting_idx_h}` (`:283-292`) | none | O2 (unset) | Reader default |
| reader (RM) | `dataflow/reader_unary_stick_layout_sharded_blocks_interleaved_start_id.cpp` | `{input_cb_index, scratch_cb_index, num_trids=4}` + `TensorAccessorArgs(src)` (`:199-200`) | `{src_buffer, num_units_per_row, shard_h, shard_w, padded_offset_bytes, aligned, aligned_width_offset, aligned_shard_width, aligned_offset, curr_idx_h}` (`:379-390`) | none | O2 | Reader default |
| writer (L1 out) | `dataflow/writer_unary_sharded.cpp` | `{out_cb_index}` | `{units_per_shard}` | none | O2 | Writer default |
| writer (DRAM, TILE) | `dataflow/writer_unary_sharded_blocks_start_id.cpp` | `{out_cb_index}` + `TensorAccessorArgs(dst)` (`:212`, `:223`) | `{dst_buffer, shard_h, shard_w, pad_offset, units_per_shard, num_units_offset, curr_idx_h+curr_idx_w, 0}` (`:297-308`) | none | O2 | Writer default |
| writer (DRAM, RM) | `dataflow/writer_unary_sharded_stick_layout_start_id.cpp` | `{out_cb_index}` + `TensorAccessorArgs(dst)` | `{dst_buffer, shard_h, shard_w, padded_offset_bytes, start_id, output_width_in_pages}` (`:397-404`) | none | O2 | Writer default |
| compute (convert_df only) | `compute/eltwise_copy.cpp` | none | `{units_per_shard}` (`:417`) | none | O3 (unset, compute) | `ComputeConfigDescriptor{}` all default |

### CBs
| index | total_size | data_format | page_size | buffer | condition |
|---|---|---|---|---|---|
| c_0 (input) | `num_units * align(input_unit_size, src align)` | input | `align(input_unit_size, src align)` | none | `convert_df` (`:143-155`) |
| out: c_16 if convert_df else c_0 | `num_units * output_page_size` | output | `align(output_unit_size, dst align)` | `dst_buffer` when output is L1 | always (`:159-166`) |
| c_1 (scratch) | `4 * align(input_unit_size + dram_align, dram_align)` | input | `align(input_unit_size + dram_align, dram_align)` | none | `(src DRAM && unit % dram_align) \|\| BH \|\| Quasar \|\| keep_l1_aligned(false)` (`:171-184`) |

### Semaphores
none

### Tensor accessors
| host site | originating Tensor | RTA slot (host) |
|---|---|---|
| `:193`, `:200` `TensorAccessorArgs(*src_buffer)` | input | reader RTA 0 |
| `:223` `TensorAccessorArgs(*dst_buffer)` (DRAM output only) | output | DRAM writer RTA 0 |

### Work split
n/a — one shard per core of `shard_spec.grid`, walked in `corerange_to_cores(grid, nullopt, rm_orientation)` order; end-core shard extents adjusted per shard strategy.

### Shared kernels
All six are borrowed, and every one has a `_metal2` fork beside it already (rung 1: reuse). The fork vocabulary (bound by the already-ported `data_movement/sharded/interleaved_to_sharded` factory) is the constraint:

| fork | bindings | named CTAs | named RTAs |
|---|---|---|---|
| `reader_unary_sharded_blocks_interleaved_start_id_metal2.cpp` | `dfb::in`, `tensor::src` | `num_readers`, `tile_bytes` | `block_height_tiles, block_width_tiles, padded_offset_bytes, input_width_offset_tiles, block_num_tiles, start_id_offset, start_id_base` |
| `reader_unary_stick_layout_sharded_blocks_interleaved_start_id_metal2.cpp` | `dfb::in`, `scratch::scratch`, `tensor::src` | `num_trids` (+ `I2S_BANK_RUNS` defines — not used here) | `block_height, block_width_bytes, padded_block_width_bytes, aligned, aligned_input_width_offset_bytes, aligned_block_width_bytes, aligned_offset, start_id` |
| `writer_unary_sharded_metal2.cpp` | `dfb::out` | — | `num_units` |
| `writer_unary_sharded_blocks_start_id_metal2.cpp` | `dfb::out`, `tensor::dst` | — | `block_height_tiles, block_width_tiles, padded_offset, block_width_padded_num_tiles, output_width_tiles, start_id_offset, start_id_base` |
| `writer_unary_sharded_stick_layout_start_id_metal2.cpp` | `dfb::out`, `tensor::dst` | — | `block_height, block_width_bytes, padded_block_width_bytes, start_id, output_width_in_pages` |
| `compute/eltwise_copy_metal2.cpp` | `dfb::in`, `dfb::out` | — | `per_core_tile_cnt` |

### Flags
- Row-major branch is unreachable today (`validate_on_program_cache_miss` requires TILE, `op.cpp:27`), but it is carried.
- The RM reader fork binds `scratch::scratch` unconditionally at file scope, while this op allocates the scratch only under a condition (false on WH with L1 input or DRAM-aligned units). On the unreachable RM path, a config without the scratch would fail to JIT. Recorded for the report; not changed.

## TTNN ProgramFactory

- **Concept (inherited from audit)**: `CustomProgramSpecFactoryConcept` — `create_program_artifacts` plus a `ProgramRunArgs`-returning `override_runtime_arguments`.
- **Custom `compute_program_hash`**: present at `device/interleaved_to_sharded_partial_op.cpp:92-123` — leave intact.
- **Implementation notes**: tensor_args_t is a bare `Tensor`, so the factory signature is `(params, const Tensor& input, Tensor& output)` as before. Spec names used by both methods live in an anonymous namespace so the override addresses the same reader and tensor parameters.

## Planned Spec Shape

- KernelSpecs: `reader` (TILE or RM source), `writer` (L1 / DRAM-TILE / DRAM-RM source), `compute` (only when `convert_df`). All on `shard_spec.grid`.
- DataflowBufferSpecs: `in` (only when `convert_df`; legacy c_0); `out` (legacy c_16 when converting, else c_0), `borrowed_from = output` when the output is in L1.
- ScratchpadSpecs: `scratch` (legacy c_1), only on the RM path under the legacy allocation condition, `size_per_node = 4 * align(input_unit_size + dram_align, dram_align)`; bound to the RM reader only. The TILE path declares none (dead there — see Dropped Plumbing).
- SemaphoreSpecs: none.
- TensorParameters: `input` (`.relaxations = {.match_padded_shape_only = true, .relax_tensor_layout_alignment = true}`), `output` (`.relaxations = {.match_padded_shape_only = true}`) — per the relaxation analysis; its five validity checks hold (code unchanged since audit at `63777b7017f`; no `validate_on_program_cache_hit`; one factory).
- WorkUnitSpecs: one, `{reader, writer[, compute]}` on `shard_spec.grid`.

## Preserved Multiplicity

none — no work-split multiplicity in legacy.

## Dropped Plumbing

| legacy location | legacy form | Metal 2.0 replacement |
|---|---|---|
| reader RTA 0 (`:284`, `:380`) | `src_buffer` | `TensorBinding(input, "src")` |
| DRAM writer RTA 0 (`:298`, `:398`) | `dst_buffer` | `TensorBinding(output, "dst")` |
| L1 output CB `.buffer` (`:166`) | `dst_buffer` | `out` DFB `borrowed_from = output` |
| reader CTA 0, writer CTA 0 (`:192`, `:199`, `:212`) | CB index | `DFBBinding` `in` / `out` |
| RM reader CTA 1 (`:199`) | `scratch_cb_index` | `ScratchpadBinding(scratch)` |
| `:193`, `:200`, `:223` | `TensorAccessorArgs(...).append_to` | tensor binding |
| TILE reader CTA 1, RM reader CTA 2 | positional | named `num_readers`, `num_trids` |
| (new) TILE reader | — | named CTA `tile_bytes` = `convert_df ? input_unit_size : output_unit_size` (fork requires it; value is the tile size of the DFB the legacy reader read from `get_tile_size(cb)`) |
| RM reader RTA 1 (`:381`) | `num_units_per_row` | dropped: never read by the kernel |
| all other RTAs | positional | named per the fork table above |
| scratch CB c_1 on the TILE path (`:171-184`) | allocated on BH/Quasar | dropped: no TILE kernel references it |

## Applied Patterns

- Caution: Porting a shared kernel — rung 1 (reuse existing `_metal2` forks) for all six kernels.
- Borrowed-memory DFB — `out` borrowed from `output` when L1.
- Conditional optional resource bindings (host side only) — `in` DFB/compute kernel on `convert_df`; scratchpad on the RM path's legacy condition.
- Translating `override_runtime_arguments` — reader `start_id_base` on every core of `shard_spec.grid`, plus `input` and `output` tensor args.

## Deferred / Flagged

- Legacy override writes reader RTA 7 regardless of layout; on RM that slot is `aligned_offset`. The port refreshes `start_id_base` on the TILE path only, since the RM reader has no such argument and the path is unreachable. Report item.
