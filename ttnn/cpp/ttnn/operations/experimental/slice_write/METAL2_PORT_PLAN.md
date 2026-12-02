# Port Plan — `experimental/slice_write`

Port plan for `ttnn/cpp/ttnn/operations/experimental/slice_write`, ported from the legacy `ProgramDescriptor` API to Metal 2.0.
Written during the inventory and planning steps; committed alongside the port for review.

**Base:** `d95491b34f7f`, on top of #68033 (`54538263c58`, the RMSharded output checks). The port stacks on #68033 and must merge after it.

## Legacy Inventory

### Legacy factory shape
- Concept: `ProgramDescriptorFactoryConcept` (`create_descriptor`) on all three factories. Only RMInterleaved also has an `override_runtime_arguments` (`slice_write_rm_interleaved_program_factory.hpp:21-26`, `.cpp:327-380`).
- Variants: three factories in one `program_factory_t` (`slice_write_device_operation.hpp:26-29`), selected at `slice_write_device_operation.cpp:16-38`:
  - `SliceWriteRMInterleavedProgramFactory`: any non-sharded input.
  - `SliceWriteRMShardedInputProgramFactory`: ROW_MAJOR input, height or block sharded.
  - `SliceWriteTiledShardedInputProgramFactory`: TILE input, height, width or block sharded.
- Custom `compute_program_hash`: present at `slice_write_device_operation.cpp:102-113` — left intact.
  - RMInterleaved keys on `factory.index(), slice_start[-1], step, tensor_args`.
  - The sharded factories key on `factory.index(), args, tensor_args`.

### Variant: RMInterleaved

#### Kernels
| unique_id | source | core_ranges | CTAs (positional) | CTAs (named) | RTAs | CRTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|---|---|
| reader | `slice_write/device/kernels/dataflow/slice_write_reader_interleaved.cpp` | `total_cores`, the full compute grid (`rm_interleaved…cpp:201`) | 0 `cb_id_in0` = `c_0`; 1 `page_offset` = `page_alignment_offset`; 2+ `TensorAccessorArgs(src0_buffer)` (`:261`, `:268`) | — | 0 src `Buffer*`; 1 `stick_size`; 2 `stick_size_offset`; 3 `num_sticks_per_core`; 4 `num_sticks_per_core_read`; 5 `num_read_per_barrier`; 6 `start_id`; 7 = 0, never read (`:167-175`) | — | `LAST_DIM` when `page_alignment_offset != 0` (`:229-232`) | O2 (unset, DM) | `ReaderConfigDescriptor{}` |
| writer | `slice_write/device/kernels/dataflow/slice_write_writer_interleaved_strided.cpp` | `total_cores` | 0 `cb_id_in` = `c_0`; 1 `alignment_offset` = `page_alignment_offset`; 2 `cb_id_out` = `c_1`; 3 `page_begins_offset` = `begins_bytes`; 4 `element_size`; 5+ `TensorAccessorArgs(dst_buffer)` (`:262-269`) | — | 0 dst `Buffer*`; 1 `output_stick_size`; 2 `input_stick_size`; 3 `stick_size_offset`; 4 `num_dims`; 5 `start_id`; 6 `num_sticks_per_core`; 7 `num_sticks_per_core_read`; 8 `num_read_per_barrier`; 9.. one block of 4·`num_dims` (unpadded sticks, padded sticks, `id_per_dim`, `rev_stride`) (`:113-119`, `:157-165`) | — | `LAST_DIM_STRIDED` when `stride[-1] != 1` (`:251-253`) | O2 (unset, DM) | `WriterConfigDescriptor{}` |

#### CBs
| index | total_size | core_ranges | data_format | page_size | tile (if set) |
|---|---|---|---|---|---|
| 0 | `cb_page_size · num_read_per_barrier · 2` | `total_cores` | input dtype | `round_up(input_row_size_bytes + page_alignment_offset, max(src, dst alignment))` (`:236`, `:248-249`) | not set |
| 1 (only when `stride[-1] != 1`) | `page · num_read_per_barrier · 2` | `total_cores` | input dtype | `round_up(output padded row bytes, max(src, dst alignment))` (`:252-259`) | not set |

`num_read_per_barrier` here is the descriptor-level value, from the larger core group and `cb_page_size` (`:238-247`). The per-core RTA values come from the helper and use `input_row_size_bytes` instead (`:137-144`). Both are kept as they are.

#### Semaphores
none

#### Tensor accessors
| host site (file:line) | originating Tensor | RTA slot (host) |
|---|---|---|
| `rm_interleaved…cpp:268` (CTA), `:306` (RTA via `emplace_slice_write_runtime_args`) | `input` | reader RTA 0 |
| `rm_interleaved…cpp:269` (CTA), `:307` | `output` | writer RTA 0 |

#### Work split
- Driver: `split_work_to_cores(compute_with_storage_grid_size, num_unpadded_sticks)`, with `num_unpadded_sticks = input.physical_volume() / input.padded_shape()[-1]` (`:195`, `:203-204`).
- Kernels and CBs cover the **whole** grid. Per-core args are emitted for every core `{i / num_cores_y, i % num_cores_y}`, `i < num_cores_x · num_cores_y`, including zero-work cores (`:125-136`, `:304-308`).
- core_group_1 / core_group_2: from the split; cores outside both get 0 sticks.

### Variant: RMSharded

#### Kernels
| unique_id | source | core_ranges | CTAs (positional) | CTAs (named) | RTAs | CRTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|---|---|
| reader | `eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp` | shard grid `input_cores` | 0 `src0_cb_index` = `c_0` (`rm_sharded_input…cpp:283`) | — | 0 `num_sticks_per_core` = `shard_spec.shape[0]` (`:198`) | — | none | O2 | `ReaderConfigDescriptor{}` |
| writer | `slice_write/device/kernels/dataflow/slice_write_writer_interleaved.cpp` | `input_cores` | 0 `cb_id_out0` = `c_0`; 1 `page_offset` = 0; 2+ `TensorAccessorArgs(dst_buffer)` (`:284-285`) | — | 0 dst `Buffer*`; 1 `output_stick_size` (logical row bytes); 2 `input_stick_size` (per core, `:169`, `:176`); 3 `stick_size_offset`; 4 `num_dims`; 5 `start_id`; 6 `num_sticks_per_core`; 7 `num_sticks_per_core_read`; 8 `num_read_per_barrier`; 9 `dst_page_offset` (`:174-175`); 10.. one block of 3·`num_dims` (unpadded sticks, padded sticks, `id_per_dim`) (`:117-123`, `:196`) | — | none | O2 | `WriterConfigDescriptor{}` |

#### CBs
| index | total_size | core_ranges | data_format | page_size | tile (if set) |
|---|---|---|---|---|---|
| 0, borrowed (`.buffer = input_buffer`) | `input_row_size_bytes_offset · num_input_sticks_per_core` | `input_cores` | input dtype | `input_row_size_bytes_offset` = shard row rounded up to the input buffer's alignment (`:231-240`, `:275-281`) | not set |

#### Semaphores
none

#### Tensor accessors
| host site (file:line) | originating Tensor | RTA slot (host) |
|---|---|---|
| `rm_sharded_input…cpp:285` (CTA), `:312` (RTA) | `output` | writer RTA 0 |
| `rm_sharded_input…cpp:275-281` (CB `.buffer`) | `input` | none (borrowed CB) |

#### Work split
- n/a: one shard per core of `input_cores`, iterated in `corerange_to_cores(input_cores, nullopt, rm_orientation)` order (`:304`). The order is load-bearing: for height sharding, a core's position in it is its shard row (`:143-150`).

### Variant: TiledSharded

#### Kernels
| unique_id | source | core_ranges | CTAs (positional) | CTAs (named) | RTAs | CRTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|---|---|
| reader | `eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp` | `input_cores` | 0 `c_0` (`tiled…cpp:283`) | — | 0 `num_tiles_this_core` (`:192`) | — | none | O2 | `ReaderConfigDescriptor{}` |
| writer | `slice_write/device/kernels/dataflow/slice_write_writer_interleaved.cpp` | `input_cores` | 0 `c_0`; 1 `page_offset` = 0; 2+ `TensorAccessorArgs(dst_buffer)` (`:284-285`) | — | 0 dst `Buffer*`; 1-3 tile size; 4 `num_dims`; 5 `start_id`; 6-7 `num_tiles_this_core`; 8 = 1; 9 = 0 (`:117-118`, `:184-188`); 10.. one block of 3·`num_dims` (`:120-123`, `:189`); then `padding_width_ntiles` (`:190`) | — | `UNPAD_INPUT_WIDTH` when the shard width over all channel cores exceeds the output width (`:286-289`) | O2 | `WriterConfigDescriptor{}` |

#### CBs
| index | total_size | core_ranges | data_format | page_size | tile (if set) |
|---|---|---|---|---|---|
| 0, borrowed (`.buffer = input_buffer`) | `tile_size · num_tiles_height_per_core · num_tiles_channel_per_core` | `input_cores` | input dtype | `tt::tile_size(fmt)` (`:264-281`) | not set |

#### Semaphores
none

#### Tensor accessors
| host site (file:line) | originating Tensor | RTA slot (host) |
|---|---|---|
| `tiled…cpp:285` (CTA), `:316` (RTA) | `output` | writer RTA 0 |
| `tiled…cpp:275-281` (CB `.buffer`) | `input` | none (borrowed CB) |

#### Work split
- n/a: one shard per core, iterated in `corerange_to_cores(input_cores, nullopt, rm_orientation)` order (`:308`).

### Shared kernels
Census by filename (`grep -rl <file> ttnn/cpp/ttnn/operations/`), keeping only factories that bind the path:

| kernel | binders | `_metal2` fork beside it? | rung |
|---|---|---|---|
| `eltwise/unary/.../reader_unary_sharded.cpp` (borrowed) | slice_write RMSharded and TiledSharded; `sharded_to_interleaved_partial`; gtest `test_generic_op.cpp` (the quasar hits bind other files) | **yes**, `reader_unary_sharded_metal2.cpp` | **1, reuse.** Vocabulary: `dfb::in` (PRODUCER), named RTA `num_tiles_per_core`, no `#ifdef`s, no tensor binding. |
| `slice_write_reader_interleaved.cpp` (lent) | slice_write RMInterleaved; quasar `slice_write_rm_interleaved_program_factory.cpp:282-283` (binds the mainline path) | no | **2, create** `slice_write_reader_interleaved_metal2.cpp`, plus the pointer comment in the original |
| `slice_write_writer_interleaved_strided.cpp` (lent) | slice_write RMInterleaved; quasar `slice_write_rm_interleaved_program_factory.cpp:289-290` | no | **2, create** `slice_write_writer_interleaved_strided_metal2.cpp`, plus the pointer comment |
| `slice_write_writer_interleaved.cpp` (intra-op) | slice_write RMSharded and TiledSharded. The quasar sharded factories bind their own `quasar/slice_write/.../slice_write_writer_interleaved.cpp` (path checked), so they are not binders. | no | **3, in place.** The invoker assigned the bundled port, and both binders convert in this change. |

### Flags
- `emplace_slice_write_runtime_args` and `kSliceWriteAddressArgIdx` (`slice_write_device_operation_types.hpp`) lose their last callers. That header holds the device op's types, so it is off-limits: leave both in place and report them.
- `make_slice_cb_descriptor` (`experimental/padded_slice/device/slice_cb_descriptor.hpp`) also loses its last callers. It is another op's file: leave it.
- The audit's misc anomalies (unused debug strings, dead reader RTA 7, width / `TILE_HEIGHT`, the `addr_offset` comment) are not fixed here.

## TTNN ProgramFactory

- **Concept (inherited from audit):**
  - RMInterleaved → `CustomProgramSpecFactoryConcept`;
  - RMSharded → `ProgramSpecFactoryConcept`;
  - TiledSharded → `ProgramSpecFactoryConcept`.
- **Custom `compute_program_hash`:** present at `slice_write_device_operation.cpp:102-113` — leave intact.
- **Implementation notes:**
  - Each factory replaces `create_descriptor` with `create_program_artifacts` returning `ProgramArtifacts`. The device-op files are not touched.
  - RMInterleaved's override becomes `ProgramRunArgs override_runtime_arguments(...)`. It mirrors the legacy refresh set: every reader and writer RTA on every grid core, re-derived from the current `slice_start` and `step`, plus both tensor bindings (the legacy RTA-0 addresses). It keeps the legacy null-buffer guards.
  - One run-args builder is shared by create and override in RMInterleaved, so the two cannot drift.
  - The positional runtime-arg helpers stay as they are; the factories map their slots onto names. This keeps the arithmetic, including the height-padding behaviour the brief says to preserve, byte-for-byte.

## Planned Spec Shape

### Variant: RMInterleaved
- KernelSpecs:
  - `reader`: source `slice_write_reader_interleaved_metal2.cpp`.
    - Binds `dfb::in0` (PRODUCER of `in`) and `tensor::src` (`input`).
    - Named CTA `page_offset`; named RTAs `stick_size`, `stick_size_offset`, `num_sticks_per_core`, `num_sticks_per_core_read`, `num_read_per_barrier`, `start_id`.
    - Define `LAST_DIM` under the same condition as legacy; `create_reader_datamovement_config()`.
  - `writer`: source `slice_write_writer_interleaved_strided_metal2.cpp`.
    - Binds `dfb::in` (CONSUMER of `in`), `tensor::dst` (`output`), and, only when `stride[-1] != 1`, `dfb::out` as PRODUCER and CONSUMER of `out`.
    - Named CTAs `alignment_offset`, `page_begins_offset`, `element_size`; named RTAs `output_stick_size`, `input_stick_size`, `stick_size_offset`, `num_dims`, `start_id`, `num_sticks_per_core`, `num_sticks_per_core_read`, `num_read_per_barrier`; RTA array `per_dim_args` of 4·`num_dims`.
    - Define `LAST_DIM_STRIDED` under the same condition; `create_writer_datamovement_config()`.
- DataflowBufferSpecs: `in` (legacy `c_0`); `out` (legacy `c_1`, only when `stride[-1] != 1`). Same entry size, entry count and format as legacy; no tile metadata.
- SemaphoreSpecs: none.
- TensorParameters: `input`, `output`, strictly from `tensor_spec()`.
- WorkUnitSpecs: one, `{reader, writer}` on `total_cores` (the full grid).

### Variant: RMSharded
- KernelSpecs:
  - `reader`: `reader_unary_sharded_metal2.cpp`; `dfb::in` PRODUCER of `in`; RTA `num_tiles_per_core` = legacy RTA 0; `create_reader_datamovement_config()`.
  - `writer`: `slice_write_writer_interleaved.cpp` (converted in place).
    - Binds `dfb::out0` (CONSUMER of `in`) and `tensor::dst`.
    - Named CTA `page_offset` = 0; named RTAs `output_stick_size`, `input_stick_size`, `stick_size_offset`, `num_dims`, `start_id`, `num_sticks_per_core`, `num_sticks_per_core_read`, `num_read_per_barrier`, `dst_page_offset`; RTA array `per_dim_args` of 3·`num_dims`.
    - No `padding_width_ntiles` and no define; `create_writer_datamovement_config()`.
- DataflowBufferSpecs: `in`, borrowed from `input`: entry `input_row_size_bytes_offset`, `num_input_sticks_per_core` entries, input format.
- SemaphoreSpecs: none.
- TensorParameters: `input` (backs the borrowed DFB only, no kernel binding), `output`.
- WorkUnitSpecs: one, `{reader, writer}` on `input_cores`.

### Variant: TiledSharded
- KernelSpecs:
  - `reader`: as RMSharded, with `num_tiles_per_core` = `num_tiles_this_core`.
  - `writer`: the same source and names as RMSharded, plus the named RTA `padding_width_ntiles` (always supplied, as legacy pushes it on every core). The define `UNPAD_INPUT_WIDTH` keeps its legacy condition.
- DataflowBufferSpecs: `in`, borrowed from `input`: entry `tile_size`, `num_tiles_height_per_core · num_tiles_channel_per_core` entries, input format.
- SemaphoreSpecs: none.
- TensorParameters: `input`, `output`.
- WorkUnitSpecs: one, `{reader, writer}` on `input_cores`.

## Preserved Multiplicity

none — no work-split multiplicity in legacy. Each factory has one reader and one writer on one core set.

## Dropped Plumbing

| legacy location (file:line) | legacy form | Metal 2.0 replacement |
|---|---|---|
| reader RTA 0 (`rm_interleaved…cpp:306`) | input `Buffer*` | `TensorBinding(input → "src")` |
| strided writer RTA 0 (`rm_interleaved…cpp:307`) | output `Buffer*` | `TensorBinding(output → "dst")` |
| sharded writer RTA 0 (`rm_sharded_input…cpp:312`, `tiled…cpp:316`) | output `Buffer*` | `TensorBinding(output → "dst")` |
| reader CTA 0, strided writer CTAs 0 and 2, sharded writer CTA 0, borrowed reader CTA 0 | CB indices `c_0` / `c_1` | `DFBBinding`s |
| `TensorAccessorArgs(...)` CTAs in all three own kernels | accessor layout CTAs | carried by the tensor binding |
| reader RTA 7 (`rm_interleaved…cpp:167-175`) | `0`, never read by the kernel | nothing: no kernel-side name, so not declared |
| TensorAccessor 3rd argument at `reader:25`, `strided:73`, `writer:61` | `stick_size` / `output_stick_size` | dropped; the binding's `AlignedPageSize` gives the same bank stride (audit: Class 2 at all three sites). The RTAs stay as named args, because they are also transfer sizes. |
| `DPRINT("dst_addr: ...")` under `#ifdef DEBUG` (`strided:22`, `writer:30`) | prints the dropped address RTA | removed with the address, so a `DEBUG` build still compiles. No factory defines `DEBUG`. |
| kernel-index constants and the FATAL at `rm_interleaved…cpp:26-27`, `:310-323`; the args-size FATAL at `:364-370` | positional patching by kernel index | nothing: the Metal 2.0 override returns names and bindings. The guards' subject is deleted (reported). |

## Applied Patterns

- Two-toucher DFB → assign 1P+1C: `in` in every factory.
- Sync-free and single-ended CBs → self-loop DFB: `out` on the strided writer.
- Conditional / optional resource bindings: `out`, bound only under `LAST_DIM_STRIDED`, with its token used only under that `#ifdef`.
- Borrowed-memory DFB: `in` in both sharded factories.
- Caution: Porting a shared kernel: rung 1 for the borrowed reader, rung 2 for the reader and strided writer, rung 3 for the sharded writer.
- Caution: Named fields stay named; indexed collections become array arguments: one array per legacy block.
- Translating `override_runtime_arguments`: RMInterleaved.

## Deferred / Flagged

- **Preserve RMSharded's legacy bugs**, which the port must not fix:
  - height-padded outputs with C > 1 (the hpad probe: 64/128 and 80/128 rows);
  - unaligned block-shard rows. With Watcher on, the bf16 width-66 block-sharded case trips a NoC alignment error ("invalid address alignment in NOC transaction") on legacy too.
- **Test list (the invoker named the sets; baseline counts with both #68033 checks in place):**
  - `tests/ttnn/unit_tests/operations/data_movement/test_slice_write.py` + `test_slice_write_overlap.py`: 27;
  - `tests/ttnn/unit_tests/operations/data_movement/test_slice.py -k slice_write`: 7;
  - `tests/ttnn/nightly/unit_tests/operations/data_movement/test_slice_for_conv.py -k slice_write`: 91;
  - `tests/ttnn/unit_tests/operations/conv/test_conv2d.py -k test_conv_dram`: 17;
  - pool `-k dram` (`test_adaptive_pool2d.py`, `test_avgpool2d.py`, `test_maxpool2d.py`): 74 passed, 12 skipped;
  - added after a sweep of every test tree: `tests/ttnn/unit_tests/operations/data_movement/test_zero_divisor_guards.py -k slice_write`: 1. It checks composite-level validation only.
  - No slice_write gtest or sweep exists.
- **Bit-exact checks (scratch harnesses, not committed):**
  - the hpad probe;
  - a 21-config RMSharded matrix;
  - an 18-config RMInterleaved matrix, which covers `LAST_DIM`, `LAST_DIM_STRIDED`, outer and all-dim steps, ranks 1, 2 and 5, width-padded outputs, the TILE composite path, and a 3-call cache-hit sequence with different outer begins;
  - a 9-config TiledSharded matrix, which covers height, width and block sharding, both orientations, bf8_b, fp32, `UNPAD_INPUT_WIDTH`, and C = 2.
  - Each saves the full padded output and an adjacent guard tensor, before and after.
- All runs use `validate_program_args` = true and `TT_METAL_WATCHER=10`, on Blackhole only. The one exception is a second RMSharded matrix run with both off, so the bf16 width-66 case runs to completion and its output can be compared. Wormhole is not available locally.
