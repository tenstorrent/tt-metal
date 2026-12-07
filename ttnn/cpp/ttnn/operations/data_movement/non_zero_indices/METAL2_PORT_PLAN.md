# Port Plan — non_zero_indices

Port plan for `data_movement/non_zero_indices`, ported from the `ProgramDescriptor` API to Metal 2.0.
Written during the inventory and planning steps; committed alongside the port for review.

## Legacy Inventory

### Legacy factory shape
- Concept: `ProgramDescriptorFactoryConcept` — `NonZeroIndicesProgramFactory::create_descriptor` (`device/non_zero_indices_program_factory.cpp:78`), in the one-alternative `program_factory_t` variant (`device/non_zero_indices_device_operation.hpp:222`). Not the direct-descriptor shape, so exception 3 does not apply.
- Variants: single factory. Inside it, two compile-time kernel variants chosen by the `INPUT_IS_TILE` define (ROW_MAJOR path and TILE path). Same kernel source, same CBs, same tensors; only the RTA list after slot 3 differs.
- Custom `compute_program_hash`: none — default reflection-based hash (no `compute_program_hash`, `attribute_values` or `to_hash` in the op).

### Kernels
| unique_id | source | core_ranges | CTAs (positional) | CTAs (named) | RTAs | CRTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|---|---|
| reader | `device/kernels/dataflow/non_zero_indices_sc_reader.cpp` | `{(0,0)}` | 0 `input_cb_index`=0, 1 `output_cb_index_0`=1, 2 `output_cb_index_1`=2, then `TensorAccessorArgs` for input, out_num_indices, out_indices (`:146-153`) | none | core (0,0) only. 0 `input` `Buffer*`, 1 `out_num_indices` `Buffer*`, 2 `out_indices` `Buffer*`, 3 `aligned_output_bytes`. RM: 4 `total_rows`, 5 `elements_per_page`, 6 `aligned_page_size`, 7 `shards_per_row`, 8 `logical_N`, 9 `logical_H`. TILE: 4 `B`, 5 `N`, 6 `logical_H`, 7 `logical_C`, 8 `num_tile_rows`, 9 `num_tile_cols`, 10 `tile_page_size` (`:53-72`, `:167-175`) | none | `NUM_BYTES`=element size; `INPUT_IS_TILE`=1 if TILE; `IS_FLOAT`=1 if floating dtype (`:135-144`) | unset → resolved `O2` (DM) | `ReaderConfigDescriptor{}` → RISCV_1 / NOC_0 / DM_DEDICATED_NOC |

### CBs
| index | total_size | core_ranges | data_format | page_size | tile (if set) |
|---|---|---|---|---|---|
| 0 (`input_cb`) | `input_page_size` (= input `aligned_page_size()`) | `{(0,0)}` | `datatype_to_dataformat_converter(input.dtype())` | `input_page_size` | not set |
| 1 (`output_cb_0`) | `2 * 32` | `{(0,0)}` | `UInt32` | 32 | not set |
| 2 (`output_cb_1`) | `2 * aligned_output_bytes` | `{(0,0)}` | `UInt32` | `aligned_output_bytes` | not set |

No GlobalCircularBuffer, no `address_offset`, no borrowed memory, no aliasing.

### Semaphores
none

### Tensor accessors
| host site (file:line) | originating Tensor | RTA slot (host) |
|---|---|---|
| `program_factory.cpp:151` / kernel `:20`, `:59` (RM), `:145` (TILE) | `input` | 0 |
| `program_factory.cpp:152` / kernel `:21`, `:24` | `out_num_indices` (output 0) | 1 |
| `program_factory.cpp:153` / kernel `:22`, `:25` | `out_indices` (output 1) | 2 |

### Work split
n/a — single core `{0,0}` (`program_factory.cpp:90`).

### Shared kernels
none. `grep -rl non_zero_indices_sc_reader ttnn/cpp/ttnn/operations/` finds only this factory (the quasar-tree mention the audit noted is a test comment, not a binder). No `_metal2` sibling. Converted in place.

### Flags
- The kernel reads `src0_args.is_sharded` as a `constexpr` (`kernel :57`). With `TensorAccessorArgs` gone, the same compile-time fact comes from the accessor type: `!decltype(s0)::DSpec::is_interleaved` (the accessor's `IsInterleaved` is defined as `!is_sharded`). This needs `s0` built one line earlier. Not covered by the recipe; noted as friction.
- The kernel passes `use<CircularBuffer::AddrSelector::WRITE_PTR>(output_cb_N)` as a NoC **source** (`kernel :242`, `:248`). A bare `DataflowBuffer` as a source resolves to its **read** pointer. See Deferred / Flagged.

## TTNN ProgramFactory

- **Concept (inherited from audit)**: `ProgramSpecFactoryConcept`
- **Custom `compute_program_hash`**: none
- **Implementation notes**: `create_descriptor` → `create_program_artifacts` returning `ProgramArtifacts`. No `override_runtime_arguments`, no pybound `create_descriptor`, no op-owned tensors, so no device-op-class edits.

## Planned Spec Shape

- KernelSpecs: one, `reader`, same source, target `{(0,0)}`. `hw_config = create_reader_datamovement_config()` (legacy resolved triple is the reader default). `compiler_options.defines` carries `NUM_BYTES`, `INPUT_IS_TILE` (TILE only), `IS_FLOAT` (float only), unchanged. `opt_level` left at default `O2` (legacy DM default `O2`).
- DataflowBufferSpecs (all self-looped on `reader`, both layouts):
  - `input` — `entry_size = input_page_size`, `num_entries = 1`, `data_format_metadata = input format`.
  - `output_0` — `entry_size = 32`, `num_entries = 2`, `data_format_metadata = UInt32`.
  - `output_1` — `entry_size = aligned_output_bytes`, `num_entries = 2`, `data_format_metadata = UInt32`.
- SemaphoreSpecs: none.
- TensorParameters: `input`, `out_num_indices`, `out_indices`, each from its `MeshTensor::tensor_spec()`. No relaxations.
- WorkUnitSpecs: one, `main`, kernels `{reader}`, target node `(0,0)`.

## Preserved Multiplicity

none — no work-split multiplicity in legacy.

## Dropped Plumbing

| legacy location (file:line) | legacy form | Metal 2.0 replacement |
|---|---|---|
| factory `:169` / kernel `:12` RTA 0 | `input.buffer()` (`Buffer*`) | `TensorBinding(input)` → `TensorAccessor(tensor::input)` |
| factory `:170` / kernel `:13` RTA 1 | `out_num_indices.buffer()` | `TensorBinding(out_num_indices)` |
| factory `:171` / kernel `:14` RTA 2 | `out_indices.buffer()` | `TensorBinding(out_indices)` |
| factory `:147` / kernel `:17` CTA 0 | `input_cb_index = 0` | `DFBBinding(input)` → `dfb::input` |
| factory `:148` / kernel `:18` CTA 1 | `output_cb_index_0 = 1` | `DFBBinding(output_0)` → `dfb::output_0` |
| factory `:149` / kernel `:19` CTA 2 | `output_cb_index_1 = 2` | `DFBBinding(output_1)` → `dfb::output_1` |
| factory `:151-153` / kernel `:20-22` | `TensorAccessorArgs(...).append_to(cta)` + `TensorAccessorArgs<3>()` chain | binding mechanism |
| kernel `:25`, `:59`, `:145` | TensorAccessor 3rd arg (`aligned_output_bytes`, `aligned_page_size`, `tile_page_size`) | dropped (Class 2). The RTAs themselves stay: each is also a transfer size (`:250`, `:82`, `:175`). |
| RTAs 3-10 (positional) | `get_arg_val<uint32_t>(N)` | named RTAs, same names as the kernel variables: `aligned_output_bytes`; RM `total_rows`, `elements_per_page`, `aligned_page_size`, `shards_per_row`, `logical_N`, `logical_H`; TILE `B`, `N`, `logical_H`, `logical_C`, `num_tile_rows`, `num_tile_cols`, `tile_page_size`. The schema follows `INPUT_IS_TILE`. |

## Applied Patterns

- Self-loop DFB binding (`Pattern: Sync-free and single-ended CBs → self-loop DFB`): `input`, `output_0`, `output_1` all bound PRODUCER + CONSUMER on `reader`.
- Pass DFB handles directly: not needed (no LLK / kernel-lib call sites).
- CB wrapper drop: `use<CircularBuffer::AddrSelector::WRITE_PTR>(cb)` → bare `DataflowBuffer` (kernel-side whitelist rule 1 note on pointer-selection wrappers).

## Deferred / Flagged

- **WRITE_PTR wrapper used as a NoC source.** The recipe covers `use<…READ_PTR>` as a source (drop the wrapper) and `use<…READ_PTR>` as a multicast destination (`read_ptr_view`). It does not cover `use<…WRITE_PTR>` as a *source*, and `dataflow_buffer.h` has no write-pointer source view. Dropping the wrapper makes the source the read pointer. At both call sites the two pointers are equal on Gen1: `setup_local_cb_read_write_interfaces` sets `fifo_rd_ptr = fifo_wr_ptr = fifo_addr` at each launch (`tt_metal/hw/inc/internal/circular_buffer_init.h:55,58`), `reserve_back` does not move either, and neither DFB is pushed or popped before its write. So the drop is byte-identical. Recorded as friction.
