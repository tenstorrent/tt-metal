# Port Plan — mesh_partition

Port plan for `ccl/mesh_partition`, ported from the legacy `create_at` mesh-workload shell (`MeshWorkloadFactoryConcept`) to Metal 2.0 (`MeshWorkloadSpecFactoryConcept`).
Written during the inventory and planning steps; committed alongside the port for review.

## Legacy Inventory

### Legacy factory shape
- Concept: `MeshWorkloadFactoryConcept`, through `create_at` (per coordinate) + a `void override_runtime_arguments(cached_mesh_workload_t&, ...)` (`device/mesh_partition_device_operation.hpp:38-61`, bodies in `device/mesh_partition_program_factory.cpp:219-264`). The framework synthesizes the workload from `create_at`: one `Program` per coordinate in `tensor_coords.coords()`, range `MeshCoordinateRange(coord)` (`ttnn/api/ttnn/device_operation.hpp:127-143`).
- Factory methods live in `program_factory_t = std::variant<MeshPartition>` (`:63`), not on the device-op struct, so exception 3 (direct descriptor) does not apply.
- Variants: single factory. But each coordinate's program is built by whichever **slice** factory `SliceDeviceOperation::select_program_factory` picks for that coordinate's bounds (`SliceTileProgramFactory`, `SliceRmProgramFactory`, `SliceRmShardedProgramFactory`; Stride and TensorArgs are unreachable: step is always 1 and `use_tensor_args` always false, `mesh_partition_program_factory.cpp:167,213`).
- Each per-coordinate program is **already Metal 2.0**: `create_at` calls the selected slice factory's `create_program_artifacts` and builds `Program(device, artifacts.spec)` + `set_program_run_args(artifacts.run_params)` by hand (`:234-242`).
- Custom `compute_program_hash`: none on `MeshPartitionDeviceOperation` — default reflection-based hash. (Slice has a custom hash, `slice_device_operation.cpp:462`, but mesh_partition never goes through slice's device-op cache path; it only calls slice's factories.)

### Kernels
No kernels owned by mesh_partition. Every `KernelSpec` comes from slice's spec builders, unchanged by this port:

| unique_id (slice name) | source | slice factory |
|---|---|---|
| `tile_reader` / `tile_writer` | `data_movement/slice/device/kernels/dataflow/reader_unary_unpad_dims_interleaved_start_id.cpp` / `writer_unary_interleaved_start_id.cpp` (Quasar batched path: `reader_unary_unpad_dims_interleaved_batched.cpp`, `eltwise/unary/.../writer_unary_interleaved_start_id_batched.cpp`) | `SliceTileProgramFactory` |
| `rm_reader` / `rm_writer` | `slice_reader_unary_unpad_dims_rm_interleaved_start_id.cpp` / `slice_writer_unary_stick_layout_interleaved_start_id.cpp` | `SliceRmProgramFactory` |
| `sharded_reader` | `slice_reader_unary_unpad_dims_rm_sharded.cpp` | `SliceRmShardedProgramFactory` |

CTAs/RTAs/defines/hw_config/opt_level are all set inside slice's `create_program_artifacts` and pass through untouched.

### CBs
None owned. Slice declares its own DFBs (`tile_in`, `rm_in`) and scratchpads (`tile_id_per_dim`, `rm_id_per_dim`) with P/C bindings already.

### Semaphores
none. No GlobalSemaphores, no fabric connections (mesh_partition is a purely local per-device slice).

### Tensor accessors
| host site (file:line) | originating Tensor | binding |
|---|---|---|
| slice factories | `tensor_args.input_tensor` (via slice's `tensor_args_t::input`, a `ttnn::Tensor` copy sharing the same `TensorAttributes`) | `TensorParameter` `input` |
| slice factories | `tensor_return_value` | `TensorParameter` `output` |

No buffer-address RTAs; both already `TensorArgument`s in slice's run args.

### Work split
Inside slice's factories (per coordinate). Not touched.

### Shared kernels
All 7 kernels are *borrowed* from `data_movement/slice` (+1 from `eltwise/unary`) and are already the Metal 2.0 kernels (slice ported in #56494). No `_metal2` fork needed or created — nothing to convert. mesh_partition also depends on slice's host internals (`SliceDeviceOperation::validate_on_program_cache_miss`, `select_program_factory`, each factory's `create_program_artifacts`, `slice_metal2_names.hpp`).

### Flags
- `MeshPartition::OverrideRuntimeArgsCallback` typedef (`mesh_partition_device_operation.hpp:39-44`) is dead. It is part of the factory struct being rewritten, so it goes with it (brief, Construct step 1).

## TTNN ProgramFactory

- **Concept (inherited from audit)**: `MeshWorkloadSpecFactoryConcept`.
- **Custom `compute_program_hash`**: none.
- **Implementation notes**:
  - `create_at` → `create_mesh_workload_artifacts(attrs, tensor_args, ret, tensor_coords)`: loop `tensor_coords.coords()`, per coordinate run the unchanged `compute_slice_parameters` + `SliceOp::validate_on_program_cache_miss` + `SliceOp::select_program_factory`, `std::visit` to `Factory::create_program_artifacts`, push `{MeshCoordinateRange(coord), spec, run_params}`. The hand-built `Program` + `set_program_run_args` go away (the adapter does exactly those two steps).
  - The legacy `void override_runtime_arguments(cached_mesh_workload_t&, ...)` → `ProgramRunArgs override_runtime_arguments(attrs, tensor_args, ret, const MeshCoordinateRange&)` returning `tensor_args = {INPUT, OUTPUT}` only.

## Planned Spec Shape

- KernelSpecs / DataflowBufferSpecs / Scratchpads / TensorParameters / WorkUnitSpecs: exactly what the selected slice factory returns for that coordinate. Unchanged by the port.
- SemaphoreSpecs: none.
- **Per-coordinate programs**: one `PerCoordProgram` per coordinate of `tensor_coords.coords()`, `range = MeshCoordinateRange(coord)` — same set and granularity as the legacy `create_at` synthesis (`device_operation.hpp:137-141`). Values that differ per coordinate come from `compute_slice_parameters` (`mesh_partition_program_factory.cpp:136-215`): `begins[dim]`/`ends[dim]` from the coordinate's cluster index. In slice they become:
  - TILE, any dim / RM, non-last dim: RTAs only (`start_id`, `id_per_dim`, `src_offset_bytes`, `misalignment`).
  - RM, last dim: also a CTA (`begins_bytes`, `slice_program_factory_rm_sharded.cpp`), the `rm_in` DFB entry size (from `misalignment`, `slice_program_factory_rm.cpp`), and the factory choice itself (RmSharded only on L1-aligned W-begin).
  So entries are not merged; no `uses_per_device_run_args`.
- Op-owned tensors: none (`MeshWorkloadArtifacts` has no slot; slice artifacts carry none).

## Preserved Multiplicity

none — no work-split multiplicity owned by mesh_partition; slice's own specs are reused as built.

## Dropped Plumbing

| legacy location (file:line) | legacy form | Metal 2.0 replacement |
|---|---|---|
| `mesh_partition_program_factory.cpp:238-239` | `Program p(*device, artifacts.spec); p.set_program_run_args(artifacts.run_params);` | framework builds the `MeshWorkload` from `MeshWorkloadArtifacts` and applies `run_params` per range |
| `mesh_partition_device_operation.hpp:47-48` | `shared_variables_t {}`, `cached_mesh_workload_t` | none — adapter-owned |
| `mesh_partition_program_factory.cpp:256-263` | `program.update_tensor_args(bindings, FULL then SKIP)` loop over cached programs | returned `ProgramRunArgs::tensor_args`; the adapter loops the ranges and calls `update_program_run_args` |
| `mesh_partition_device_operation.hpp:39-44` | dead `OverrideRuntimeArgsCallback` typedef | removed with the struct rewrite |

No buffer-address RTAs, CB-index CTAs, `TensorAccessorArgs` plumbing, page-size 3rd args, semaphore-ID RTAs or positional CTAs exist in mesh_partition itself.

## Applied Patterns

- [Per-coordinate programs](../../../../../../docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/ai/shared/ttnn_factory.md#per-coordinate-programs-meshworkloadspecfactoryconcept): one entry per coordinate, range = that coordinate.
- [Translating `override_runtime_arguments`](../../../../../../docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/ai/port/metal2_port.md#translating-override_runtime_arguments): mirror set = `{INPUT, OUTPUT}` tensor bindings; no runtime args.

## Deferred / Flagged

- **Override validation mode.** Legacy validated the fresh tensors with `ValidationMode::FULL` on the first coordinate program and `SKIP` on the rest, on every hit, regardless of TTNN's `validate_program_args`. The adapter uses `program_args_validation_mode()` for every range (FULL with `validate_program_args` on, SKIP by default). Host-validation cost only; no device-visible change. Recorded in the report.
- Test gap from the brief: row-major `dim=-1` splits (interleaved and height-sharded, aligned and misaligned W-begin) — added as `test_mesh_partition_rm_last_dim` and run before and after the port.
