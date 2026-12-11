# Metal 2.0 Port Brief — `ttnn/cpp/ttnn/operations/ccl/mesh_partition`

> Audit cleared all gates. This is your actionable input; the full record is in `METAL2_PREPORT_AUDIT.md`.

**Gates cleared:** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ (judged from code; no PD step owed) · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `9163e8e4100 2026-12-10 docs(metal_2.0): Case 2 raw-pointer gates route to the ops team` *(carry this line into the port report's Provenance section)*

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`). Carry them forward:

- **Current concept:** `legacy (MeshWorkload)` shell — `MeshPartition::create_at` (`device/mesh_partition_program_factory.cpp:219-245`) + `override_runtime_arguments` (`:247-264`). The per-coordinate programs are **already Metal 2.0**: `create_at` calls the selected slice factory's `create_program_artifacts` and wraps the spec in a `Program` by hand (`:234-242`). No ProgramDescriptor step exists or is owed.
- **Op-owned tensors:** none (slice artifacts carry none; `MeshWorkloadArtifacts` has no slot for them anyway).
- **Target concept:** `MeshWorkloadSpecFactoryConcept`. Ported-from per-coordinate entry point: `create_at`, `mesh_partition_program_factory.cpp:219`. What varies per coordinate: the slice bounds (`compute_slice_parameters`, `:136-215`) → for TILE / non-last-dim only RTAs (`start_id`, `id_per_dim`, `src_offset_bytes`, `misalignment`); for row-major last-dim also CTAs (`begins_bytes`), DFB sizes, and even which slice factory is picked. So keep **one entry per coordinate**, `range = ttnn::MeshCoordinateRange(coord)`; do not merge ranges. Override to translate: `mesh_partition_program_factory.cpp:247-264` (refreshes tensor bindings only — see Construct).
- **Gate-cleared, confirmed absent:** a `TensorParameter relaxation` that is neither `none` nor an analysis pointer · `get_dynamic_runtime_args`. (No custom hash, no pybound `create_descriptor` either.)
- **No fabric, no GlobalSemaphores** — `ccl_port.md` constructs don't apply; mesh_partition is a per-device local slice.

## Construct — to do

The port is host-side only, in `device/mesh_partition_device_operation.hpp` and `device/mesh_partition_program_factory.cpp`. **No kernel changes** — all kernels are slice's, already Metal 2.0.

1. Keep the struct name `MeshPartition` so `program_factory_t` is unchanged. Replace `create_at`, `shared_variables_t`, `cached_mesh_workload_t` and the dead `OverrideRuntimeArgsCallback` typedef with:
   ```cpp
   static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
       const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&,
       const ttnn::MeshCoordinateRangeSet& tensor_coords);
   ```
   For each `coord` in `tensor_coords.coords()`: run the existing `compute_slice_parameters` + `SliceOp::validate_on_program_cache_miss` + `SliceOp::select_program_factory`, `std::visit` to the factory's `create_program_artifacts(slice_attrs, slice_tensor_args, tensor_return_value)`, and push `{.range = MeshCoordinateRange(coord), .spec = std::move(artifacts.spec), .run_params = std::move(artifacts.run_params)}`. Drop the hand-built `Program p(device, spec); p.set_program_run_args(...)`.
2. **Override.** The legacy override refreshes only `INPUT` / `OUTPUT` tensor bindings (`slice_metal2_names.hpp`). Translate it as `ProgramRunArgs override_runtime_arguments(attrs, tensor_args, ret, const MeshCoordinateRange&)` returning just `tensor_args = {{INPUT, input.mesh_tensor()}, {OUTPUT, ret.mesh_tensor()}}` — refresh exactly that, nothing more. (Dropping the override gives the same behaviour via the framework's per-range tensor refresh; per `ttnn_factory.md`, translate rather than delete.) The legacy FULL-then-SKIP `ValidationMode` loop (`:259-263`) is framework plumbing now; note in the report if the framework validates per range.
3. **Tensor bindings:** none to add — `INPUT` / `OUTPUT` are already `TensorParameter`s inside slice's specs. Make sure the `TensorArgument`s reference `tensor_args.input_tensor` / `tensor_return_value` themselves (identity match), as slice already does.

**TensorParameter relaxation:** `none`.

**TensorAccessor 3rd arg:** none.

**CB endpoints:** all legal — DFBs are declared and bound inside slice's specs (`TILE_IN`, `RM_IN`: reader PRODUCER / writer CONSUMER; RmSharded has none). Nothing to do.

## Watch for

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all 7 kernels are borrowed and already Metal 2.0 — `data_movement/slice/device/kernels/dataflow/{reader_unary_unpad_dims_interleaved_start_id, writer_unary_interleaved_start_id, reader_unary_unpad_dims_interleaved_batched, slice_reader_unary_unpad_dims_rm_interleaved_start_id, slice_writer_unary_stick_layout_interleaved_start_id, slice_reader_unary_unpad_dims_rm_sharded}.cpp` and `eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id_batched.cpp`. Do not touch them; no `_metal2` fork is needed. mesh_partition also depends on slice's host internals (`SliceDeviceOperation` validate/select, each factory's `create_program_artifacts`, `slice_metal2_names.hpp`); don't edit slice.
- **Indexed-collection args:** none (slice's varargs are already declared by slice).
- **Test gap — row-major, last-dim split.** Existing tests are TILE-only (`tests/nightly/t3000/ccl/test_mesh_partition.py`: 2x4 mesh, dims 0-3, cluster_axis 0/1/None, trace + program-cache-entry checks; also `models/demos/deepseek_v3/tests/unit/test_mesh_partition.py`). The path where coordinates genuinely differ in compile-time args, DFB sizes and factory choice — row-major input split on `dim = -1`, both interleaved (with a W-begin that isn't L1-aligned, e.g. `W/N * elem_size` not a multiple of 16) and height-sharded in+out — is untested. Add those cases and run them before and after the port; it's the case that breaks if coordinates get merged or share one spec.
- **Smallest mesh:** 2x4 for the nightly test (fits the 8x P150 box); no fabric required.
- **Known validation bug (not yours to fix):** `mesh_partition_device_operation.cpp:44-45` compares padded shape with itself (#64626; open drafts #65012, #64785). Leave it; expect a rebase conflict if #65012 lands first.
