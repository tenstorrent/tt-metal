# Metal 2.0 Audit Findings — `ttnn/cpp/ttnn/operations/ccl/mesh_partition`

- **`MeshPartitionDeviceOperation`** (`device/mesh_partition_device_operation.hpp:23`)
  - `MeshPartition` (`device/mesh_partition_device_operation.hpp:38`, body in `device/mesh_partition_program_factory.cpp`) — the only factory (`program_factory_t = std::variant<MeshPartition>`, `:63`).

The op owns **no kernels**. `MeshPartition::create_at` (`mesh_partition_program_factory.cpp:219-245`) builds one `Program` per mesh coordinate by calling into `data_movement/slice`: it computes that coordinate's slice bounds, runs `SliceDeviceOperation::validate_on_program_cache_miss` and `select_program_factory`, then calls the selected slice factory's **Metal 2.0** `create_program_artifacts`, and builds `Program(device, artifacts.spec)` + `set_program_run_args(artifacts.run_params)` by hand (`:234-242`). `override_runtime_arguments` (`:247-264`) only refreshes the `INPUT` / `OUTPUT` tensor bindings (`slice_metal2_names.hpp` names) on every per-coordinate program via `Program::update_tensor_args`.

Slice factories reachable from mesh_partition (step is always 1, `use_tensor_args` always false — `mesh_partition_program_factory.cpp:167,213`; selection at `slice_device_operation.cpp:426-460`): `SliceTileProgramFactory` (TILE), `SliceRmProgramFactory` (RM), `SliceRmShardedProgramFactory` (RM, height-sharded in+out, aligned W-begin). `SliceRmStrideProgramFactory` and `SliceTileTensorArgsProgramFactory` are unreachable. All slice factories are `MetalV2` on the readiness sheet (`Is able to port?` = `N/A (done)`, ported by #56494).

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `9163e8e4100 2026-12-10 docs(metal_2.0): Case 2 raw-pointer gates route to the ops team`

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/ccl/mesh_partition` |
| **Overall** | **GREEN** — every gate judged from the code clears; two readiness-sheet disagreements recorded as notes for the sheet owner (not gates) |
| **DOps / Factories** | `MeshPartitionDeviceOperation` → `MeshPartition` |
| *Prereqs* — Device 2.0 (every kernel used) | **Yes** — all 7 reachable kernels are slice's Metal 2.0 kernels (DFB / `Noc` / `TensorAccessor(tensor::…)` / `kernel_args.h`) |
| *Prereqs* — Cross-op escapes | Ok (host-side coupling to slice internals — see Team-only) |
| *Feature Support* — overall | GREEN — no Appendix A entry fires |
| *Feature Support* — Variadic-CTA | Ok |
| *TTNN Readiness* — `Is able to port?` (the gate) | Judged from code: **Yes** — no PD step owed (the per-coordinate programs already come from slice's MetalV2 `create_program_artifacts`). Sheet reads `yes (with PD step)`; recorded as a sheet note, not a gate |
| *TTNN Readiness* — Concept (current) | `legacy (MeshWorkload)` (`create_at` + `override_runtime_arguments`) — confirmed |
| *TTNN Readiness* — Execution Model | sheet: `SPMD (+ per-device args)`, `Secretly SPMD Workload?` = `yes` / `Per-coord RTAs` — disagrees with code for RM + last-dim partitions (sheet note; target unchanged) |
| *TTNN Readiness* — Custom hash | No — confirmed (no `compute_program_hash` in the device op) |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No — confirmed |
| *TTNN Readiness* — `override_runtime_arguments` | Yes (legacy-concept signature): `mesh_partition_program_factory.cpp:247-264` — refreshes tensor bindings only |
| *TTNN Readiness* — Pybind `create_descriptor` | No — confirmed (`mesh_partition_nanobind.cpp` binds only the user-facing function) |
| *TTNN Readiness* — Op-owned tensors | No — slice artifacts carry none |
| *TTNN Readiness* — Target concept | `MeshWorkloadSpecFactoryConcept` |
| *Port work* — Offset base pointer | none — the slice RM fold catalogued in the 2026-07-19 triage is gone (offset now rides `src_offset_bytes` through the accessor's `.offset_bytes`) |
| *Port work* — Tensor bindings (per binding) | `INPUT`, `OUTPUT` — already `TensorParameter` bindings in slice's specs (no work) |
| *TTNN Readiness* — TensorParameter relaxation | `none` (clears) |
| *Port work* — TensorAccessor 3rd arg | none — no reachable accessor passes a 3rd arg |
| *Port work* — CB endpoints | legal — DFBs already declared with P/C bindings by slice's specs |

## Result

**GREEN → brief issued** (`METAL2_PORT_BRIEF.md`).

Each gate was decided from the code (per user direction: the readiness sheet is a prior, not an authority, and may be stale). The sheet's `yes (with PD step)` reflects the factory's outer shape (`create_at`, `legacy (MeshWorkload)`), but the code shows no ProgramDescriptor step is owed: every per-coordinate program is already built from slice's Metal 2.0 `create_program_artifacts`, and the override only refreshes tensor bindings. The only port work is the shell: `create_at` → `create_mesh_workload_artifacts` (target `MeshWorkloadSpecFactoryConcept`, one entry per coordinate). No kernel changes.

Two places where the sheet disagrees with the code are kept below under **Notes for the readiness-sheet owner**. Neither changes the target concept or blocks the port.

## Gate detail

- **TTNN factory concept (`Is able to port?`):** GREEN, judged from the code.
  - Current concept `legacy (MeshWorkload)` (`create_at` + `override_runtime_arguments`, `mesh_partition_device_operation.hpp:50-60`). The recipe gates this concept because such ops usually need a ProgramDescriptor port first. Here that step is not owed: `create_at` gets each coordinate's `ProgramSpec` + `ProgramRunArgs` from slice's Metal 2.0 `Factory::create_program_artifacts` (`mesh_partition_program_factory.cpp:234-242`) and only wraps them in a `Program`; the override (`:247-264`) only re-applies the `INPUT` / `OUTPUT` tensor bindings. This is the WRAP idea (PD step already done) with a Metal 2.0 inner instead of a descriptor inner.
  - No blocking signal in the code: no `get_dynamic_runtime_args`, no smuggled RTA pointer, no op-owned tensors (so `MeshWorkloadSpecFactoryConcept` fits), relaxation `none`, `Known op issues` blank.
  - Primary columns that match the code: `Concept`, `Custom hash` (no), `get_dynamic_runtime_args` (no), `Override runtime args method? (PD only)` = `n/a`, `Pybind descriptor` (no), `Op-owned tensors?` (no), factory set 1:1.
  - The sheet's `Is able to port?` = `yes (with PD step)` and its `Secretly SPMD Workload?` value disagree with the code; both are under *Notes for the readiness-sheet owner* below, not gates.
- **Device 2.0 (every kernel used):** GREEN. All reachable kernels are slice's ported Metal 2.0 kernels (owning family `data_movement/slice`, plus one `eltwise/unary` writer):

  | Kernel | Factory | Notes |
  |---|---|---|
  | `data_movement/slice/device/kernels/dataflow/reader_unary_unpad_dims_interleaved_start_id.cpp` | Tile (WH/BH) | `TensorAccessor(tensor::src)`, DFB, `Noc` |
  | `data_movement/slice/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp` | Tile (WH/BH) | `TensorAccessor(tensor::dst)`, DFB |
  | `data_movement/slice/device/kernels/dataflow/reader_unary_unpad_dims_interleaved_batched.cpp` | Tile (Quasar batched path only) | DFB `get_write_ptr()` method |
  | `eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id_batched.cpp` | Tile (Quasar batched path only) | DFB `get_read_ptr()` method |
  | `data_movement/slice/device/kernels/dataflow/slice_reader_unary_unpad_dims_rm_interleaved_start_id.cpp` | Rm | `noc_async_read_sharded(noc, …)` from `data_movement/common/kernels/common.hpp:500` — Device 2.0 (`Noc` + accessor `.page_id/.offset_bytes`) |
  | `data_movement/slice/device/kernels/dataflow/slice_writer_unary_stick_layout_interleaved_start_id.cpp` | Rm | `noc_async_write_sharded(noc, …)`, same helper family |
  | `data_movement/slice/device/kernels/dataflow/slice_reader_unary_unpad_dims_rm_sharded.cpp` | RmSharded | `BankView` + `LocalTensorAccessor` |

  No raw `noc_async_*`, address generators, CB-index free functions or semaphores. (Unreachable `strided_slice_*_rm_*` kernels still build `TensorAccessor(args, addr)` the legacy way — not used by mesh_partition, not audited.)
- **Feature compatibility:** GREEN — no gate fired.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | |
  | CBDescriptor `address_offset` (non-zero) | N/A | no CBDescriptors at all (DFB specs) |
  | GlobalSemaphore in a compute kernel | N/A | no semaphores, no compute kernels |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | no GlobalSemaphore |
  | Fabric mux | N/A | no fabric — mesh_partition is purely local per device |
  | RPCM with per-route or auto-selected links | N/A | |
  | MeshSocket | N/A | |
  | Fused CCL op signalers | N/A | |

- **CB endpoints (GATE-free):** legal. `SliceTileProgramFactory`: `TILE_IN` reader PRODUCER / writer CONSUMER. `SliceRmProgramFactory`: `RM_IN` reader PRODUCER / writer CONSUMER. `SliceRmShardedProgramFactory`: no DFBs (single reader writes the output shard through `LocalTensorAccessor`). Scratchpads (`TILE_ID_PER_DIM`, `RM_ID_PER_DIM`) are not CBs. All already expressed in slice's specs; nothing for this port.
- **Offset base pointers:** GREEN. The triage doc (`2026-07-19_offset_base_pointers.md:63`) lists slice RM reader RTA[0] = `input->address() + begins_bytes − misalignment`. That is stale: the RM reader now binds `tensor::src` and applies `src_offset_bytes = begins_bytes − misalignment` (`slice_program_factory_rm.cpp:106`, RTA name at `:414`) through `noc.async_read(tensor, …, {.page_id, .offset_bytes})` (`common.hpp:503`). No address RTA anywhere — no fold.
- **TensorParameter analysis (Case 2):** GREEN. Both bindings (`INPUT`, `OUTPUT`) are already `TensorParameter`s; kernels use `TensorAccessor(tensor::…)`, `BankView`, `LocalTensorAccessor`. No raw base.
- **TensorAccessor 3rd argument:** N/A — no reachable accessor passes a 3rd argument (all built from binding tokens). The 3rd-arg triage's slice row (Class 1 + Special base-offset) predates the slice port and no longer applies to these kernels.

## Notes for the readiness-sheet owner  *(not gates)*

1. **`Is able to port?` = `yes (with PD step)` / `Concept` = `legacy (MeshWorkload)`.** The `Concept` cell matches the outer shape, but the PD step is not owed: the inner per-coordinate programs are already Metal 2.0 (slice `create_program_artifacts`, `mesh_partition_program_factory.cpp:234-242`). Suggest `yes` (or a WRAP-like marker) for this row.
2. **`Secretly SPMD Workload?` = `yes` / `Why secretly SPMD?` = `Per-coord RTAs`.** True for TILE layout and for any `dim` other than the last. For row-major inputs split along the last dim, coordinates differ in more than RTA values:
   - `SliceRmShardedProgramFactory` bakes `begins_bytes = slice_start[-1] * element_size` into a compile-time arg (`slice_program_factory_rm_sharded.cpp:285,328`; `constexpr` in `slice_reader_unary_unpad_dims_rm_sharded.cpp:19`), different on every coordinate.
   - `SliceRmProgramFactory` sizes its DFB entry from `misalignment = begins_bytes % alignment` (`slice_program_factory_rm.cpp:39-40,204-208`; chunking gated on it at `:219`), so coordinates can differ in DFB layout.
   - `SliceDeviceOperation::select_program_factory` can pick `RmSharded` on some coordinates and `Rm` on others (`slice_device_operation.cpp:439-456`).

   Doesn't change the target: `MeshWorkloadSpecFactoryConcept` with one entry per coordinate, as the legacy op already builds.

## Port-work summary  *(mirrors the brief)*

- **Tensor bindings:** none to add — `INPUT` / `OUTPUT` already bound in slice's specs.
- **TensorParameter relaxation:** none.
- **TensorAccessor 3rd arg:** none.
- **CB endpoints:** all legal.
- **The whole port is the shell:** replace `create_at` + `override_runtime_arguments` with `create_mesh_workload_artifacts(attrs, tensor_args, ret, tensor_coords)` that, per coordinate in `tensor_coords.coords()`, runs the existing `compute_slice_parameters` + `SliceOp::validate_on_program_cache_miss` + `SliceOp::select_program_factory` + `Factory::create_program_artifacts`, and emits `{range = MeshCoordinateRange(coord), spec, run_params}` (keep one entry per coordinate — the legacy granularity; coordinates can differ in factory/CTA, see Gate detail). Delete the hand-built `Program p(device, spec); p.set_program_run_args(...)`.

## Heads-ups  *(mirrors the brief)*

- **Cross-op / shared kernels:** mesh_partition borrows **all** its kernels and its spec builders from `data_movement/slice` (and one writer from `eltwise/unary`). No kernel file changes in a mesh_partition port. Any slice contract change (factory names, `create_program_artifacts` signature, `slice_metal2_names.hpp` `INPUT`/`OUTPUT`) breaks mesh_partition — it already did a hand-rolled MetalV2 adaptation when slice was ported (#56494).
- **Indexed-collection args:** none for this port (slice's varargs are already declared by slice).
- **Override translation:** the legacy override only refreshes the two tensor bindings, with `ValidationMode::FULL` on the first program and `SKIP` on the rest (`:259-263`). On `MeshWorkloadSpecFactoryConcept` with **no** override the framework refreshes tensor bindings per range itself, which is the same behaviour; a translated override would return `ProgramRunArgs{.tensor_args = {INPUT, OUTPUT}}`. Either is faithful; the FULL-then-SKIP validation detail is a host-cost micro-optimization the framework path may or may not reproduce.
- **Tests / smallest mesh:** `tests/nightly/t3000/ccl/test_mesh_partition.py` (2x4, TILE, dims 0-3, cluster_axis 0/1/None, trace + cache-entry assertions), `models/demos/deepseek_v3/tests/unit/test_mesh_partition.py`. No fabric needed. Add an RM last-dim case (sharded and interleaved) when porting — that's the path where coordinates differ in CTA/DFB layout and current tests are TILE-only.

## Team-only

- **Out-of-directory coupling & donor shape:** ✓ clean (no kernels owned, so no `#include` escapes of its own). Host-side coupling: `mesh_partition_program_factory.cpp:114-115,133,228-237,252-257` reaches into `SliceDeviceOperation` internals (validate, `select_program_factory`, per-factory `create_program_artifacts`, `slice_metal2_names`). Borrowed kernel files (all already Metal 2.0; no `_metal2` forks needed — they *are* the Metal 2.0 kernels): the 7 in the Device 2.0 table. Consumers of mesh_partition itself (callers, not kernel borrowers): `experimental/ccl/composite_common.cpp`, `experimental/ccl/moe_compute/moe_compute_utils.cpp`, `ttnn/ttnn/operations/ccl.py`, many models (deepseek_v3, qwen36, gemma4, `models/common/rmsnorm.py`). They call the op API, so a port doesn't affect them.
- **Relaxation candidates:** none noted.
- **TTNN factory analysis:** concept `legacy (MeshWorkload)` (`mesh_partition_device_operation.hpp:50-60`); execution model: one program per coordinate, differing per coordinate in slice bounds → RTAs (`start_id`, `id_per_dim`, `src_offset_bytes`, `misalignment`) for TILE / non-last-dim, and additionally CTAs / DFB sizes / factory choice for RM last-dim (Gate detail). No op-owned tensors, no GlobalSemaphores, no custom hash, no `get_dynamic_runtime_args`, no pybound `create_descriptor`; override at `mesh_partition_program_factory.cpp:247`.

## Misc anomalies

- `mesh_partition_device_operation.cpp:44-45`: `output_shape` and `output_padded_shape` are both `output_spec.padded_shape()`, so the TILE padding check at `:65-71` compares a value with itself and never fires. Already tracked: issue #64626, open draft PRs #65012 (this fix) and #64785 (part-tile shares).
- `mesh_partition_device_operation.hpp:39-44`: `OverrideRuntimeArgsCallback` typedef is dead (unused).

## Recipe notes

- **WRAP definition misses a MetalV2 inner.** `metal2_audit.md` "Routing" → "Except a WRAP" (and `ccl_port.md` "The WRAP shape") only covers a `legacy (MeshWorkload)` shell over `DescriptorMeshWorkloadAdapter<Inner>` with a descriptor inner. mesh_partition is a `create_at` shell whose inner is a **MetalV2** factory (`create_program_artifacts`, wrapped by hand into a `Program`). The PD step is even less owed than for a WRAP. Suggest extending the exception to "a `legacy (MeshWorkload)` shell whose per-coordinate programs come from a descriptor *or MetalV2* factory, and whose override only re-applies caller semaphores and/or tensor bindings", and having the sheet classify it (the `Concept` cell `legacy (MeshWorkload)` is factually right; only the derived `yes (with PD step)` misleads).
- **`Secretly SPMD Workload?` is per-factory but can be per-config.** The column has one value per factory, but whether coordinates differ in CTAs can depend on layout/dim (here: RM + last-dim only). The recipe treats any primary-column mismatch as "spreadsheet broken", which is heavy for a value that doesn't change the target concept. A "config-dependent" value, or guidance on how to grade a mismatch that does not affect `Porting Target`, would help.
- **Triage docs stale for slice:** both `2026-07-19_offset_base_pointers.md:63` (slice RM Type 2 "canonical case") and `2026-07-06_tensor_accessor_3rd_arg_triage.md:75,139` (slice Class 1 + Special) describe pre-#56494 slice; the ported kernels have neither. The offset doc's "Code-path scope" paragraph still uses slice as its example.
