# Port Plan — ccl/all_broadcast

Port plan for `ccl/all_broadcast`, ported from a `WorkloadDescriptor` factory to Metal 2.0.
Written during the inventory and planning steps; committed alongside the port for review.

Ported in the same change as `ccl/broadcast`, which owns the four kernels this op runs. The kernels are
converted in place (rung 3, both binders assigned); the kernel-side plan, the binding vocabulary and the
shared-kernel census are in `ccl/broadcast/METAL2_PORT_PLAN.md`. This plan covers this op's factory.

## Legacy Inventory

### Legacy factory shape
- Concept: `WorkloadDescriptor` factory (`AllBroadcastProgramFactory::create_workload_descriptor`,
  `device/all_broadcast_program_factory.cpp:327`), on a factory struct in a one-alternative
  `program_factory_t` (`device/all_broadcast_device_operation.hpp:31`).
- Per-coordinate body: `build_program_descriptor_at` (`:29`); one `ProgramDescriptor` per coordinate
  (`:362-366`). No merge, no override, no `get_dynamic_runtime_args`.
- Variants: one factory; TILE / ROW_MAJOR source selection by `tilized` (`:200-202`, `:209-211`), same four
  kernels as `ccl/broadcast`.
- Custom `compute_program_hash`: none, no backdoor.
- Op-owned tensors: none. Op-owned `GlobalSemaphore`s: two, buffer type `L1_SMALL` when
  `use_l1_small_for_semaphores` else `L1` (`:346-351`), then `Synchronize` (`:355`).

### Kernels
Identical CTA / RTA layout to `ccl/broadcast` (see its plan), with these value differences:
- `is_sender` CTA hard-wired `true` (`:139`, `:150`, `:161`, `:174`).
- Writer RTAs: `wait_output_semaphore = reset_global_semaphore = (link == 0)` (`:254-255`);
  `out_ready_sem_wait_value = ring_size * num_links` (`:256`).
- Writer RTA 0 placeholder `output_tensors[ring_index].buffer()->address()` (`:265-267`), replaced by a
  `Buffer*` after the fabric helper (`:313-319`).
- Writer accessor args from `output_tensors[ring_index]` (`:189`, `:192`; #68119 present).
- Configs `ReaderConfigDescriptor{}` / `WriterConfigDescriptor{}`; no `opt_level` (grep: no hits).

### CBs
| index | total_size | core_ranges | data_format | page_size | tile |
|---|---|---|---|---|---|
| `c_in0` | TILE `cb_num_pages * aligned_page_size`; RM `3 * buffer_page_size * num_rows_per_packet` (`:105`, `:117`) | `sender_worker_core_range` | `df` | TILE `aligned_page_size`; RM `buffer_page_size` | not set |

Every coordinate is a sender: reader FIFO producer, writer FIFO consumer → 1P+1C.

### Semaphores
None (program). GlobalSemaphores: index 0 `init_barrier_semaphore` → writer `barrier_sem` (RTA 9, `:276`);
index 1 `final_barrier_semaphore` → writer `out_ready_sem_bank_addr` (RTA 1, `:268`).
Fabric: RPCM per worker core, `{link}`, `dst_nodes` = forward then backward if present (`:283-307`).

### Tensor accessors
| host site | originating Tensor | RTA slot (host) |
|---|---|---|
| `:248` | `input` | reader RTA 0 (`Buffer*`) |
| `:315` | `output_tensors[ring_index]` | writer RTA 0 (`Buffer*`) |

### Work split
As `ccl/broadcast`: one worker core per link, page ranges from `base_pages_per_worker` / `remainder`
(`:236-242`).

### Shared kernels
All four kernels are **borrowed** from `ccl/broadcast/device/kernels/`; converted in place in this change
(rung 3) together with `ccl/broadcast`, their only other binder.

### Flags
- Dead CTA `row_size` (RM kernels, index 2, `:146`, `:168`).
- Writer RTA 0 placeholder computed then discarded (`:265-267`).

## TTNN ProgramFactory

- **Concept (inherited from audit)**: `MeshWorkloadSpecFactoryConcept`; one `PerCoordProgram` per
  coordinate, `range = MeshCoordinateRange(coord)`; no override.
- **Custom `compute_program_hash`**: none.
- **Implementation notes**: the per-coordinate output is `output_tensors[ring_index]`, an element of
  `tensor_return_value` — its `MeshTensor` is bound by reference, never copied.

## Planned Spec Shape

Same per-coordinate shape as `ccl/broadcast` (KernelSpecs `reader` / `writer`, DFB `in0`, TensorParameters
`src` / `dst`, GlobalSemaphoreParameters `out_ready` / `barrier`, one `FabricConnectionsSpec` `routes`, one
WorkUnitSpec on `sender_worker_core_range`), with `dst` = `output_tensors[ring_index]`.
Values differing per coordinate: `ring_index`-derived hop counts and hop CTAs, fabric targets, the bound
output tensor.

## Preserved Multiplicity

none — no work-split multiplicity in legacy.

## Dropped Plumbing

As `ccl/broadcast`, plus:

| legacy location | legacy form | Metal 2.0 replacement |
|---|---|---|
| `:265-267` | writer RTA 0 placeholder address | dropped with the RTA (`TensorBinding{dst}`) |
| `:313-319` | `RTArgList` rebuild putting `Buffer*` at index 0 | dropped (named RTAs, `TensorBinding{dst}`) |

## Applied Patterns

As `ccl/broadcast` (two-toucher 1P+1C, runtime source selection, unity-build `CMAKE_UNIQUE_NAMESPACE`,
`ccl_port.md` op-allocated GlobalSemaphores and RPCM).

## Deferred / Flagged

- 2-device `Ring` is not forced to `Linear` in this op; forward and backward resolve to the same chip. Legacy
  RPCM `TT_FATAL`s on it; the port's exclusive-link check will reject it too. Expected, not a regression.
