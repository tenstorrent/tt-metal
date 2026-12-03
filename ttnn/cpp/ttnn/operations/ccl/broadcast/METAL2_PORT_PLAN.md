# Port Plan — ccl/broadcast

Port plan for `ccl/broadcast`, ported from a `WorkloadDescriptor` factory to Metal 2.0.
Written during the inventory and planning steps; committed alongside the port for review.

Ported in the same change as `ccl/all_broadcast` (its plan is `ccl/all_broadcast/METAL2_PORT_PLAN.md`).
The invoker assigned both ops, which are the only binders of this op's four kernels, so the kernels
are converted **in place** (rung 3 of *Caution: Porting a shared kernel*). This plan carries the
kernel-side plan for both ops.

## Legacy Inventory

### Legacy factory shape
- Concept: `WorkloadDescriptor` factory (`BroadcastProgramFactory::create_workload_descriptor`,
  `device/broadcast_program_factory.cpp:298`). Methods live on a factory struct in a one-alternative
  `program_factory_t` variant (`device/broadcast_device_operation.hpp:30`), not on the device op.
- Per-coordinate body: `build_broadcast_descriptor_at` (`:27`); one `ProgramDescriptor` per coordinate,
  `range = MeshCoordinateRange(coord)` (`:320-330`). No `merge_per_device_programs`, no
  `override_runtime_arguments`, no `get_dynamic_runtime_args`.
- Variants: one factory. Kernel sources are selected at run time by layout (`tilized`): TILE or ROW_MAJOR
  reader + writer pair (`:193-195`, `:204-206`).
- Custom `compute_program_hash`: none. Backdoor `attribute_values` at
  `device/broadcast_device_operation_types.hpp:53-58` — left intact.
- Op-owned tensors: none. Op-owned `GlobalSemaphore`s: two (`:310-313`), then `Synchronize` (`:317`).

### Kernels
| unique_id | source | core_ranges | CTAs (positional) | RTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|
| reader (TILE) | `device/kernels/broadcast_tile_reader.cpp` | `sender_worker_core_range` | 0 `cb0_id`, 1 `packet_size_in_pages`, 2 `tensor0_page_size`, 3 `is_sender`, 4.. `TensorAccessorArgs(input)` | 0 `Buffer*` input, 1 `tile_id_start`, 2 `tile_id_end` | none | O2 (unset, DM) | `ReaderConfigDescriptor{}` |
| reader (RM) | `device/kernels/broadcast_rm_reader.cpp` | same | 0 `cb0_id`, 1 `page_size`, 2 `row_size` (**dead**), 3 `num_rows_per_packet`, 4 `num_packets_per_page`, 5 `max_packet_size`, 6 `is_sender`, 7.. `TensorAccessorArgs(input)` | 0 `Buffer*` input, 1 `row_id_start`, 2 `row_id_end` | none | O2 | `ReaderConfigDescriptor{}` |
| writer (TILE) | `device/kernels/broadcast_tile_writer.cpp` | same | 0 `cb0_id`, 1 `packet_size_in_pages`, 2 `tensor0_page_size`, 3 `num_targets_forward_direction`, 4 `num_targets_backward_direction`, 5 `is_sender`, 6 `start_distance_in_hops_forward`, 7 `range_hops_forward`, 8 `start_distance_in_hops_backward`, 9 `range_hops_backward`, 10.. `TensorAccessorArgs(output)` | 0 `Buffer*` output, 1 `out_ready_sem_bank_addr` (GlobalSemaphore), 2 `tile_id_start`, 3 `tile_id_end`, 4 `wait_output_semaphore`, 5 `reset_global_semaphore`, 6 `out_ready_sem_noc0_x`, 7 `out_ready_sem_noc0_y`, 8 `out_ready_sem_wait_value`, 9 `barrier_sem` (GlobalSemaphore), 10 `barrier_sem_noc0_x`, 11 `barrier_sem_noc0_y`, 12 `num_connections`, 13.. RPCM connection args | `API_TYPE_Linear` (+`FABRIC_2D` on 2D), injected by the fabric helper | O2 | `WriterConfigDescriptor{}` |
| writer (RM) | `device/kernels/broadcast_rm_writer.cpp` | same | 0 `cb0_id`, 1 `page_size`, 2 `row_size` (**dead**), 3 `max_packet_size`, 4 `num_rows_per_packet`, 5 `num_packets_per_row`, 6 `num_targets_forward_direction`, 7 `num_targets_backward_direction`, 8 `is_sender`, 9-12 hop args, 13.. `TensorAccessorArgs(output)` | as TILE writer, with `row_id_start` / `row_id_end` | as above | O2 | `WriterConfigDescriptor{}` |

`ReaderConfigDescriptor{}` / `WriterConfigDescriptor{}` resolve to the standard reader `(RISCV_1, NOC_0,
DEDICATED)` / writer `(RISCV_0, NOC_1, DEDICATED)` triples. `grep opt_level` on the factory: no hits.

### CBs
| index | total_size | core_ranges | data_format | page_size | tile |
|---|---|---|---|---|---|
| `c_in0` | TILE: `3 * num_pages_per_packet * aligned_page_size`; RM: `3 * buffer_page_size * num_rows_per_packet` | `sender_worker_core_range` | `datatype_to_dataformat_converter(input.dtype())` | TILE: `aligned_page_size`; RM: `buffer_page_size` | not set |

Touch census: reader `reserve_back`/`push_back` (FIFO producer), writer `wait_front`/`pop_front` (FIFO
consumer) on the sender coordinate; on other coordinates neither kernel touches it at run time, but both
name it (the reader inside a plain `if (is_sender)`, the writer unconditionally). → 1P+1C, unconditional.

### Semaphores
None (program semaphores). GlobalSemaphores (op-allocated):

| index | legacy name | `create_global_semaphore` args | kernel use |
|---|---|---|---|
| 0 | `init_barrier_semaphore` | `(mesh_device, available_cores, 0)` | writer RTA 9 `barrier_sem` |
| 1 | `final_barrier_semaphore` | same | writer RTA 1 `out_ready_sem_bank_addr` |

Fabric: writer, per worker core `sender_worker_cores[link]`, `append_routing_plane_connection_manager_rt_args(
*mesh_device, self, dst_nodes, {link}, …)` with `dst_nodes` = forward neighbour then backward neighbour, each
only if present (`:268-287`). One explicit link per core. Kernel: `open_connections(fabric_connection,
num_connections, arg_for_fab)`.

### Tensor accessors
| host site | originating Tensor | RTA slot (host) | CTA |
|---|---|---|---|
| `:237` | `input_tensor` | reader RTA 0 (`Buffer*`) | `TensorAccessorArgs(input_tensor.buffer())` `:190` |
| `:289-290` | `tensor_return_value` | writer RTA 0 (`Buffer*`, leading) | `TensorAccessorArgs(tensor_return_value.buffer())` `:191` (#68119 present) |

### Work split
Per link `link` on core `sender_worker_cores[link]` (one worker per link, `choose_worker_cores`):
`[input_tile_id_start, input_tile_id_end)` from `base_pages_per_worker` / `remainder` (`:229-235`),
scaled by `num_width_shards`. Not `split_work_to_cores`; no per-group CTAs.

### Shared kernels
All four kernels are **lent** to `ccl/all_broadcast` (`all_broadcast_program_factory.cpp:200-211`). Census
(`grep -rl` of each filename under `ttnn/cpp/ttnn/operations/`, `tt_metal/`, `tests/`, `models/`): the only
binders are `ccl/broadcast` and `ccl/all_broadcast`; `experimental/ccl/all_gather_async` binds its **own**
copies of `broadcast_rm_*` (different path); a model comment names the writer. No `_metal2` fork exists.
**Rung 3 (convert in place):** the invoker explicitly assigned both ops in this change.

### Flags
- Dead CTA `row_size` (RM kernels, index 2; reader `:146`, writer `:168`): no kernel reads index 2.
- `CircularBufferConfig` is used only to compute `total_size` / `page_size` for the `CBDescriptor`.

## TTNN ProgramFactory

- **Concept (inherited from audit)**: `MeshWorkloadSpecFactoryConcept` — `create_mesh_workload_artifacts`,
  one `PerCoordProgram` per coordinate, `range = MeshCoordinateRange(coord)`. No override.
- **Custom `compute_program_hash`**: none; backdoor `attribute_values` (`broadcast_device_operation_types.hpp:53-58`) left intact.
- **Implementation notes**: the two op-allocated `GlobalSemaphore`s move into
  `MeshWorkloadArtifacts::global_semaphores` (filled before taking references), with the allocation calls
  and `Synchronize` unchanged. The device-op class is untouched: the struct name and the variant stay; only
  the method in `broadcast_program_factory.hpp` changes.

## Planned Spec Shape

Per coordinate (one `ProgramSpec` each):
- **KernelSpecs**: `reader` (tile or RM reader source), `writer` (tile or RM writer source). DM configs
  `create_reader_datamovement_config()` / `create_writer_datamovement_config()` (values match legacy).
  No `opt_level` (DM default O2 = legacy).
- **DataflowBufferSpecs**: `in0` — `entry_size` = legacy page size, `num_entries` = legacy
  `total_size / page_size` (TILE `3 * num_pages_per_packet`, RM `3 * num_rows_per_packet`),
  `data_format_metadata = df`. Reader PRODUCER, writer CONSUMER, on every coordinate.
- **SemaphoreSpecs**: none.
- **GlobalSemaphoreParameters**: `out_ready` (← `final_barrier_semaphore`, index 1), `barrier`
  (← `init_barrier_semaphore`, index 0). Bound to the writer.
- **TensorParameters**: `src` (input, bound to reader as `tensor::src`), `dst` (output, bound to writer as
  `tensor::dst`), on every coordinate.
- **Fabric**: `ProgramSpec::advanced_options.fabric_connections` = one `FabricConnectionsSpec` `routes`,
  targets = present neighbours in legacy order (forward, backward) resolved per `ccl_port.md`'s
  `fabric_target` (1D: direction; 2D: peer node), `links` = `{sender_worker_cores[link] → link}`. Writer
  binds it as `fabric::routes`.
- **WorkUnitSpecs**: one, `{reader, writer}` on `sender_worker_core_range`.
- **Per-coordinate programs**: one per `tensor_coords.coords()` entry. Values differing per coordinate:
  `is_sender` (`:131`), `num_targets_forward/backward` (`:65-66`), hop CTAs (`:177-188`), fabric targets
  (`:268-277`), `wait_output_semaphore` / `reset_global_semaphore` (`:243-244`).

## Preserved Multiplicity

none — no work-split multiplicity in legacy (one reader + one writer descriptor per program).

## Dropped Plumbing

| legacy location | legacy form | Metal 2.0 replacement |
|---|---|---|
| reader RTA 0 (`:237`) | `input_tensor.buffer()` | `TensorBinding{src}` → `TensorAccessor(tensor::src)` |
| reader CTAs 4.. / 7.. (`:190`) | `TensorAccessorArgs(input)` | binding |
| writer RTA 0 (`:250`, `:289-290`) | placeholder + leading `Buffer*` | `TensorBinding{dst}` → `TensorAccessor(tensor::dst)` |
| writer CTAs 10.. / 13.. (`:191`) | `TensorAccessorArgs(output)` | binding |
| reader/writer CTA 0 (`:136`, `:144`, `:156`, `:166`) | `src0_cb_index` (`c_in0`) | `DFBBinding{in0}` → `dfb::in0` |
| RM reader/writer CTA 2 (`:146`, `:168`) | `row_size` (dead, never read) | dropped — the kernel declares no such arg |
| writer RTA 1 (`:251`) | `semaphore.address()` | `GlobalSemaphoreBinding{out_ready}` → `GlobalSemaphore(global_sem::out_ready).address()` |
| writer RTA 9 (`:259-260`) | `barrier_semaphore.address()` | `GlobalSemaphoreBinding{barrier}` → `GlobalSemaphore(global_sem::barrier).address()` |
| writer RTAs 13.. (`:279-287`) | RPCM connection args | `FabricConnectionBinding{routes}` → `open_connections(fabric_connection, fabric::routes)` |
| writer define `API_TYPE_Linear` | injected by the RPCM helper | dropped (no kernel reads it) |
| all remaining positional CTAs / RTAs | positional | named, using the kernel's variable names |

`num_connections` stays a named RTA (it also sizes `PacketHeaderPool::allocate_header_n`).

## Applied Patterns

- Two-toucher DFB → 1P+1C: `in0`, reader PRODUCER, writer CONSUMER.
- Multi-variant factory: runtime source selection by `tilized` inside the per-coordinate builder; tile and
  RM sources use different CTA/RTA names (the kernels' own variable names).
- Unity-build hygiene: spec-name constants and `fabric_target` inside
  `namespace { namespace CMAKE_UNIQUE_NAMESPACE { … } }` (`ccl/` is a unity build, and `all_broadcast` uses the
  same names).
- `ccl_port.md`: op-allocated `GlobalSemaphore`s, kernel-side `GlobalSemaphore(...).address()`,
  RoutingPlaneConnectionManager → `FabricConnectionsSpec` with several targets.

## Deferred / Flagged

- `ccl_port.md`'s `fabric_target` returns one target; an RPCM spec has several, so the factory resolves
  each `dst_node` and collects them into one `Fabric1DTargets` / `Fabric2DTargets`.
- Legacy RPCM resolves directions with `control_plane.get_forwarding_direction`; `fabric_target` scans for
  an immediate neighbour. Both targets here are immediate neighbours, so they agree (audit recipe note).
