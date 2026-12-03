# Metal 2.0 Port Brief — `ttnn/cpp/ttnn/operations/ccl/broadcast`

> Audit cleared all gates. This is your actionable input; the full record is in `METAL2_PREPORT_AUDIT.md`.

**Precondition — check before you start:** your branch must contain PR #68119 (*"broadcast, all_broadcast: write the output with its own layout"*, commit `56da02703f9` at audit time). Confirm `device/broadcast_program_factory.cpp:191` reads `TensorAccessorArgs(tensor_return_value.buffer())`. If it reads `input_tensor.buffer()`, stop: the output binding can't be ported as a syntax swap (see the audit's Result).

**Gates cleared:** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `0a1f8cc2652 2026-12-03 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes` *(carry this line into the port report's Provenance section)*

**Port together with `ccl/all_broadcast`** if your invoker assigns both: they are the only two consumers of these four kernels (see *Watch for*). Its brief is `ccl/all_broadcast/METAL2_PORT_BRIEF.md`.

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`, `ccl_port.md`). Carry them forward:

- **Current concept:** `WorkloadDescriptor`
- **Op-owned tensors:** none. Op-owned `GlobalSemaphore`s: two (`device/broadcast_program_factory.cpp:310-313`).
- **Target concept:** `MeshWorkloadSpecFactoryConcept`. Ported-from entry point: `BroadcastProgramFactory::create_workload_descriptor` (`:298`), per-coordinate body `build_broadcast_descriptor_at` (`:27`). One `PerCoordProgram` per coordinate, `range = ttnn::MeshCoordinateRange(coord)` (`:321-329`). No `override_runtime_arguments`; no `merge_per_device_programs`.
  - **Varies per coordinate:** `is_sender` (`:131`, CTA in both kernels); `num_targets_forward/backward` (`:65-66`, writer CTAs); mcast start/range hop CTAs (`:177-188`); which neighbours exist, hence the fabric targets (`:50-53`, `:268-277`); `wait_output_semaphore` / `reset_global_semaphore` (`:243-244`, writer RTAs).
- **Custom hash:** none. Backdoor `attribute_values` at `device/broadcast_device_operation_types.hpp:53-58` — leave it alone.
- **Gate-cleared, confirmed absent:** a `TensorParameter relaxation` other than `none` · `get_dynamic_runtime_args`.

## Construct — to do

**Tensor bindings** (per binding):

- `input` — **Case 1** → `TensorParameter` from `input_tensor.tensor_spec()`, bound to the reader. Legacy: `Buffer*` RTA 0 (`:237`) + `TensorAccessorArgs(input_tensor.buffer())` CTAs (`:190`). Kernel: `TensorAccessor(tensor0_args, tensor_address0)` (`broadcast_tile_reader.cpp:41`, `broadcast_rm_reader.cpp:43`) → `TensorAccessor(tensor::<name>)`.
- `output` — **Case 1** → `TensorParameter` from `tensor_return_value.tensor_spec()`, bound to the writer. Legacy: `Buffer*` leading RTA 0 (`:289-290`, `emplace_runtime_args_with_leading_buffers`) + `TensorAccessorArgs(tensor_return_value.buffer())` CTAs (`:191`). Kernel: `broadcast_tile_writer.cpp:73`, `broadcast_rm_writer.cpp:75`.
- Bind both on **every** coordinate, sender or not, as legacy passes both everywhere. The reader's accessor sits inside a plain `if (is_sender)` (not `if constexpr`), so the token is referenced on every coordinate.
- Name the tensors for the kernel, not the op (e.g. `tensor::src` in the readers, `tensor::dst` in the writers): `all_broadcast` binds the same kernels.

**TensorParameter relaxation:** `none`. Keep strict matching.

**TensorAccessor 3rd arg:** none.

**CB endpoints:** `c_in0` (`:119-127`) — one DFB, reader PRODUCER, writer CONSUMER, on every coordinate (unconditional, as legacy allocates it). Nothing else.

**GlobalSemaphores** (`ccl_port.md` → *Op-allocated GlobalSemaphores*, *Kernel side*):

- Move the two `create_global_semaphore(mesh_device, available_cores, 0)` calls into `MeshWorkloadArtifacts::global_semaphores`, and keep them and the `Synchronize` (`:317`) exactly as legacy has them. Fill the vector before taking references.
- Index 0 (`init_barrier_semaphore`) is the writer's `barrier_sem` (RTA, `:259-260`); index 1 (`final_barrier_semaphore`) is its `out_ready_sem_bank_addr` (RTA, `:251`). The legacy call passes them swapped by name (`:322-328`: `semaphore = final`, `barrier_semaphore = init`). Keep the mapping, not the names.
- Kernel: replace the two `get_arg_val` reads (`broadcast_tile_writer.cpp:53, 61`; `broadcast_rm_writer.cpp:55, 63`) with `GlobalSemaphore(global_sem::<name>).address()`, keeping the variable names. Leave every `noc_semaphore_*` / packet-header use as is. Drop the `// smuggled-rta-ok` comments with the RTAs.

**Fabric connection** (`ccl_port.md` → *RoutingPlaneConnectionManager*):

- Legacy: `append_routing_plane_connection_manager_rt_args(*mesh_device, sender_fabric_node_id, dst_nodes, {link}, …)` per worker core (`:279-287`), `dst_nodes` = forward then backward, each only if present (`:268-277`).
- Port: one `FabricConnectionsSpec` per coordinate, targets = the present neighbours in that order (resolve with `fabric_target`, inside `CMAKE_UNIQUE_NAMESPACE` — `ccl/` is a unity build), `links` = each worker core → its `link`. Every writer core opens connections, so one writer `KernelSpec` binds it. Every coordinate has at least one neighbour (`:54`).
- Kernel: `open_connections(fabric_connection, num_connections, arg_for_fab)` (`broadcast_tile_writer.cpp:74`, `broadcast_rm_writer.cpp:76`) → `open_connections(fabric_connection, fabric::<name>)`. `arg_for_fab` and the connection args go.
- `api_type` is the default (`Linear`); its `API_TYPE_Linear` define drops.

## Watch for

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all four kernels (`device/kernels/broadcast_{tile,rm}_{reader,writer}.cpp`) are **lent** to `ccl/all_broadcast` (`all_broadcast_program_factory.cpp:200-211`). No `_metal2` fork exists. **Rung 3 (convert in place) only if your invoker explicitly assigns both ops in this change**; otherwise rung 2: fork beside the originals in `broadcast/device/kernels/`. Other binding ops: `ccl/all_broadcast` — **sunset list, not authorization to convert the kernels in place**. `experimental/ccl/all_gather_async/device/kernels/broadcast_rm_*.cpp` are separate copies with their own factory — not consumers; leave them.
- **Indexed-collection args:** none.
- **`num_connections`** (writer RTA, `:264-265`; kernel `broadcast_tile_writer.cpp:64`, `broadcast_rm_writer.cpp:66`) is also used to size `PacketHeaderPool::allocate_header_n` (`:67-69` / `:69-71`). It's an op-pushed RTA, not a connection arg: keep it as a named RTA. Its value equals the fabric token's `num_targets()`.
- **Dead CTA `row_size`** (RM kernels, index 2, `:146` / `:168`): no kernel reads it. Under named CTAs it simply isn't declared by the kernel; don't invent a use.
- **Page size CTAs:** the writers move `tensor0_page_size` / `page_size` bytes per output page — the **input's** aligned page / shard-width (`:158`, `:167`). #68119's validation makes the output's equal. Keep the CTAs as they are.
- **`FABRIC_2D`:** the legacy helper injects it exactly when the fabric is 2D (`tt_metal/fabric/fabric.cpp:429-431`), same as the binding — no branch switches in `routing_plane_connection_manager.hpp`.
- **2-device line:** forced to `Linear` in `broadcast_device_operation.cpp:134-137`, so the exclusive-link check doesn't meet a 2-device ring here.
- **Smallest mesh:** **T3K, 1×8 WH** (`tests/nightly/t3000/ccl/test_broadcast_op.py` uses `(1, 8)`, `(2, 4)` incl. a `FABRIC_2D` 2×4 case at `:669-671`, and `(1, 4)` for #68119's rejection tests at `:711-712`). BH exabox multi-host: `tests/ttnn/unit_tests/operations/ccl/blackhole_CI/exabox/multi_host/test_broadcast_exabox.py`.
  - **On a single WH Galaxy (6U)** these tests run if `TT_MESH_GRAPH_DESC_PATH` names a single-mesh descriptor of the test's shape. Without one, opening the smaller mesh fails (`device_manager.cpp:426`, fabric on a subset of devices). 1×8: `tests/tt_metal/tt_fabric/custom_mesh_descriptors/single_galaxy_1x8_linear_graph_descriptor.textproto`. 2×4 and 1×4: copy it and change `dims` (2×4 without `dim_types`). Run one shape per invocation with `-k`. Verified pre-port 2026-12-03: one 1×8, one 2×4 `FABRIC_2D` and one 1×4 test passed.
