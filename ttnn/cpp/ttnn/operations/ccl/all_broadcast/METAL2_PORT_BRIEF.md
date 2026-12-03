# Metal 2.0 Port Brief — `ttnn/cpp/ttnn/operations/ccl/all_broadcast`

> Audit cleared all gates. This is your actionable input; the full record is in `METAL2_PREPORT_AUDIT.md`.

**Precondition — check before you start:** your branch must contain PR #68119 (*"broadcast, all_broadcast: write the output with its own layout"*, commit `56da02703f9` at audit time). Confirm `device/all_broadcast_program_factory.cpp:192` reads `TensorAccessorArgs(output_tensor.buffer())` with no `sharded ?` choice. If it still picks the input buffer for sharded inputs, stop: the output binding can't be ported as a syntax swap (see the audit's Result).

**Gates cleared:** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `0a1f8cc2652 2026-12-03 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes` *(carry this line into the port report's Provenance section)*

**Port together with `ccl/broadcast`** if your invoker assigns both: this op runs `ccl/broadcast`'s four kernels and nothing else (see *Watch for*). Its brief is `ccl/broadcast/METAL2_PORT_BRIEF.md`.

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`, `ccl_port.md`). Carry them forward:

- **Current concept:** `WorkloadDescriptor`
- **Op-owned tensors:** none. Op-owned `GlobalSemaphore`s: two (`device/all_broadcast_program_factory.cpp:346-351`).
- **Target concept:** `MeshWorkloadSpecFactoryConcept`. Ported-from entry point: `AllBroadcastProgramFactory::create_workload_descriptor` (`:327`), per-coordinate body `build_program_descriptor_at` (`:29`). One `PerCoordProgram` per coordinate, `range = ttnn::MeshCoordinateRange(coord)` (`:362-366`). No `override_runtime_arguments`; no `merge_per_device_programs`.
  - **Varies per coordinate:** `ring_index` (`:42-43`) and with it `num_targets_forward/backward` (`:68-69`, writer CTAs), the mcast hop CTAs (`:177-188`), which neighbours exist, hence the fabric targets (`:54-57`, `:284-293`), and **which output tensor is bound** (`output_tensors[ring_index]`, `:189`).
- **Custom hash:** none (no backdoor).
- **Gate-cleared, confirmed absent:** a `TensorParameter relaxation` other than `none` · `get_dynamic_runtime_args`.

## Construct — to do

**Tensor bindings** (per binding):

- `input` — **Case 1** → `TensorParameter` from `input.tensor_spec()`, bound to the reader. Legacy: `Buffer*` RTA 0 (`:248`) + `TensorAccessorArgs(input_tensor.buffer())` CTAs (`:191`). Kernel: `broadcast_tile_reader.cpp:41`, `broadcast_rm_reader.cpp:43` → `TensorAccessor(tensor::<name>)`.
- `output` — **Case 1** → per coordinate, a `TensorParameter` from `output_tensors[ring_index].tensor_spec()`, bound to the writer, and a `TensorArgument` that references `output_tensors[ring_index]` itself (an element of `tensor_return_value`, never a copy — the adapter matches by `MeshTensor` identity). Legacy: `Buffer*` RTA 0 (`:313-319`, built by hand after the fabric helper) + `TensorAccessorArgs(output_tensor.buffer())` CTAs (`:192`). Kernel: `broadcast_tile_writer.cpp:73`, `broadcast_rm_writer.cpp:75`.
- Use the binding names the `ccl/broadcast` port picks for these kernels (or picks with you): suggested `tensor::src` (readers), `tensor::dst` (writers).

**TensorParameter relaxation:** `none`. Keep strict matching.

**TensorAccessor 3rd arg:** none.

**CB endpoints:** `c_in0` (`:120-128`) — one DFB, reader PRODUCER, writer CONSUMER.

**GlobalSemaphores** (`ccl_port.md` → *Op-allocated GlobalSemaphores*, *Kernel side*):

- Move the two `create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type)` calls (`:348-351`) into `MeshWorkloadArtifacts::global_semaphores`, keeping `sem_buffer_type` (`L1_SMALL` when `use_l1_small_for_semaphores`, `:346-347`) and the `Synchronize` (`:355`) exactly as legacy has them. Fill the vector before taking references.
- Index 0 (`init_barrier_semaphore`) is the writer's `barrier_sem` (RTA, `:276`); index 1 (`final_barrier_semaphore`) is its `out_ready_sem_bank_addr` (RTA, `:268`). The call at `:363-364` passes them as `semaphore = final`, `barrier_semaphore = init`. Keep the mapping.
- Kernel changes are shared with `ccl/broadcast`: `GlobalSemaphore(global_sem::<name>).address()` in place of the two `get_arg_val` reads, every use unchanged.

**Fabric connection** (`ccl_port.md` → *RoutingPlaneConnectionManager*):

- Legacy: `append_routing_plane_connection_manager_rt_args(*mesh_device, sender_fabric_node_id, dst_nodes, {link}, …)` per worker core (`:299-307`), `dst_nodes` = forward then backward, each only if present (`:284-293`).
- Port: one `FabricConnectionsSpec` per coordinate, targets = the present neighbours in that order (`fabric_target` inside `CMAKE_UNIQUE_NAMESPACE`), `links` = each worker core → its `link`. Every coordinate has at least one neighbour (`:58`).
- Kernel: `open_connections(fabric_connection, num_connections, arg_for_fab)` → `open_connections(fabric_connection, fabric::<name>)` (shared kernel change). `api_type` default `Linear`; its define drops.

## Watch for

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all four kernels are **borrowed** from `ccl/broadcast/device/kernels/broadcast_{tile,rm}_{reader,writer}.cpp`. No `_metal2` fork exists. Rung 1 if a `ccl/broadcast` port has already forked them (check for `<stem>_metal2.cpp` beside the originals and adopt its names). **Rung 3 only if your invoker explicitly assigns both ops in this change**; otherwise rung 2: fork beside the originals in `ccl/broadcast/device/kernels/`. Other binding ops: `ccl/broadcast` — **sunset list, not authorization to convert the kernels in place**. `experimental/ccl/all_gather_async/device/kernels/broadcast_rm_*.cpp` are separate copies, not consumers.
- **Indexed-collection args:** none.
- **`num_connections`** (writer RTA, `:280-281`) also sizes `PacketHeaderPool::allocate_header_n` in the kernel. It's op-pushed, not a connection arg: keep it as a named RTA (value = the fabric token's `num_targets()`).
- **Dead CTA `row_size`** (RM kernels, index 2, `:146` / `:168`): unread; don't invent a use.
- **Page size CTAs:** the writers move the **input's** aligned page / shard-width bytes per output page (`:158`, `:167`); #68119's validation makes the output's equal. Keep them.
- **2-device `Ring`:** not forced to `Linear` here. Forward and backward are the same chip; legacy RPCM already `TT_FATAL`s on it (`tt_metal/fabric/fabric.cpp:462-473`). The port's exclusive-link check will reject it too — expected, not a regression. Don't set `disable_exclusive_fabric_link_check`.
- **`FABRIC_2D`:** injected by legacy exactly when the fabric is 2D (`tt_metal/fabric/fabric.cpp:429-431`) — no branch switches.
- **Smallest mesh:** **T3K, 1×8 WH** (`tests/nightly/t3000/ccl/test_new_all_broadcast.py`: `(1, 8)`, `(2, 4)`, and `(1, 4)` for #68119's rejection test at `:633-656`; `test_all_broadcast_output_mem_config` at `:606-615` covers differing output configs). `tests/ttnn/unit_tests/operations/ccl/test_ccl_l1_small_semaphores.py` covers `use_l1_small_for_semaphores` on ≥2 devices. 2D fabric: `tests/ttnn/unit_tests/operations/ccl/blackhole_CI/box/*/test_all_broadcast_2d_fabric.py` (BH). Galaxy: `tests/nightly/tg/ccl/test_all_broadcast.py` (`(8, 4)`).
  - **On a single WH Galaxy (6U)** the T3K tests run if `TT_MESH_GRAPH_DESC_PATH` names a single-mesh descriptor of the test's shape (see the `ccl/broadcast` brief). The in-repo 1×8 file is `tests/tt_metal/tt_fabric/custom_mesh_descriptors/single_galaxy_1x8_linear_graph_descriptor.textproto`. Verified pre-port 2026-12-03 with one 1×8 `test_all_broadcast` case.
