# Metal 2.0 Port Brief — `ttnn/cpp/ttnn/operations/ccl/all_gather` (`AllGatherMulticastFactory` only)

> The audit cleared every gate for `AllGatherMulticastFactory`. The op as a whole is RED: `AllGatherUnicastFactory` is blocked (Fabric mux, Device 2.0). This brief covers the clean factory subset under the audit's Code-path scope rule (`metal2_audit.md`). This is your actionable input for the multicast factory; the full record is in `METAL2_PREPORT_AUDIT.md`.

**Gates cleared (`AllGatherMulticastFactory`):** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `9df4aa1e011d 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes` *(carry this line into the port report's Provenance section)*
The audit worktree held untracked, byte-identical copies of `akertesz/op-porting-recipe` at that commit, so the prescribed `git log` printed nothing there. The line above comes from the source commit.

Paths are relative to the op directory unless they start with `ttnn/`, `tt_metal/` or `tests/`.

**Port scope**
- **Port:**
  - `AllGatherMulticastFactory` (`device/all_gather_multicast_factory.hpp`, `device/all_gather_multicast_factory.cpp`)
  - its private kernels `device/kernels/multicast_reader.cpp` and `device/kernels/multicast_writer.cpp`
- **Leave as is:**
  - `AllGatherUnicastFactory` and every `unicast_*` file.
  - `program_factory_t` (`device/all_gather_device_operation.hpp:24`) and `select_program_factory` (`device/all_gather_device_operation.cpp:217-273`).
  - `AllGatherParams` and its backdoor hash.
  - `device/kernels/multicast_common.hpp`: no arguments, CBs or semaphores, so nothing in it changes.
  - `ttnn/cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp`.
- **What reaches the ported factory** (`device/all_gather_device_operation.cpp:221-272`, checked in this order):
  1. Every true-2D gather takes multicast.
  2. A 2D fabric with a bent axis, or neighbour exchange, takes unicast.
  3. Otherwise, WH takes unicast only on a ring axis with ≥ 64 pages per device (≥ 20 for pages ≥ 4 KB), and BH takes unicast once the bytes per link reach `min(4 MB, txn² · 1 MB / 2048²)`.
  4. Everything else takes multicast.

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`). Carry them forward:

- **Current concept:** `WorkloadDescriptor`. `AllGatherMulticastFactory::create_workload_descriptor` is declared at `device/all_gather_multicast_factory.hpp:17` and defined at `device/all_gather_multicast_factory.cpp:525-572`.
- **Op-owned tensors:** none.
- **Target concept:** `MeshWorkloadSpecFactoryConcept`. `create_mesh_workload_artifacts` replaces `create_workload_descriptor`. There is no `override_runtime_arguments` to translate: legacy has none, and there is no caller semaphore to rebind.
  - **Ported-from per-coordinate entry point:** `create_workload_descriptor` (`:525-572`). It loops over `tensor_coords.coords()` and pushes `{ttnn::MeshCoordinateRange(coord), desc}` (`:558-569`), each `desc` built by `build_multicast_descriptor_at` (`:22-521`). Keep that granularity: one `PerCoordProgram` per coordinate over the same range, with no merge (legacy sets no `merge_per_device_programs`). No coordinate builds an empty program; a device with no neighbour fails `:95-97`.
  - **What varies per coordinate:**
    - CTAs `output_page_stripe_jump` (`:298-303`, derived from `device_idx`) and `num_connections` (`:338`, `:354`).
    - The per-core RTAs (`:419-447`, `:471-495`): page and chunk starts, byte offsets, hop counts and physical directions.
    - The fabric targets: reader E then S (`:448-455`), writer W then N (`:496-503`). Each side is present only where it has hops.
  - **Op-owned `GlobalSemaphore`s:** `barrier_sem` and `done_sem` (`:548-553`, `Synchronize` at `:555`) → `MeshWorkloadArtifacts::global_semaphores` (see Construct).
- **Custom hash:** no `compute_program_hash`. A backdoor hash, `AllGatherParams::attribute_names` / `attribute_values()` (`device/all_gather_device_operation_types.hpp:46-73`), covers all 12 attributes. Leave it exactly as it is (`ttnn_factory.md`, The cache key).
- **Pybind:** nothing to delete. `all_gather_nanobind.cpp:76` binds only the public `ttnn::all_gather`.
- **Mixed variant:** after the port, `program_factory_t` holds one Metal 2.0 factory and one `WorkloadDescriptor` factory. This needs no device-op edit:
  - TTNN dispatches each alternative on its own (`ttnn/api/ttnn/device_operation.hpp:335-366`).
  - `reduction/topk` already ships the same mix (`ttnn/cpp/ttnn/operations/reduction/topk/device/topk_device_operation.hpp:27-46`).
- **Gate-cleared, confirmed absent** (each would have blocked the brief):
  - a `TensorParameter relaxation` that is neither `none` nor an analysis pointer (the cell reads `none`);
  - `get_dynamic_runtime_args` (absent from `device/all_gather_device_operation.hpp`).

## Construct — to do

**Tensor bindings** (per binding):

- `input` (reader): **Case 1** via `TensorAccessor(input_tensor_args, input_tensor_address)` (`device/kernels/multicast_reader.cpp:80`) → express as `TensorParameter` `input` plus a reader `TensorBinding`. The kernel uses `TensorAccessor(tensor::input)`.
- `output` (reader): **Case 1** (`multicast_reader.cpp:81`) → `TensorParameter` `output` plus a reader `TensorBinding`. The kernel uses `TensorAccessor(tensor::output)`.
- `output` (writer): **Case 1** (`device/kernels/multicast_writer.cpp:73`) → a writer `TensorBinding` to the same `output` parameter. The kernel uses `TensorAccessor(tensor::output)`.

The bindings make this plumbing redundant:
- the `TensorAccessorArgs(...).append_to(...)` CTA tails (`:341-342`, `:357`) and the kernels' `TensorAccessorArgs<12>` / `<10>` reads (reader `:39-40`, writer `:38`);
- the address RTAs (reader `:51-52`, writer `:48`), their `0u` placeholders (`:420-421`, `:472`) and `emplace_runtime_args_with_leading_buffers` (`:468-469`, `:516-517`).

`output` is the factory's `output_tensor` argument, the op's return value.

**GlobalSemaphores** (op-allocated; `ccl_port.md`, Op-allocated GlobalSemaphores):

- **Allocation:** keep both `ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type)` calls and the `Synchronize(*mesh_device, std::nullopt, subdevices)` exactly as legacy has them (`:544-555`, including `prefer_l1_small_buffer_type` and `warn_if_semaphores_fall_back_to_l1`). Push into `MeshWorkloadArtifacts::global_semaphores`, and take the `barrier_sem` / `done_sem` references after both pushes, as legacy already does (`:552-553`).
- **Per coordinate:** declare parameters `barrier` and `done`; the reader and the writer each bind both. `run_params.global_semaphore_args` carries `std::cref(barrier_sem)` and `std::cref(done_sem)`.
- **Kernels:** at the legacy read sites (reader `:61-62`, writer `:55-56`), write `const address_t barrier_sem = GlobalSemaphore(global_sem::barrier).address();`, and the same for `done_sem`. Include `api/dataflow/global_semaphore.h`.
  - Every use stays as it is: `safe_get_noc_addr(sem_noc0_x, sem_noc0_y, …)`, `noc_semaphore_wait_min`, `noc_semaphore_inc` and the fabric atomic-inc headers.
  - Don't convert any of them to the object's methods.
- **Dropped:** the two address RTAs and their `// smuggled-rta-ok` comments (`:430-431`, `:479-480`). No override is needed, because parked semaphores keep their address on a cache hit.

**Fabric connections** (`append_routing_plane_connection_manager_rt_args` with `{link}` → `FabricConnectionsSpec`; `ccl_port.md`, RoutingPlaneConnectionManager):

- **Targets:**
  - Reader: spec `forward`. Targets are the legacy `reader_dst_nodes` in order: the E peer if `e_hops > 0`, then the S peer if `s_hops > 0` (`:448-455`).
  - Writer: spec `backward`. Targets are the W peer, then the N peer (`:496-503`).

  Slot `i` of the token is route `i`, which is the order in which the kernels build `ranges[]` (reader `:95-123`, writer `:87-115`).
- **`links`:** every worker core with its own link: `worker_cores[link]` → `link` for `link < min_num_links` (`:383-385`; legacy passes `{link}` at `:461` and `:509`). The two specs can share one table, because the reader's and the writer's targets are different directions.
- **Where to declare:** declare and bind a spec only on coordinates where its list is non-empty, which is when legacy calls the helper (`:456`, `:504`). A spec with no targets is rejected.
- **Targets by fabric mode:** `Fabric1DTargets` on a 1D fabric. On a 2D fabric, `Fabric2DTargets`: the peer `FabricNodeId`s, as legacy passed them. The factory's `fabric_is_2d` (`:47`) already makes this choice from the hashed `fabric_config`, which the op reads from `GetFabricConfig` (`device/all_gather_device_operation.cpp:302`).
- **1D direction:** use `ccl_port.md`'s `fabric_target`, placed in `namespace { namespace CMAKE_UNIQUE_NAMESPACE { … } }`. `ccl/` is a unity build (`ttnn/cpp/ttnn/operations/ccl/CMakeLists.txt:7`). See Watch for → Direction resolution.
- **Kernels:**
  - Replace `open_connections(fabric_connection, num_connections, arg_for_fab)` (reader `:92`, writer `:84`) with `open_connections(fabric_connection, *fabric::get_token_if_present<"forward">())`; the writer uses `"backward"`. The call stays inside `if constexpr (enable_fabric)`.
  - `arg_for_fab` and the connection words leave the argument list.
- **Dropped:** the `FabricApiType` argument (`:466`, `:514`) and the `API_TYPE_*` define it sets. No kernel reads that define.

**Named args** (port recipe rule 4):
- Every remaining CTA and RTA becomes `get_arg(args::<legacy variable name>)`:
  - CTAs: reader `:27-38`, writer `:28-37`, except `cb0_id`.
  - RTAs: reader `:53-77`, writer `:49-70`, except the semaphore addresses.
- `num_connections`, `cb_depth` and `cb_page_size` stay named CTAs, because legacy declares them `constexpr`.
- No CTA shares a name with an RTA, so no `_ct` suffix is needed.

**DFB:**
- `c_in0` (`:312-323`) → one `DataflowBufferSpec` on the worker cores: `cb_depth` (3) entries of `cb_page_size`, with the data format from the input dtype. The reader binds it as producer and the writer as consumer.
- `CircularBuffer cb(cb0_id)` (reader `:84`, writer `:76`) → a `DataflowBuffer` from the `dfb::` token.
- The `cb0_id` CTA drops: kernel reader `:32`, writer `:32`; host `:333`, `:350`.
- Includes: add `experimental/kernel_args.h` and `api/dataflow/dataflow_buffer.h`, and drop `api/dataflow/circular_buffer.h` (`:7` in both kernels).

**TensorParameter relaxation:** `none`.

**TensorAccessor 3rd arg:** none. No accessor passes a 3rd argument.

**CB endpoints:** all legal. `c_in0` has one producer (reader) and one consumer (writer) in every config.

## Watch for

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** none.
  - Both kernels are private to this factory: they are bound only at `device/all_gather_multicast_factory.cpp:360` and `:369`, `multicast_common.hpp` is included only by them, and there is no `_metal2` sibling in `device/kernels/`.
  - The unicast factory binds different kernels.

  So convert both kernels in place. Other binding ops: none.
  - Leave `minimal_ccl_common.hpp` alone. Both kernels include it (`:13`) but call nothing in it; keep the include line.
  - Don't take anything from the copies under `ttnn/cpp/ttnn/operations/experimental/quasar/`.
- **Indexed-collection args:** none. The variable-count block after `arg_for_fab` holds the connection args, which the fabric binding replaces. Every other argument is a fixed, named field.
- **Manual CB ring** (reader `:205-212`):
  - What the kernel does: with transaction IDs it doesn't push after every reserve (`reserve_back(2)` at `:247`, `:290`). So it takes `cb.get_write_ptr()` once and walks its own write and read pointers around `cb_depth × cb_page_size` (wraps at `:261-263`, `:282-284`, `:311-313`).
  - What to keep: the DFB at exactly `cb_depth` entries of `cb_page_size` (`:245-264`), and both CTAs (`max_trid = cb_depth` feeds the `static_assert` at `:199-200`).
  - What the DFB needs: `get_write_ptr()` / `get_read_ptr()` are public DFB peeks (`cb_dfb_api_whitelist.md` §C), and the kernel never moves the FIFO cursor itself, so no `evil_set_*` is needed.
  - Keep the transfers as they are.
- **`fabric::get_token_if_present`, not `fabric::forward`:** `kernel_main` isn't a template, so the discarded branch of `if constexpr (enable_fabric)` is still name-looked-up. `fabric::forward` / `fabric::backward` don't exist on a coordinate with no routes on that side, such as the ends of a line. The token's `num_targets()` equals `num_connections` wherever it exists. Keep the CTA anyway: `enable_fabric` needs a constant.
- **Direction resolution (1D fabric only):**
  - Legacy RPCM tags each route with its routing-table direction (`control_plane.get_forwarding_direction`, `tt_metal/fabric/fabric.cpp:453-459`). The factory uses the same lookup for the kernels' direction RTAs (`physical_slot`, `:101-121`).
  - `ccl_port.md`'s `fabric_target` scans neighbours in N, S, E, W, Z order instead, and the runtime connects to the router in the direction it returns (`tt_metal/impl/metal2_host_api/program_spec/construction/resource/fabric_connection.cpp:84`).
  - In 1D the packet header carries only a hop count (`multicast_common.hpp:15-19`), so that router decides where the packets go.

  For the immediate neighbours that all_gather targets, the two lookups should agree. Confirm it for each target, for example against `physical_slot`. If they differ on any tested mesh, stop and report. On a 2D fabric there is nothing to check: `Fabric2DTargets` resolve through `get_forwarding_direction`, as legacy did (`fabric_connection.cpp:102`).
- **Exclusive-link check** (`fabric_connection.cpp:217`):
  - On each worker core the reader uses (E, link) and (S, link) and the writer uses (W, link) and (N, link), and every core has its own link, so the check should pass.
  - A 2-device axis is never a ring (`ttnn/cpp/ttnn/operations/ccl/ccl_common.cpp:178-181`), so the forward and backward peers are never the same chip.
  - If the check fires, report the configuration. Never set `disable_exclusive_fabric_link_check`.
- **`FABRIC_2D`:** no branch switch.
  - Legacy defined it, on a 2D fabric, on exactly the kernels that got routes (`tt_metal/fabric/fabric.cpp:429-431`).
  - Metal 2.0 defines it, on a 2D fabric, on exactly the kernels that bind a fabric connection (`tt_metal/impl/metal2_host_api/program_spec/construction/kernel_lowering.cpp:477-480`).
  - A kernel with no routes compiles the 1D branches under both.
- **Smallest mesh: 2 Blackhole devices.** These cover the line and 2D paths:
  - `test_all_gather_subcore_grid` (`:80`) and `test_all_gather_2D_line` (`:163`) in `tests/ttnn/unit_tests/operations/ccl/blackhole_CI/box/all_post_commit/test_all_gather_apc.py` gather `[1,1,128,128]` tiles over a (2,1) submesh on `FABRIC_1D`. That size takes multicast.
  - `test_all_gather_2d_fabric.py::test_all_gather_2d_fabric` (`:36`, same directory) covers `FABRIC_2D` on 2 devices.

  The ring paths need a genuine ring (≥ 3 devices), because on 2 devices `test_all_gather_ring` (`:309`) runs as a line. Route alternation needs an even ring of ≥ 4 devices (`test_all_gather_ring_immediate_consumer`, `:348`). `test_all_gather_4D_line` (`:237`) needs 4 devices.

  Wormhole has no N300 test. Use T3K:
  - `tests/nightly/t3000/ccl/test_all_gather.py`: the (1,8) cases and `test_all_gather_2x4` (`:1377`);
  - `tests/ttnn/unit_tests/operations/ccl/test_minimals.py::test_all_gather_only` (`:359`).

  A case that `select_program_factory` sends to unicast (large BH tensors, WH rings above the page threshold) tells you nothing about this port. Mock devices don't stand in (`ccl_port.md`, Verifying a CCL port).
