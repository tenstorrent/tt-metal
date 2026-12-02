# Metal 2.0 Audit Findings — `ttnn/cpp/ttnn/operations/ccl/all_gather`

- **`AllGatherDeviceOperation`** (`device/all_gather_device_operation.hpp:18`; `program_factory_t = std::variant<AllGatherMulticastFactory, AllGatherUnicastFactory>` at `:24`; chosen per call by `select_program_factory`, `device/all_gather_device_operation.cpp:217-273`)
  - `AllGatherMulticastFactory` (`device/all_gather_multicast_factory.cpp`) — kernels `device/kernels/multicast_reader.cpp`, `device/kernels/multicast_writer.cpp`, private header `device/kernels/multicast_common.hpp`
  - `AllGatherUnicastFactory` (`device/all_gather_unicast_factory.cpp`) — kernels `device/kernels/unicast_reader.cpp`, `device/kernels/unicast_writer.cpp`, header `device/kernels/unicast_common.hpp`, and on its mux path the fabric-owned `tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp`

Paths are relative to the op directory unless they start with `ttnn/`, `tt_metal/` or `tests/`. Every kernel file in `device/kernels/` is referenced by a factory.

**Which factory runs** (this decides what a subset port covers): a true 2D gather always takes multicast. A 2D fabric with a bent axis, or `FABRIC_1D_NEIGHBOR_EXCHANGE`, takes unicast. Otherwise WH takes unicast only on a ring axis with ≥ 64 pages per device (≥ 20 for pages ≥ 4 KB), and BH takes unicast once per-link bytes reach `min(4 MB, txn² · 1 MB / 2048²)`; everything else takes multicast (`device/all_gather_device_operation.cpp:221-272`).

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `9df4aa1e011d 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`
The recipe docs in this worktree are untracked copies, so the prescribed `git log -1 --format='%h %cs %s' -- docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/` prints nothing here. The line above is the same command run against the source commit (`akertesz/op-porting-recipe` head `9df4aa1e011`). All 27 doc files are byte-identical to that commit (`cmp` against `git show 9df4aa1e011:<path>`). Readiness data: the session's CSV of the *Operations analysis* sheet, fetched 2026-12-02.

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/ccl/all_gather` |
| **Overall** | **RED at op level; subset `AllGatherMulticastFactory` is clear** (brief issued for that factory) |
| **DOps / Factories** | `AllGatherDeviceOperation` → `AllGatherMulticastFactory`, `AllGatherUnicastFactory` |
| *Prereqs* — Device 2.0 (every kernel used) | **Multicast: Yes.** **Unicast: No** (RED → Device 2.0 track). `unicast_writer.cpp` has isolated holdovers (`noc_async_write_barrier` / `noc_async_atomic_barrier` with `Noc` in scope, `:228`, `:229`, `:250`) plus a mux-path cluster of program semaphores read by raw address (`:98-102`, used at `:135-138`, `:242-243`, `:247-249`). The fabric-owned donor `tt_fabric_mux.cpp` is broad Device 1.0 (fabric team). |
| *Prereqs* — Cross-op escapes | **Multicast: Ok.** Its kernels are private to the factory; `minimal_ccl_common.hpp` is included but nothing in it is called. **Unicast: issue.** Donor `tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp` (see Device 2.0); `unicast_common.hpp` is lent to `reduce_scatter_minimal_direct` (full inventory skipped). |
| *Feature Support* — overall | **Multicast: GREEN** (every entry N/A). **Unicast: RED — Fabric mux** (mux-or-direct, so the factory is RED whole). |
| *Feature Support* — Variadic-CTA | Ok for both factories: fixed CTA lists plus `TensorAccessorArgs` tails that the tensor bindings replace (see Recipe notes) |
| *TTNN Readiness* — `Is able to port?` (the gate) | **Yes** for both rows (sheet row 4 multicast, row 477 unicast); primary cross-check clean |
| *TTNN Readiness* — Concept (current) | `WorkloadDescriptor` (both) |
| *TTNN Readiness* — Execution Model | `MPMD` (both). `Secretly SPMD Workload?` = `no` agrees with the code: multicast CTAs carry device-derived values; unicast's mux core range depends on the device's neighbours. |
| *TTNN Readiness* — Custom hash | No `compute_program_hash`. A **backdoor** hash, `AllGatherParams::attribute_names` / `attribute_values()` (`device/all_gather_device_operation_types.hpp:46-73`), covers all 12 fields and is shared by both factories. Not a gate; the port leaves it intact. The sheet's `Backdoor custom hash` cell disagrees for unicast (non-gating, see Gate detail). |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No |
| *TTNN Readiness* — `override_runtime_arguments` | No |
| *TTNN Readiness* — Pybind `create_descriptor` | No. `all_gather_nanobind.cpp:76` binds only `ttnn::all_gather`. |
| *TTNN Readiness* — Op-owned tensors | No (no `WorkloadDescriptor::buffers`). Each factory has two op-owned `GlobalSemaphore`s: multicast `:548-553`, unicast `:642-647`. |
| *TTNN Readiness* — Target concept | `MeshWorkloadSpecFactoryConcept` (both rows) |
| *Port work* — Offset base pointer | none (both) |
| *Port work* — Tensor bindings (per binding) | **Multicast:** reader `input` Case 1, reader `output` Case 1, writer `output` Case 1. **Unicast:** the same three bindings, all Case 1. |
| *TTNN Readiness* — TensorParameter relaxation | `none` (both rows) |
| *Port work* — TensorAccessor 3rd arg | none: no accessor passes a 3rd argument (6 constructions, all 2-arg) |
| *Port work* — CB endpoints | **Multicast:** `c_in0` is legal, with one locked producer (reader) and one locked consumer (writer). **Unicast:** deferred / skipped (op-code-side blockers; its Device 2.0 RED is not CB-index-only). |

## Result

**RED → blocked on Fabric mux (Appendix A, wait-for-feature) and Device 2.0 (Device 2.0 team, plus the fabric team for the mux kernel). Both blockers are confined to `AllGatherUnicastFactory`. RED at op level; subset `AllGatherMulticastFactory` is clear, and the brief is issued for it.**

- **Unicast, Fabric mux.** The factory decides at run time whether its writers share a fabric mux or open direct router connections: `use_mux = workers_per_dir > 1` (`device/all_gather_unicast_factory.cpp:167`).
  - WH starts at 2 workers per direction (`:112-113`).
  - BH picks 2, 8 or 12 from 750 KB per link upward (`:125-135`).
  - The core-fit loop can drop to 1 (`:142-144`).

  Metal 2.0 has no form for the mux, and a factory that chooses mux or direct at run time is gated whole. Path forward: Metal 2.0 fabric-mux support. (A device-op-level alternative, outside any port: the op owner splits the direct path into its own factory.)
- **Unicast, Device 2.0.**
  - The writer kernel keeps three Device 1.0 NoC barriers although a `Noc` object is in scope.
  - On the mux path the writer reads five program semaphores by raw address.
  - The mux kernel it instantiates (fabric-owned) is Device 1.0 throughout.

  Path forward: Device 2.0 migration of `unicast_writer.cpp`, coordinated with the fabric team, whose mux client API takes raw semaphore addresses.
- **Multicast: every gate clears.** It can be ported alone:
  - TTNN dispatches the factory variant per alternative (`ttnn/api/ttnn/device_operation.hpp:335-366`).
  - `reduction/topk` already ships a variant that mixes a Metal 2.0 factory with a descriptor factory (`ttnn/cpp/ttnn/operations/reduction/topk/device/topk_device_operation.hpp:27-46`).

  The multicast factory is selected for every true-2D gather. Outside the bent-axis and neighbour-exchange cases, it is also selected for every WH line gather, small WH ring gathers, and BH gathers below the per-link ceiling.
- **Readiness sheet:** no gating disagreement. One non-gating discrepancy (the `Backdoor custom hash` column) is routed to the sheet owner.

Neither RED is permanent, and neither is a defect of the op. The mux entry lifts when Metal 2.0 adds the feature. The Device 2.0 items are ordinary migration work: three of them are one-line swaps, and the rest depend on the fabric mux client API.

## Gate detail

- **TTNN factory concept (`Is able to port?`):** **GREEN for both factories.** Sheet rows 4 (`AllGatherMulticastFactory`) and 477 (`AllGatherUnicastFactory`) read `Is able to port?` = `yes`. Cross-check:
  - `Concept` = `WorkloadDescriptor` ✓. Each factory defines only `create_workload_descriptor` (`device/all_gather_multicast_factory.hpp:17`, `device/all_gather_unicast_factory.hpp:17`).
  - `Custom hash (compute_program_hash)` = `no` ✓. There is no `compute_program_hash` in `device/all_gather_device_operation.hpp`.
  - `Runtime-args update (get_dynamic_runtime_args)` = `no` ✓. `Override runtime args method? (PD only)` = `no` ✓. `Pybind descriptor` = `no` ✓ (`all_gather_nanobind.cpp:76`).
  - `Secretly SPMD Workload?` = `no` ✓, `Why secretly SPMD?` blank.
    - Multicast CTAs carry the device-derived `output_page_stripe_jump` (computed `device/all_gather_multicast_factory.cpp:298-303`; CTA at `:332` and `:349`) and `num_connections` (`:338`, `:354`; smaller at line ends).
    - Unicast creates the mux kernel only on the cores of directions that have a neighbour (`device/all_gather_unicast_factory.cpp:206-207`).
  - Factory-set match ✓: two factories in `program_factory_t`, two rows, no phantom row.
  - Cross-column invariants ✓.
  - Other cells, read as-is:
    - `Smuggled pointer` = `no`: the semaphore RTAs carry `// smuggled-rta-ok`, and the tensors are `Buffer*` bindings.
    - `Known op issues` empty.
    - `TensorParameter relaxation` = `none`.
    - `Op Classification` = `PD Op (pointer-patching)`.
  - **Non-gating discrepancy.** `Backdoor custom hash (attribute_values / to_hash)` reads `(complete)` on row 4 but `no` on row 477. Both factories share one `AllGatherParams`, whose hand-written `attribute_names` / `attribute_values()` (`device/all_gather_device_operation_types.hpp:46-73`; intent stated in the comment at `:20-22`) cover all 12 fields. This column is not in the audit's cross-check list, so it is not a spreadsheet-broken gate. Even read as a cross-check column, it would not move the multicast verdict: the cell that disagrees with the code is on the unicast row, which is RED on other gates, and row 4 matches the code. Routed to the readiness-sheet owner (Question 2).

- **Device 2.0 (every kernel used):** **Multicast GREEN. Unicast RED.**
  - *Multicast.* `multicast_reader.cpp`, `multicast_writer.cpp` and `multicast_common.hpp` use `Noc`, `CircularBuffer`, `TensorAccessor` and `CoreLocalMem` throughout (reader `:83-84`, `:247-298`; writer `:75-76`, `:211-241`). Every other call is sanctioned:
    - Raw `GlobalSemaphore` primitives on the host-fed semaphore addresses: `noc_semaphore_wait_min` at reader `:187` and `:345`; `noc_semaphore_inc` at reader `:189-190` and `:346`.
    - The fabric device API: `open_connections` / `close_connections` (reader `:92` / `:350`, writer `:84` / `:271`), the packet headers and `fabric_*` calls in `multicast_common.hpp`, `safe_get_noc_addr` (reader `:181`, `:190`, `:331`, `:346`; writer `:172`, `:257`), and `tt::tt_fabric::addrgen_detail::get_noc_address(accessor, …)` (reader `:276-277`, `:305-306`; writer `:217-218`).

    There is no `get_semaphore`, no `noc_async_*` free function and no address generator. The included `ccl/common/kernels/minimal_ccl_common.hpp` (`:13` in both kernels) contributes no called function.
  - *Unicast.* Exact violations:

    | File | Line | Call | Wrapper in scope |
    |---|---|---|---|
    | `device/kernels/unicast_writer.cpp` | 98-102 | `get_semaphore(get_arg_val<uint32_t>(arg_idx++))` ×5 (`termination_sync`, `local_fabric_mux_status`, `local_flow_control`, `local_teardown`, `local_buffer_index`) — program semaphores by raw address, `#ifdef USE_WORKER_MUX` | no `Semaphore` objects; `Noc noc` at `:109` |
    | `device/kernels/unicast_writer.cpp` | 135-138 | those raw program-semaphore addresses passed into `build_connection_to_program_local_fabric_mux` (a sanctioned fabric call; its arguments are judged on their own) | as above |
    | `device/kernels/unicast_writer.cpp` | 242-243 | read through a pointer to the program semaphore `termination_sync_address`, then `noc_semaphore_wait` (mux path) | `Noc noc` |
    | `device/kernels/unicast_writer.cpp` | 247-249 | `safe_get_noc_addr(…, termination_sync_address, 0)` + `noc_semaphore_inc` on a program semaphore (mux path) | `Noc noc` |
    | `device/kernels/unicast_writer.cpp` | 228 | `noc_async_write_barrier();` (both paths) | `Noc noc`; `noc.async_write_barrier()` already used at `:255` |
    | `device/kernels/unicast_writer.cpp` | 229 | `noc_async_atomic_barrier();` (both paths) | `Noc noc`; `noc.async_atomic_barrier()` exists (used in `unicast_reader.cpp:144`) |
    | `device/kernels/unicast_writer.cpp` | 250 | `noc_async_atomic_barrier();` (mux path) | `Noc noc` |
    | `tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp` (fabric-owned) | 134 | `noc_async_writes_flushed();` | none (only `api/dataflow/dataflow_api.h`) |
    | `tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp` | 150 | `get_write_ptr(program_local_l1_cb_index)` | none |
    | `tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp` | 239 | `*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(l1_base_semaphore_id)) = l1_base;` | none |
    | `tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp` | 291 | `noc_async_full_barrier();` | none |

    Sizing for the Device 2.0 team:
    - **Isolated holdovers** — `:228`, `:229`, `:250`. Each is a one-line swap to the `Noc` method the same kernels already use.
    - **Mux-path program semaphores** — `:98-102` and their uses. These need `Semaphore` objects, but the fabric's mux client API takes raw L1 addresses (`build_connection_to_program_local_fabric_mux`, `tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp:81`). The host allocates them as program-semaphore IDs in RTA slots 10-14 (`ttnn/cpp/ttnn/operations/ccl/ccl_common.cpp:1490-1496`), so the fix depends on the fabric team.
    - **Mux kernel** — broad Device 1.0. It is owned by `tt_metal/fabric`, not an ops family, and is reached only on the Appendix A mux path (Question 3).
    - `unicast_reader.cpp` is otherwise clean.
    - **Not counted** (boundary, Question 1): `unicast_reader.cpp:77` and `:143` pass `get_noc_addr(<GlobalSemaphore address>)` to `noc_semaphore_inc`.

- **Feature compatibility:** Multicast GREEN (all N/A). Unicast RED on Fabric mux.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | no GCB type, `global_circular_buffer` field or remote-CB idiom anywhere in the op |
  | CBDescriptor `address_offset` (non-zero) | N/A | the `c_in0` descriptors set none (multicast `:315-323`, unicast `:383-391`); neither does the mux's program-local CB (`tt_metal/fabric/fabric_mux_program_local_l1.cpp:78-86`) |
  | GlobalSemaphore in a compute kernel | N/A | no compute kernels: reader/writer configs only, and the mux kernel is data-movement |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | no caller semaphore: `AllGatherParams` holds none (`device/all_gather_device_operation_types.hpp:27-44`). Both semaphores are op-allocated (multicast `:548-553`, unicast `:642-647`), the entry's false-positive guard. |
  | Fabric mux | Multicast **N/A** · Unicast **RED** | a mux-or-direct factory is RED whole; detail below |
  | RPCM with per-route or auto-selected links | N/A | every call passes `{link}`: multicast reader `:461`, writer `:509`; unicast `:599` |
  | MeshSocket | N/A | none |
  | Fused CCL op signalers | N/A | no `*FusedOpSignaler` in the op |

  #### Fabric mux — RED (`AllGatherUnicastFactory`)

  - **Signals that fired:**
    - `tt::tt_fabric::FabricMuxConfig mux_config(…)` at `device/all_gather_unicast_factory.cpp:220-227`. It is built on every call, mux or not, so the signal sits on an executed path either way.
    - Mux kernel `"tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp"` at `:233-243`, with `mux_config.place_in_program_local_l1` at `:232`.
    - `ttnn::ccl::fabric_mux_connection_rt_args` at `:582-592`; writer define `USE_WORKER_MUX` at `:440`.
    - Kernel side: `WorkerToFabricMuxSender` at `device/kernels/unicast_writer.cpp:119` and `build_connection_to_program_local_fabric_mux` at `:122-139`.
  - **Mux or direct, chosen at run time:** `use_mux = workers_per_dir > 1` (`:167`). The direct path is an RPCM with `{link}` (`:594-604`). Per the entry's Action, the factory is RED as a whole even when a tested configuration takes the direct path.
  - **Multicast is the guard's exact case:** its kernels include `minimal_ccl_common.hpp`, which holds mux templates, but call nothing from it. The factory never touches a mux type. → N/A.
  - **Expected resolution:** not yet supported in Metal 2.0. The unicast factory becomes portable once fabric-mux support lands (together with its Device 2.0 items).

- **CB endpoints (GATE-free):**
  - **Multicast `c_in0`** (`device/all_gather_multicast_factory.cpp:313-323`; one instance per worker core, one worker per link).
    - The reader FIFO-produces (`reserve_back` `multicast_reader.cpp:247`, `:290`; `push_back` `:269`, `:298`). It also reads the pages it pushed through a raw pointer taken once from `cb.get_write_ptr()` (`:209-212`, `:276-284`, `:305-313`). That is a peek on its own producer binding, not a second endpoint.
    - The writer FIFO-consumes (`wait_front` `multicast_writer.cpp:211`, `get_read_ptr` `:212`, `pop_front` `:241`).

    Two touchers, one locked producer and one locked consumer → **legal**: no assignment question, no flag. The disposition is the same in every config: both kernels always touch the CB, and the fabric sends are what is gated by `enable_fabric`, not the CB traffic.
  - **Unicast:** skipped, `(deferred — re-evaluate after Device 2.0 migration)`. The factory has op-code-side blockers, and its Device 2.0 RED is not CB-index-only.
- **Offset base pointers:** **GREEN (both).**
  - Every tensor address reaches its kernel as a `Buffer*` binding in a leading RTA slot (`ttnn/cpp/ttnn/operations/ccl/common/host/descriptor_runtime_args.hpp:18-41`; multicast `:468-469`, `:516-517`; unicast `:544-548`, `:607-608`). Each is a bare base with no host arithmetic.
  - The byte offsets travel as separate scalar RTAs (`output_page_byte_offset`, `output_page_byte_offset_start`: multicast `:426-427`, `:475-476`) and are applied in the kernel (`{.offset_bytes}`, `get_noc_address(accessor, page_id, byte_offset)`).
  - `ccl/all_gather` is not in `analyses/2026-07-19_offset_base_pointers.md`: the *no fold, op not in the tables* outcome.
- **TensorParameter analysis (Case 2):** **GREEN (both).** Each tensor address feeds only a 2-arg `TensorAccessor` construction: multicast reader `:80-81`, writer `:73`; unicast reader `:58-59`, writer `:107`. All access goes through the accessor: `noc.async_read(accessor, …)`, `noc.async_write(…, accessor, …)` and `addrgen_detail::get_noc_address(accessor, …)`.
- **TensorAccessor 3rd argument:** **N/A (both).** No accessor in the op passes a 3rd argument; the six constructions above are all `TensorAccessor(args, addr)`. `ccl/all_gather` is not in `analyses/2026-07-06_tensor_accessor_3rd_arg_triage.md` either.

## Port-work summary  *(mirrors the brief — `AllGatherMulticastFactory` only)*

- **Tensor bindings:** reader `input` Case 1, reader `output` Case 1, writer `output` Case 1. Two `TensorParameter`s, `input` and `output`; the reader binds both and the writer binds `output`.
- **TensorParameter relaxation:** none (cell `none`).
- **TensorAccessor 3rd arg:** none.
- **CB endpoints:** all legal. `c_in0` has one producer (reader) and one consumer (writer).
- **CCL constructs:**
  - Two op-allocated `GlobalSemaphore`s → `MeshWorkloadArtifacts::global_semaphores`, bound by both kernels.
  - Each `append_routing_plane_connection_manager_rt_args` call with `{link}` becomes one `FabricConnectionsSpec` per kernel per device (reader: forward E/S; writer: backward W/N).

## Heads-ups  *(mirrors the brief)*

- **CB endpoints (multi-binding shapes to watch):** none.
- **Cross-op / shared kernels:** none for this factory.
  - `multicast_reader.cpp` and `multicast_writer.cpp` are bound only at `device/all_gather_multicast_factory.cpp:360` and `:369`, and `multicast_common.hpp` is included only by them. Convert them in place; no `_metal2` fork exists or is needed.
  - Leave `ccl/common/kernels/minimal_ccl_common.hpp` and every `unicast_*` file untouched.
- **Indexed-collection args:** none. The variable-count fabric connection block (`arg_for_fab`) becomes the framework-owned fabric binding.
- **Anything else** (each detailed in the brief's Watch for):
  - The reader's manual CB ring (`multicast_reader.cpp:205-212`).
  - The RPCM direction-resolution check: legacy uses routing tables (`tt_metal/fabric/fabric.cpp:453-459`) while `ccl_port.md` uses a neighbour scan.
  - Routeless kernels need `fabric::get_token_if_present`.
  - The `FABRIC_2D` check came out clean (no branch switches).
  - The exclusive-link check is expected to pass.
  - The smallest mesh is 2 BH devices, which covers the line and `FABRIC_2D` paths. The ring paths need a genuine ring of ≥ 3 devices, because a 2-device axis is never a ring (`ttnn/cpp/ttnn/operations/ccl/ccl_common.cpp:178-181`).

## Team-only

### Out-of-directory coupling & donor shape (`AllGatherMulticastFactory`)

**Op-level roll-up: ✓ clean.** The multicast kernels call no ttnn donor function outside the op. Their out-of-directory includes are tt_metal (the dataflow API and the fabric device API), plus one in-family header from which nothing is called.

| Op kernel | Donor file | Class | Used | Status |
|---|---|---|---|---|
| `multicast_reader.cpp`, `multicast_writer.cpp`, `multicast_common.hpp` | `tt_metal/fabric/hw/inc/…` — `edm_fabric/routing_plane_connection_manager.hpp`, `api_common.h` (`open_connections` / `close_connections`), `noc_addr.h` (`safe_get_noc_addr`), `packet_header_pool.h`, `linear/api.h` / `mesh/api.h`, `linear/addrgen_api.h` (`addrgen_detail::get_noc_address`) | 1 — `tt_metal/*` | fabric API; handle shapes are `RoutingPlaneConnectionManager&`, `TensorAccessor` (✓) and a `GlobalSemaphore` address or a NoC address built from it (✓) | ✓ |
| `multicast_reader.cpp`, `multicast_writer.cpp` | `ttnn/cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp` | 5 — in-family shared | nothing (include-only; none of its 9 helpers is called) | ✓ |

- **Borrowed kernel files:** none. Both kernels are owned by the op. A census of both filenames hits only the multicast factory; the other `*multicast_writer.cpp` hits under `tests/tt_metal/` are differently named files. There is no `_metal2` sibling in `device/kernels/`.
- **Who borrows from this op:**
  - Nothing outside the op references the device-op, the factories, `AllGatherParams`, the per-coordinate builders or the multicast kernels.
  - `device/kernels/unicast_common.hpp` is lent to `ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_direct/device/kernels/reduce_scatter_minimal_direct_writer.cpp:19`. That writer uses only the header's includes and its `fabric_api` alias. This is unicast-side and outside the multicast port.
  - Public `ttnn::all_gather` callers are API users, not coupling: `experimental/ccl/all_reduce_async/all_reduce_async.cpp:25`, `experimental/deepseek_prefill/compressor_state_exchange/compressor_state_exchange.cpp:14`, `experimental/deepseek_prefill/offset_cumsum/offset_cumsum.cpp:10`, and tt-train.
- **Unicast:** the full inventory is skipped (see below). Its donor kernel `tt_fabric_mux.cpp` is named in the Device 2.0 gate.

### Relaxation candidates

None. The backdoor hash lists every attribute and narrows nothing about the tensors; tensor args are hashed by the framework default.

### TTNN factory analysis

- **Op-owned tensors:** none. Neither factory populates `WorkloadDescriptor::buffers`.
- **Op-owned `GlobalSemaphore`s:** two per factory. Multicast: `barrier_sem`, `done_sem` (`device/all_gather_multicast_factory.cpp:548-555`). Unicast: `barrier_sem`, `data_valid_sem` (`device/all_gather_unicast_factory.cpp:642-649`). Each is `ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type)` followed by `Synchronize`; references are taken after both are pushed.
- **Execution model:** `MPMD`. What varies per coordinate (multicast):
  - CTAs `output_page_stripe_jump` and `num_connections`;
  - the per-core RTAs (`:383-495`): device index, page and chunk starts, hop counts, physical directions;
  - the fabric targets: reader E then S (`:449-455`), writer W then N (`:497-503`), each present only where that side has hops.
- **Pybind:** only the public `ttnn::all_gather` (`all_gather_nanobind.cpp:76`). No `create_descriptor` and no other risky binding.
- **Custom hash:** none. Backdoor via `attribute_names` / `attribute_values()` (`device/all_gather_device_operation_types.hpp:46-73`).
- **`get_dynamic_runtime_args`:** none. **`override_runtime_arguments`:** none.

#### TTNN ProgramFactory  *(per `ttnn_factory.md`, Audit report deliverable)*

##### Concept

`MeshWorkloadSpecFactoryConcept`, from the sheet's `Porting Target`.
- Multicast per-coordinate entry point: `AllGatherMulticastFactory::create_workload_descriptor` (`device/all_gather_multicast_factory.cpp:525-572`), with per-coordinate builder `build_multicast_descriptor_at` (`:22-521`). No override.
- Unicast has the same shape (`device/all_gather_unicast_factory.cpp:618-666`), but it is blocked by the Fabric mux and Device 2.0 gates, not by this subject.

##### Fit

- **Execution model:** `MPMD`; per-coordinate variation as listed above.
- **Op-owned device resources:** op-owned `GlobalSemaphore`s (`MeshWorkloadSpecFactoryConcept` only, which is the target); no op-owned tensors.
- **Tensor-arg matching:** strict (relaxation `none`).
- **Ported-from shape:** 1:1. One `programs` entry per coordinate, `{ttnn::MeshCoordinateRange(coord), desc}` (`:558-569`). No `merge_per_device_programs`, `pad_per_device_runtime_args` or `idle_runtime_args`.

##### Custom compute_program_hash

Backdoor: `attribute_names` / `attribute_values()` at `device/all_gather_device_operation_types.hpp:46-73`, covering all 12 `AllGatherParams` fields. Recorded so the porter knows it is there and leaves it alone.

##### Stop signals

None for `AllGatherMulticastFactory`. The overall result is RED because of `AllGatherUnicastFactory`, which is blocked by the Fabric mux and Device 2.0 gates.

### Subjects skipped for `AllGatherUnicastFactory`

The unicast factory has blockers on both sides: op code (the Device 2.0 migration of `unicast_writer.cpp`) and elsewhere (the Fabric mux feature, and the fabric-owned mux kernel). The op-code side wins, so each informational subject is **skipped — re-audit after the Device 2.0 migration**, when today's detail would be stale:
- TTNN porting shape. The sheet's target, `MeshWorkloadSpecFactoryConcept`, is still recorded above.
- TensorParameter relaxations. The cell `none` is still recorded under the TTNN gate.
- CB endpoints.
- Out-of-directory coupling: the donor-shape inventory and borrower list. The `unicast_common.hpp` lender line above was found incidentally.
- Indexed-collection args.
- Incidental anomalies. The multicast subset's anomalies are under Misc anomalies.

## Misc anomalies  *(team-only, non-gating)*

- **Dead RTA `device_idx` (`AllGatherMulticastFactory`).**
  - Both multicast kernels read it and never use it: `device/kernels/multicast_reader.cpp:60`, `device/kernels/multicast_writer.cpp:54`.
  - The host does need the value: it computes it per coordinate (`device/all_gather_multicast_factory.cpp:41-42`) and uses it for the stripe phase (`:298`) and each worker's start chunk (`:406`). Passing it on to the kernels (`:429`, `:478`) does nothing.
  - Routed to the ops team. The port names the argument like any other (port recipe rule 4) and leaves the cleanup to its report.
  - The unicast kernels were not surveyed (skipped above).

## Per-factory attribution

Single DeviceOperation; the findings differ by factory:

| Factory | Device 2.0 | Features | TTNN concept | Offset base ptrs | TensorParameter Case 2 | TensorAccessor 3rd arg | CB endpoints | Verdict |
|---|---|---|---|---|---|---|---|---|
| `AllGatherMulticastFactory` | GREEN | GREEN (all N/A) | GREEN (`yes`) | GREEN | GREEN (3 × Case 1) | N/A | legal | **clear → brief** |
| `AllGatherUnicastFactory` | **RED** (`unicast_writer.cpp:98-102`, `:228`, `:229`, `:242-243`, `:247-250`; donor `tt_fabric_mux.cpp`) | **RED** (Fabric mux) | GREEN (`yes`) | GREEN | GREEN (3 × Case 1) | N/A | deferred | **RED** |

## Questions for the user

1. **Device 2.0 owner — `get_noc_addr` on a GlobalSemaphore address:** `device/kernels/unicast_reader.cpp:77` and `:143` run `noc_semaphore_inc(get_noc_addr(<GlobalSemaphore address>), uint32_t{0} - n)`, which decrements the core's own `GlobalSemaphore` through a NoC atomic. The primitive is sanctioned. Is the legacy one-argument `get_noc_addr` on a host-fed `GlobalSemaphore` address acceptable as its argument, or a Device 1.0 idiom to migrate? The multicast kernels build the same kind of address with the sanctioned `safe_get_noc_addr(x, y, addr)`. I did not count these sites, and the answer does not change the unicast verdict.
2. **Readiness-sheet owner — `Backdoor custom hash` column:** row 4 (`AllGatherMulticastFactory`) reads `(complete)` and row 477 (`AllGatherUnicastFactory`) reads `no`. Both factories share `AllGatherParams::attribute_names` / `attribute_values()` (`device/all_gather_device_operation_types.hpp:46-73`), which covers all 12 fields. Should row 477 read `(complete)` too? This is non-gating.
3. **Fabric / runtime team — Device 2.0 for the mux path:**
   - (a) `tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp` is Device 1.0 throughout (`:134`, `:150`, `:239`, `:291`). Does a fabric-owned kernel instantiated by an op count against that op's Device 2.0 gate, or will Metal 2.0 fabric-mux support own the mux kernel?
   - (b) The worker-side mux client API takes raw program-semaphore L1 addresses: `build_connection_to_program_local_fabric_mux` (`tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp:81`), fed by RTA slots 10-14 that `ttnn::ccl::fabric_mux_connection_rt_args` fills with program-semaphore IDs (`ttnn/cpp/ttnn/operations/ccl/ccl_common.cpp:1490-1496`). Neither Device 2.0 nor Metal 2.0 has a form for a program semaphore passed by raw address. The `unicast_writer.cpp:98-102` migration depends on the answer.

## Recipe notes

1. **Brief on an op-level RED.** The output section says the brief is "emitted only on a fully GREEN audit (every gate cleared)… On any RED there is no brief", and the brief template opens "Audit cleared all gates". The finding-roles section says "A *config-scoped* GATE … still issues a brief for the clean subset", and the Red scoping rule runs the informational subjects for a surviving subset because "its brief needs them". I followed the latter: the brief is issued and its header is scoped to `AllGatherMulticastFactory`. The output section could carry the exception.
2. **Isolated holdovers are defined only for CB-index free functions** ("free functions taking a `uint32_t` CB index where the corresponding Device-2.0 wrapper object is already in scope"). `noc_async_write_barrier()` and `noc_async_atomic_barrier()` with `Noc noc` in scope (`unicast_writer.cpp:228`, `:229`, `:250`) have the same shape, a wrapper in scope with a method replacement, but take no CB index. I sized them as isolated. The definition could cover NoC free functions with a `Noc` in scope.
3. **Fabric-owned kernels and the Device 2.0 gate.** "Every kernel this op exercises — regardless of where the kernel file lives" pulls in `tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp`. The factory names it as a `kernel_source`, but it is fabric infrastructure, reached only on an Appendix A path, and its Metal 2.0 form would presumably come with mux support. I reported it and routed it to the fabric team as a question rather than as Device 2.0 work. The recipe could say whether fabric-owned kernels gate an op.
4. **Unnamed argument shape in the sanction rule.** "Each sanction covers the call, not its arguments: an address generator, a CB-index free function or a raw program-semaphore address …", and `ccl_port.md`'s "raw `noc_async_*` on hand-built addresses, address generators, program semaphores by raw address", both leave out a plain `get_noc_addr(addr)` on a `GlobalSemaphore` address. Meanwhile the coupling table marks "A `GlobalSemaphore`'s address, or a NoC address built from it" as ✓ OK. `unicast_reader.cpp:77` and `:143` fall in this gap; I asked rather than counted (Question 1).
5. **`Backdoor custom hash` is code-visible but has no routing.** "The list above is the whole cross-check" leaves it out, so a code-vs-sheet disagreement on it has no defined route. I recorded it as non-gating and asked the sheet owner.
6. **`ccl_port.md` RPCM target resolution.** The RPCM section says "Targets are the legacy `dst_nodes` in the same order, resolved per above", and "above" is the N/S/E/W/Z neighbour scan labelled "Same resolution as legacy append_fabric_connection_rt_args". But legacy `append_routing_plane_connection_manager_rt_args` resolves each destination's direction from the routing tables (`control_plane.get_forwarding_direction`, `tt_metal/fabric/fabric.cpp:453-459`), which the same doc warns "can choose the long way round on a ring's wrap". For immediate-neighbour peers, all_gather's case, the two should agree, and I made it a porter check. The doc could say which resolution an RPCM port reproduces.
7. **The "Feature Support — Variadic-CTA" template row** has no defining section or Appendix A entry; the string appears only at `metal2_audit.md:582`. I reported Ok, since the CTA lists are fixed.
8. **The provenance command and untracked doc copies.** "If the command prints nothing … record that instead". I recorded that, plus the line from the source commit and a byte-identity check. The recipe could suggest that.
9. **Porting one factory of a variant.** `ttnn_factory.md` is silent on porting one factory of a multi-factory `program_factory_t` while the other stays legacy. The code supports it (per-alternative dispatch, `ttnn/api/ttnn/device_operation.hpp:335-366`), and `reduction/topk` is a shipped precedent. A line would save the next auditor the check.
10. **CB-endpoints precondition granularity.** The precondition ("Run this only when … the Device 2.0 gate is GREEN, or RED only on isolated CB-index holdovers") reads op-level. I applied it per factory: the multicast kernels are GREEN, so its census ran; unicast was deferred.
11. **Two homes for the TTNN factory analysis.** `ttnn_factory.md` asks for a `## TTNN ProgramFactory` block in the audit report, while the audit template folds the same facts into Team-only → TTNN factory analysis. I nested the block under Team-only to satisfy both.
