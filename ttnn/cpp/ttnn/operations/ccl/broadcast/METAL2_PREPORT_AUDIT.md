# Metal 2.0 Audit Findings — `ttnn/cpp/ttnn/operations/ccl/broadcast`

- **`BroadcastDeviceOperation`** (`device/broadcast_device_operation.hpp:21`)
  - `BroadcastProgramFactory` (`device/broadcast_program_factory.cpp`): the only factory. `create_workload_descriptor` (`:298`) allocates two `GlobalSemaphore`s, runs `Synchronize`, then builds one `ProgramDescriptor` per mesh coordinate through `build_broadcast_descriptor_at` (`:27`).
  - Kernels (owned by this op, picked by layout at `:193-195`, `:204-206`):
    - TILE: `device/kernels/broadcast_tile_reader.cpp` + `broadcast_tile_writer.cpp`
    - ROW_MAJOR: `device/kernels/broadcast_rm_reader.cpp` + `broadcast_rm_writer.cpp`
  - One coordinate is the sender (`is_sender`, `:131`, a CTA). On the other coordinates the reader does nothing and the writer only joins the barrier and waits for the out-ready semaphore.
- Audited together with `ccl/all_broadcast` (separate report: `ccl/all_broadcast/METAL2_PREPORT_AUDIT.md`), which file-path-instantiates these same four kernels. The two ops are the kernels' only consumers.

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `0a1f8cc2652 2026-12-03 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`

**Code audited:** branch `akertesz/op-porting-recipe`, which is `origin/main` (`74933f25e2f`, 2026-12-03) plus doc commits plus one code commit, `56da02703f9` *"broadcast, all_broadcast: address the output with its own layout"* — **draft PR #68119**, not yet on `main`. The Device 2.0 migration of the kernels (#67981, `202770fe84b`) **is on `main`**. This report replaces the 2026-12-02 one in this directory, which was RED on exactly the defect #68119 fixes.

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/ccl/broadcast` |
| **Overall** | **GREEN** — on a base that includes PR #68119 (see Result) |
| **DOps / Factories** | `BroadcastDeviceOperation` → `BroadcastProgramFactory` |
| *Prereqs* — Device 2.0 (every kernel used) | Yes (on `main` since #67981) |
| *Prereqs* — Cross-op escapes | Ok — kernel includes are include-only; kernels lent to `ccl/all_broadcast` |
| *Feature Support* — overall | GREEN (every Appendix A row `N/A`) |
| *Feature Support* — Variadic-CTA | Ok |
| *TTNN Readiness* — `Is able to port?` (the gate) | Yes (cross-check clean) |
| *TTNN Readiness* — Concept (current) | `WorkloadDescriptor` |
| *TTNN Readiness* — Execution Model | `MPMD` (`Secretly SPMD Workload?` = `no`, confirmed) |
| *TTNN Readiness* — Custom hash | No. Backdoor `attribute_values` = yes, complete (`device/broadcast_device_operation_types.hpp:53-58`, all 7 fields). Not a gate; the port leaves it. |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No |
| *TTNN Readiness* — `override_runtime_arguments` | No |
| *TTNN Readiness* — Pybind `create_descriptor` | No (`broadcast_nanobind.cpp:59` binds the function only) |
| *TTNN Readiness* — Op-owned tensors | No (op-owned **GlobalSemaphores** only, `program_factory.cpp:310-313`) |
| *TTNN Readiness* — Target concept | `MeshWorkloadSpecFactoryConcept` |
| *Port work* — Offset base pointer | none |
| *Port work* — Tensor bindings (per binding) | `input` Case 1 · `output` Case 1 |
| *TTNN Readiness* — TensorParameter relaxation | `none` (clears) |
| *Port work* — TensorAccessor 3rd arg | none — no accessor passes a 3rd argument |
| *Port work* — CB endpoints | legal — `c_in0` 1P+1C on every coordinate |

## Result

**GREEN → brief issued** (`METAL2_PORT_BRIEF.md`), **on one precondition: the port branch must be based on a `main` that includes PR #68119** (draft, branch `gchoudhary/ccl-broadcast-output-layout`).

Why the precondition matters. On `main` today the writer's accessor layout comes from the **input** buffer (`main:device/broadcast_program_factory.cpp:191`, `TensorAccessorArgs(input_tensor.buffer())`), while its base address is the output's. Metal 2.0 can't express that: `TensorAccessor(tensor::dst)` takes layout and base from one binding. A port from `main` would silently switch the writer to the output's own layout — a functional change for any caller whose `memory_config` differs from the input's. #68119 makes exactly that switch on the ops side (`:191` now `TensorAccessorArgs(tensor_return_value.buffer())`) and adds validation (`device/broadcast_device_operation.cpp:42-67`) that rejects the configs where the writer's input-derived page geometry would still differ. With #68119 in the base, the port is a syntax swap. If #68119 changes in review, re-audit the output binding.

## Gate detail

- **TTNN factory concept (`Is able to port?`):** **GREEN.** Sheet fetched 2026-12-03. Row `ccl/broadcast` / `BroadcastDeviceOperation` / `BroadcastProgramFactory`: `Is able to port?` = `yes`, `Known op issues` = empty, `TensorParameter relaxation` = `none`, `Op Classification` = `PD Op (pointer-patching)`, `Execution Model` = `MPMD`, `Porting Target` = `MeshWorkloadSpecFactoryConcept`. Cross-check:
  - `Concept` = `WorkloadDescriptor` ✓ (`device/broadcast_program_factory.hpp:15-21`, `create_workload_descriptor` only).
  - `Custom hash` = `no` ✓ (no `compute_program_hash`). Backdoor = `(complete)` ✓ (`broadcast_device_operation_types.hpp:53-58`).
  - `Runtime-args update (get_dynamic_runtime_args)` = `no` ✓. `Override runtime args method?` = `no` ✓.
  - `Pybind descriptor` = `no` ✓ (`broadcast_nanobind.cpp:59`, `bind_function<"broadcast">`).
  - `Op-owned tensors?` = `no` ✓ (`workload_descriptor.buffers` never filled). `Secretly SPMD Workload?` = `no` ✓: `is_sender` (`:131`), `num_targets_forward/backward` (`:65-66`) and the mcast hop CTAs (`:177-188`) are per-coordinate compile-time args.
  - `Smuggled pointer` = `no` ✓: tensor addresses are `Buffer*` bindings (`:237`, `:289-290`); the two semaphore RTAs carry `// smuggled-rta-ok` (`:251`, `:259-260`) and are op-allocated.
  - Factory set: one row ↔ one factory ✓. No invariant violated.
- **Device 2.0 (every kernel used):** **GREEN.** All four kernels use `Noc`, `CircularBuffer`, `CoreLocalMem` and `TensorAccessor`. Every remaining raw call is sanctioned:
  - Raw `GlobalSemaphore` primitives on op-allocated semaphore addresses: `noc_semaphore_wait_min` / `_set` / `_inc` / `_wait` (`broadcast_tile_writer.cpp:112-113, 185, 191, 196, 208, 213`; `broadcast_rm_writer.cpp:117-118, 205, 211, 216, 228, 232`).
  - Fabric device API: `safe_get_noc_addr`, `PacketHeaderPool`, `RoutingPlaneConnectionManager`, `open_connections` / `close_connections`, `fabric_multicast_*`, `linear::addrgen_detail::get_noc_address` over the `TensorAccessor`.
  - `get_write_ptr()` / `get_read_ptr()` are `CircularBuffer` methods. No address generators, no program semaphores, no CB-index free functions.
- **Feature compatibility:** GREEN — no gate fired.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | |
  | CBDescriptor `address_offset` (non-zero) | N/A | the one `CBDescriptor` (`:119-127`) sets no offset |
  | GlobalSemaphore in a compute kernel | N/A | no compute kernels |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | both semaphores op-allocated (`:310-313`), parked on `WorkloadDescriptor::semaphores` |
  | Fabric mux | N/A | mux helpers in `minimal_ccl_common.hpp` are included, never called |
  | RPCM with per-route or auto-selected links | N/A | `append_routing_plane_connection_manager_rt_args(…, {link}, …)` (`:279-287`) |
  | MeshSocket | N/A | |
  | Fused CCL op signalers | N/A | |

- **CB endpoints (GATE-free):** one CB, `c_in0` (`:119-127`), over `sender_worker_core_range` (one worker core per link). Sender coordinate: reader FIFO-produces (`reserve_back`/`push_back`), writer FIFO-consumes (`wait_front`/`pop_front`) → **1P+1C, legal**. Non-sender coordinates: no run-time touch, but the writer constructs `CircularBuffer cb0(cb0_id)` unconditionally (`broadcast_tile_writer.cpp:77`, `broadcast_rm_writer.cpp:79`) and the reader references it inside a plain `if (is_sender)` (`broadcast_tile_reader.cpp:32-44`, `broadcast_rm_reader.cpp:34-46`), not `if constexpr` → keep the same unconditional 1P+1C spec. Matches legacy L1 use.
- **Offset base pointers:** **GREEN.** Bare `Buffer*` bases only (`:237` input, `:289-290` output). Not in the offset-base-pointer triage doc; scan clean.
- **TensorParameter analysis (Case 2):** **GREEN** — no Case 2.

  | Binding | Delivery | Kernel use | Verdict |
  |---|---|---|---|
  | `input` | `Buffer*` RTA 0 (`:237`) | `TensorAccessor(args, addr)` (`broadcast_tile_reader.cpp:41`, `broadcast_rm_reader.cpp:43`), args from the input buffer (`:190`) | Case 1 |
  | `output` | `Buffer*` leading RTA 0 (`:289-290`) | `TensorAccessor(args, addr)` (`broadcast_tile_writer.cpp:73`, `broadcast_rm_writer.cpp:75`), args from the output buffer (`:191`, **with #68119**) | Case 1 |

  The writer also computes remote destinations from the local accessor (`linear::addrgen_detail::get_noc_address(tensor0_addrgen, …)`, `broadcast_tile_writer.cpp:139, 162-163`; `broadcast_rm_writer.cpp:145, 162, 181-182`). That relies on the output sitting at the same address on every device, which a mesh buffer guarantees; the port doesn't change it.
- **TensorAccessor 3rd argument:** **N/A** — no accessor passes a 3rd argument. Not in the 3rd-arg triage doc.

## Port-work summary  *(mirrors the brief)*

- **Tensor bindings:** `input` Case 1 (reader). `output` Case 1 (writer).
- **TensorParameter relaxation:** none.
- **TensorAccessor 3rd arg:** none.
- **CB endpoints:** `c_in0` 1P+1C (reader PRODUCER, writer CONSUMER) on every coordinate.
- **GlobalSemaphores:** two op-allocated → `MeshWorkloadArtifacts::global_semaphores`; kernel reads both addresses from `GlobalSemaphore(global_sem::…)`.
- **Fabric:** one RPCM `FabricConnectionsSpec` per coordinate, targets = present neighbours in legacy order, one link per worker core.

## Heads-ups  *(mirrors the brief)*

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** the four kernels live here and are lent to `ccl/all_broadcast`. No `_metal2` fork exists. Sunset list: `ccl/broadcast`, `ccl/all_broadcast`. `experimental/ccl/all_gather_async`'s `AllGatherViaBroadcastFactory` binds its **own** same-named copies (`experimental/ccl/all_gather_async/device/kernels/broadcast_rm_*.cpp`) — not a consumer.
- **Indexed-collection args:** none. The writer's RTAs are a fixed `arg_idx++` run; the trailing RPCM connection args are framework-owned under the port.
- **Other:** dead CTA `row_size` in the RM kernels; `num_connections` RTA; `FABRIC_2D` safe; smallest mesh — see the brief's *Watch for*.

## Team-only

- **Out-of-directory coupling & donor shape:** **✓ clean.**

  | Op kernel | Donor | Class | Shape |
  |---|---|---|---|
  | `broadcast_tile_writer.cpp`, `broadcast_rm_writer.cpp` | `ccl/common/kernels/minimal_ccl_common.hpp`, `ccl/shared_with_host/hetergeneous_data_structs.hpp`, `ccl/kernel_common/worker_routing_utils.hpp` | in-family | include-only — no function called |
  | all four | `tt_metal/hw/inc/api/*`, `tt_metal/fabric/hw/inc/*` | `tt_metal` | no concern |

  Borrowed kernel files: none (this op owns its kernels). Lent to `ccl/all_broadcast` (`all_broadcast_program_factory.cpp:200-211`). Host API consumers of this op: none outside the op found.
- **Relaxation candidates:** none. The backdoor `attribute_values` lists every attribute, so it equals the default hash.
- **TTNN factory analysis:** `WorkloadDescriptor`, MPMD, no op-owned tensors, no custom hash (backdoor complete), no `get_dynamic_runtime_args`, no override, no pybound `create_descriptor`. Two op-allocated `GlobalSemaphore`s via `ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0)`, then `Synchronize` (`:310-317`). Target `MeshWorkloadSpecFactoryConcept`, one entry per coordinate (`:320-330`). Per coordinate: `is_sender`, forward/backward neighbours and hop counts, `wait_output_semaphore` / `reset_global_semaphore` (`:243-244`). A 2-device call is forced to `Linear` (`broadcast_device_operation.cpp:134-137`).

## Misc anomalies

- **RM work split mixes two counts** (`device/broadcast_program_factory.cpp:229-235`): `base_pages_per_worker` is in rows, `remainder` in pages. Wrong for width/block-sharded RM with `num_links > 1`. Same in `all_broadcast`.
- **Dead CTA `row_size`** (index 2) is passed to the RM kernels (`:146` reader, `:168` writer) but never read (`broadcast_rm_reader.cpp:19-24`, `broadcast_rm_writer.cpp:28-35` skip index 2).
- **`get_read_ptr()` before `wait_front()`** in `broadcast_rm_writer.cpp:124-125`. Harmless on Gen1.
- **Non-sender coordinates** get reader RTAs (`:237-240`) and a CB that their kernels never use at run time. Harmless.
- **`attributes()` omits `sub_device_id`** (`broadcast_device_operation_types.hpp:40-51`) while `attribute_values()` includes it (`:55-58`). Reflection/printing only.

## Questions for the user

1. **Base for the port:** #68119 is a draft. Should the port wait for it to merge, or stack on its branch? Either works; porting from a `main` without it does not (see Result).

## Recipe notes

- **Code audited ≠ `main`.** The recipe assumes the audited checkout is what the port starts from. Here a GREEN depends on an open PR. I issued the brief with a hard precondition rather than RED, because the only blocker is the PR landing and the op code it lands is what I audited. A status value for "GREEN once <PR> lands" would make this cleaner.
- **RPCM direction resolution.** `ccl_port.md` (*RoutingPlaneConnectionManager*) says to resolve targets with `fabric_target`, which scans N, S, E, W, Z for an immediate neighbour. Legacy RPCM instead uses `control_plane.get_forwarding_direction` (`tt_metal/fabric/fabric.cpp:449-457`). For this op the two agree: both targets are immediate neighbours, and legacy `TT_FATAL`s on two routes in one direction (`fabric.cpp:462-473`), so any wrap-route that went the long way would already fail in legacy. Worth one sentence in `ccl_port.md` saying when the two can differ.
- **Static token reference vs run-time touch** (CB endpoints). On non-sender coordinates no kernel touches `c_in0` at run time, but both kernels name it. The census counts touches; Metal 2.0 needs a binding for every referenced token. I counted the reference. The recipe could say so.
