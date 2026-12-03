# Metal 2.0 Audit Findings — `ttnn/cpp/ttnn/operations/ccl/all_broadcast`

- **`AllBroadcastDeviceOperation`** (`device/all_broadcast_device_operation.hpp:22`)
  - `AllBroadcastProgramFactory` (`device/all_broadcast_program_factory.cpp`): the only factory. `create_workload_descriptor` (`:327`) allocates two `GlobalSemaphore`s, runs `Synchronize`, then builds one `ProgramDescriptor` per mesh coordinate through `build_program_descriptor_at` (`:29`).
  - The op owns no kernels. It loads four kernel files from the sibling op `ccl/broadcast` by file path, picked by layout (`:200-202`, `:209-211`):
    - TILE: `ccl/broadcast/device/kernels/broadcast_tile_reader.cpp` + `broadcast_tile_writer.cpp`
    - ROW_MAJOR: `ccl/broadcast/device/kernels/broadcast_rm_reader.cpp` + `broadcast_rm_writer.cpp`
  - Every coordinate is a sender (`is_sender` CTA hard-wired `true`, `:139`, `:150`, `:161`, `:174`). Device `d` writes its input into `output_tensors[ring_index(d)]` locally and on every other device of the line; it returns `ring_size` tensors.
- Audited together with `ccl/broadcast` (separate report: `ccl/broadcast/METAL2_PREPORT_AUDIT.md`), which owns and runs the same four kernels.

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `0a1f8cc2652 2026-12-03 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`

**Code audited:** branch `akertesz/op-porting-recipe`, which is `origin/main` (`74933f25e2f`, 2026-12-03) plus doc commits plus one code commit, `56da02703f9` *"broadcast, all_broadcast: address the output with its own layout"* — **draft PR #68119**, not yet on `main`. The kernels' Device 2.0 migration (#67981, `202770fe84b`) **is on `main`**. This report replaces the 2026-12-02 one in this directory, which was RED on exactly the defect #68119 fixes.

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/ccl/all_broadcast` |
| **Overall** | **GREEN** — on a base that includes PR #68119 (see Result) |
| **DOps / Factories** | `AllBroadcastDeviceOperation` → `AllBroadcastProgramFactory` |
| *Prereqs* — Device 2.0 (every kernel used) | Yes (all four borrowed kernels; on `main` since #67981) |
| *Prereqs* — Cross-op escapes | Ok — all four kernels borrowed from `ccl/broadcast`; their includes are include-only |
| *Feature Support* — overall | GREEN (every Appendix A row `N/A`) |
| *Feature Support* — Variadic-CTA | Ok |
| *TTNN Readiness* — `Is able to port?` (the gate) | Yes (cross-check clean) |
| *TTNN Readiness* — Concept (current) | `WorkloadDescriptor` |
| *TTNN Readiness* — Execution Model | `MPMD` (`Secretly SPMD Workload?` = `no`, confirmed) |
| *TTNN Readiness* — Custom hash | No (no backdoor either) |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No |
| *TTNN Readiness* — `override_runtime_arguments` | No |
| *TTNN Readiness* — Pybind `create_descriptor` | No (`all_broadcast_nanobind.cpp:56` binds the function only) |
| *TTNN Readiness* — Op-owned tensors | No (op-owned **GlobalSemaphores** only, `program_factory.cpp:348-351`) |
| *TTNN Readiness* — Target concept | `MeshWorkloadSpecFactoryConcept` |
| *Port work* — Offset base pointer | none |
| *Port work* — Tensor bindings (per binding) | `input` Case 1 · `output` (`output_tensors[ring_index]`) Case 1 |
| *TTNN Readiness* — TensorParameter relaxation | `none` (clears) |
| *Port work* — TensorAccessor 3rd arg | none — no accessor passes a 3rd argument |
| *Port work* — CB endpoints | legal — `c_in0` 1P+1C |

## Result

**GREEN → brief issued** (`METAL2_PORT_BRIEF.md`), **on one precondition: the port branch must be based on a `main` that includes PR #68119** (draft, branch `gchoudhary/ccl-broadcast-output-layout`).

Why. On `main` today, a **sharded** input makes the writer address the output with the **input's** layout (`main:device/all_broadcast_program_factory.cpp:192-195`, `TensorAccessorArgs(sharded ? input_tensor.buffer() : output_tensor.buffer())`), with the output's base address. Metal 2.0 can't express that — `TensorAccessor(tensor::dst)` takes layout and base from one binding — so a port from `main` would silently switch the writer to the output's own layout whenever the output config differs from a sharded input's. #68119 makes that switch on the ops side (`:192` now `TensorAccessorArgs(output_tensor.buffer())`) and adds validation (`device/all_broadcast_device_operation.cpp:42-67`) rejecting the configs where the writer's input-derived page geometry would still differ. `test_all_broadcast_output_mem_config` (`tests/nightly/t3000/ccl/test_new_all_broadcast.py:606-615`) runs differing output configs, so this path is exercised. With #68119 in the base, the port is a syntax swap. If #68119 changes in review, re-audit the output binding.

## Gate detail

- **TTNN factory concept (`Is able to port?`):** **GREEN.** Sheet fetched 2026-12-03. Row `ccl/all_broadcast` / `AllBroadcastDeviceOperation` / `AllBroadcastProgramFactory`: `Is able to port?` = `yes`, `Known op issues` = empty, `TensorParameter relaxation` = `none`, `Op Classification` = `PD Op (pointer-patching)`, `Execution Model` = `MPMD`, `Porting Target` = `MeshWorkloadSpecFactoryConcept`. Informational: `Formerly custom hashed?` = `yes`, `Pointer patching perf issue?` = `needs analysis`. Cross-check:
  - `Concept` = `WorkloadDescriptor` ✓ (`device/all_broadcast_program_factory.hpp:12-36`, `create_workload_descriptor` only).
  - `Custom hash` = `no` ✓; backdoor = `no` ✓ (`AllBroadcastParams` has no `attribute_values` / `to_hash`, `all_broadcast_device_operation_types.hpp:13-21`).
  - `Runtime-args update (get_dynamic_runtime_args)` = `no` ✓. `Override runtime args method?` = `no` ✓.
  - `Pybind descriptor` = `no` ✓ (`all_broadcast_nanobind.cpp:56`, `bind_function<"all_broadcast">`).
  - `Op-owned tensors?` = `no` ✓ (`workload_descriptor.buffers` never filled). `Secretly SPMD Workload?` = `no` ✓: `num_targets_forward/backward` (`:68-69`) and the mcast hop CTAs (`:177-188`) derive from `ring_index`.
  - `Smuggled pointer` = `no` ✓: the writer's placeholder `->address()` (`:265-267`) is replaced by a `Buffer*` before emplacing (`:313-319`); reader address is `Buffer*` (`:248`). Semaphore RTAs (`:268`, `:276`) are op-allocated.
  - Factory set: one row ↔ one factory ✓. No invariant violated.
- **Device 2.0 (every kernel used):** **GREEN.** Same four kernels and evidence as the `ccl/broadcast` report (owner: `ccl/broadcast`): `Noc` / `CircularBuffer` / `CoreLocalMem` / `TensorAccessor` throughout; the remaining raw calls are sanctioned `GlobalSemaphore` primitives on op-allocated addresses and the fabric device API.
- **Feature compatibility:** GREEN — no gate fired.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | |
  | CBDescriptor `address_offset` (non-zero) | N/A | the one `CBDescriptor` (`:120-128`) sets no offset |
  | GlobalSemaphore in a compute kernel | N/A | no compute kernels |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | both semaphores op-allocated (`:348-351`), parked on `WorkloadDescriptor::semaphores` |
  | Fabric mux | N/A | mux helpers in `minimal_ccl_common.hpp` are included, never called |
  | RPCM with per-route or auto-selected links | N/A | `append_routing_plane_connection_manager_rt_args(…, {link}, …)` (`:299-307`) |
  | MeshSocket | N/A | |
  | Fused CCL op signalers | N/A | |

- **CB endpoints (GATE-free):** one CB, `c_in0` (`:120-128`), over `sender_worker_core_range`. Every coordinate is a sender: reader FIFO-produces, writer FIFO-consumes → **1P+1C, legal**.
- **Offset base pointers:** **GREEN.** Bare `Buffer*` bases only (`:248` input, `:315` output). Not in the triage doc; scan clean.
- **TensorParameter analysis (Case 2):** **GREEN** — no Case 2.

  | Binding | Delivery | Kernel use | Verdict |
  |---|---|---|---|
  | `input` | `Buffer*` RTA 0 (`:248`) | `TensorAccessor(args, addr)` (`broadcast_tile_reader.cpp:41`, `broadcast_rm_reader.cpp:43`), args from the input buffer (`:191`) | Case 1 |
  | `output` = `output_tensors[ring_index]` | `Buffer*` RTA 0 (`:315`) | `TensorAccessor(args, addr)` (`broadcast_tile_writer.cpp:73`, `broadcast_rm_writer.cpp:75`), args from the same output buffer (`:189`, `:192`, **with #68119**) | Case 1 |

- **TensorAccessor 3rd argument:** **N/A** — no accessor passes a 3rd argument.

## Port-work summary  *(mirrors the brief)*

- **Tensor bindings:** `input` Case 1 (reader). `output` Case 1 (writer), one element of the returned vector per coordinate.
- **TensorParameter relaxation:** none.
- **TensorAccessor 3rd arg:** none.
- **CB endpoints:** `c_in0` 1P+1C.
- **GlobalSemaphores:** two op-allocated (buffer type follows `use_l1_small_for_semaphores`) → `MeshWorkloadArtifacts::global_semaphores`.
- **Fabric:** one RPCM `FabricConnectionsSpec` per coordinate, targets = present neighbours in legacy order, one link per worker core.

## Heads-ups  *(mirrors the brief)*

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all four kernels are **borrowed** from `ccl/broadcast/device/kernels/`. No `_metal2` fork exists. Sunset list: `ccl/broadcast`, `ccl/all_broadcast`. `AllGatherViaBroadcastFactory` (`experimental/ccl/all_gather_async`) uses its own copies, not these.
- **Indexed-collection args:** none.
- **Other:** 2-device ring; dead CTA `row_size`; `num_connections`; smallest mesh — see the brief.

## Team-only

- **Out-of-directory coupling & donor shape:** **✓ clean** for function calls (the borrowed kernels' in-family includes — `minimal_ccl_common.hpp`, `hetergeneous_data_structs.hpp`, `worker_routing_utils.hpp` — are include-only; `tt_metal/*` no concern).

  Borrowed kernel files:

  | Kernel | Owner | Other consumers | `_metal2` fork |
  |---|---|---|---|
  | `ccl/broadcast/device/kernels/broadcast_tile_reader.cpp` | `ccl/broadcast` | none besides owner | no |
  | `ccl/broadcast/device/kernels/broadcast_tile_writer.cpp` | `ccl/broadcast` | none besides owner | no |
  | `ccl/broadcast/device/kernels/broadcast_rm_reader.cpp` | `ccl/broadcast` | none besides owner (`experimental/ccl/all_gather_async` has a separate same-named copy) | no |
  | `ccl/broadcast/device/kernels/broadcast_rm_writer.cpp` | `ccl/broadcast` | as above | no |

  Host API consumers: `experimental/ccl/composite_common.cpp:401` (`ttnn::all_broadcast`) and `:485` (`ttnn::prim::all_broadcast`). The port doesn't change the API, so they are unaffected.
- **Relaxation candidates:** none.
- **TTNN factory analysis:** `WorkloadDescriptor`, MPMD, no op-owned tensors, no custom hash, no `get_dynamic_runtime_args`, no override, no pybound `create_descriptor`. Two op-allocated `GlobalSemaphore`s via `create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type)` with `sem_buffer_type` = `L1_SMALL` when `use_l1_small_for_semaphores` (`:346-351`), then `Synchronize` (`:355`). Target `MeshWorkloadSpecFactoryConcept`, one entry per coordinate (`:362-366`). Per coordinate: `ring_index` → hop counts and CTAs, neighbours, and which output tensor is bound.

## Misc anomalies

- **RM work split mixes two counts** (`device/all_broadcast_program_factory.cpp:236-242`): base in rows, remainder in pages. Wrong for width/block-sharded RM with `num_links > 1`. Same in `broadcast`.
- **Dead CTA `row_size`** (index 2, `:146` reader, `:168` writer), never read by the RM kernels.
- **Writer RTA 0 computed then discarded** (`:265-267`): `->address()` placeholder overwritten by the `Buffer*` at `:315`. Harmless.
- **2-device `Ring`** isn't forced to `Linear` here (unlike `broadcast_device_operation.cpp:134-137`). Forward and backward resolve to the same chip, and legacy RPCM `TT_FATAL`s on two routes in one direction (`tt_metal/fabric/fabric.cpp:462-473`). So that config fails today; the port's exclusive-link check would fail it too.

## Questions for the user

1. **Base for the port:** #68119 is a draft. Wait for it to merge, or stack the port on its branch? Porting from a `main` without it does not work (see Result).

## Recipe notes

- **Code audited ≠ `main`.** Same as the `broadcast` report: GREEN depends on an open PR, so I issued the brief with a hard precondition. A status value for "GREEN once <PR> lands" would fit this case.
- **RPCM direction resolution.** Same note as `broadcast`: legacy RPCM resolves through `control_plane.get_forwarding_direction`, while `ccl_port.md`'s `fabric_target` scans for an immediate neighbour. They agree here (immediate neighbours only; legacy rejects duplicate directions).
- **Per-coordinate binding of one element of a returned vector.** Each coordinate binds a different `output_tensors[i]`. `ttnn_factory.md` covers it (a `TensorArgument` must reference a tensor reachable from the factory's parameters), but no example shows a per-coordinate choice from `tensor_return_value`. One line in `ccl_port.md` would help.
