# Metal 2.0 Audit Findings — `ttnn/cpp/ttnn/operations/point_to_point`

- **`PointToPointOp`** (`device/host/point_to_point_device_op.hpp:20`) — one DeviceOperation, one program factory:
  - `PointToPointOp::SendReceive` (`create_workload_descriptor`, `device/host/point_to_point_device_op.cpp:210`). It builds a `WorkloadDescriptor` from three `ProgramDescriptor` builder functions and picks between them at run time:
    - **Cross-device path** (`send_coord != receive_coord`): `send_program_factory` (`device/host/send_program_factory.cpp`) on `send_coord` + `receive_program_factory` (`device/host/receive_program_factory.cpp`) on `receive_coord`, plus one op-allocated `GlobalSemaphore` (`point_to_point_device_op.cpp:243`, then `Synchronize`, parked on `WorkloadDescriptor::semaphores` at `:258`).
    - **Same-device path** (`send_coord == receive_coord`): `local_copy_program_factory` (`device/host/local_copy_program_factory.cpp`) on that one coord, with no fabric and no semaphore.
- Kernels, all data-movement and all owned by the op (`device/kernels/dataflow/`): `reader_unary_interleaved_start_id_gen.cpp`, `writer_unary_interleaved_start_id_gen.cpp`, `writer_send.cpp`, `reader_receive.cpp`; shared header `device/kernels/common.hpp`. No compute kernels. No unreferenced kernel files.

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `b55b67dc383 2026-12-04 docs(metal_2.0): Case 2 raw-pointer gates route to the ops team`

**Code audited:** `origin/main` + PR #68509 (`d0fd9e9763a`, *"[Cleanup] point_to_point: migrate kernels to the Device 2.0 data movement API"*), i.e. the op **as it will be once #68509 merges**. #68509 is a draft and unmerged at the time of writing. **This GREEN holds only after it merges.** On `main` today the Device 2.0 gate is still RED (previous audit). If #68509 changes before merge, re-check the Device 2.0 gate against the merged version.

**History.**

| Gate | Audit 1 | Audit 2 (after #68281) | **This audit (after #68509)** |
|---|---|---|---|
| Device 2.0 | RED | RED | **GREEN** |
| TensorAccessor 3rd argument | RED (Special, intermediate) | GREEN | GREEN |
| TTNN factory concept | not evaluated (no sheet) | GREEN | GREEN |
| Feature compatibility / Offset base pointers / TensorParameter Case 2 | GREEN | GREEN | GREEN |

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/point_to_point` |
| **Overall** | **GREEN** (once #68509 merges) |
| **DOps / Factories** | `PointToPointOp` → `SendReceive` (builders: `send_program_factory`, `receive_program_factory`, `local_copy_program_factory`) |
| *Prereqs* — Device 2.0 (every kernel used) | **Yes** (after #68509) |
| *Prereqs* — Cross-op escapes | Ok — donor calls are shape-clean; the kernels are bound outside the op only by `test_generic_op.py` (see Heads-ups) |
| *Feature Support* — overall | GREEN — no Appendix A entry fires (all rows N/A) |
| *Feature Support* — Variadic-CTA | Ok |
| *TTNN Readiness* — `Is able to port?` (the gate) | **Yes** |
| *TTNN Readiness* — Concept (current) | `WorkloadDescriptor` |
| *TTNN Readiness* — Execution Model | `MPMD` (`Secretly SPMD Workload?` = `no`, confirmed) |
| *TTNN Readiness* — Custom hash | No `compute_program_hash`. Backdoor: the hand-written `attribute_values()` (`point_to_point_device_op.hpp:30`). Not a gate; the port leaves it intact. |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No |
| *TTNN Readiness* — `override_runtime_arguments` | No |
| *TTNN Readiness* — Pybind `create_descriptor` | No |
| *TTNN Readiness* — Op-owned tensors | No. Op-owned `GlobalSemaphore`: yes → `MeshWorkloadArtifacts::global_semaphores` |
| *TTNN Readiness* — Target concept | `MeshWorkloadSpecFactoryConcept` |
| *Port work* — Offset base pointer | none — GREEN |
| *Port work* — Tensor bindings (per binding) | input: Case 1 · intermediate: Case 1 · output: Case 1 |
| *TTNN Readiness* — TensorParameter relaxation | `none` (clears) |
| *Port work* — TensorAccessor 3rd arg | drop (Class 2) at `reader_unary_…:26`, `writer_unary_…:24` |
| *Port work* — CB endpoints | 1P+1C ×3, self-loop ×4 (all DM), no dead CBs, no multi-binding |

## Result

**GREEN → brief issued** (`METAL2_PORT_BRIEF.md`), **conditional on #68509 merging first.**

With #68509 all four kernels are on the Device 2.0 API, so every gate clears:
- the intermediate page-size fix (#68281) is already on `main`;
- the readiness sheet says `Is able to port?` = `yes`;
- no unsupported feature is used;
- every tensor reaches its kernel as a clean base through a `TensorAccessor`.

The port targets `MeshWorkloadSpecFactoryConcept`: one program per endpoint coordinate, a fabric connection spec per side, and the op-allocated `GlobalSemaphore` moved to `MeshWorkloadArtifacts::global_semaphores`.

**Decided 2026-12-04: the port forks the four kernels to `_metal2` siblings (rung 2).** Background: `test_generic_op.py` builds legacy programs from all four kernels by file path. Converting the kernels in place (the default for op-owned kernels) breaks that test, which runs in the T3K CCL CI leg. Fork the kernels to `_metal2` siblings (recommended). The alternative, converting in place, can't simply update the test: Python can't express the fabric connections the ported kernels need (Questions 1).

## Gate detail

- **TTNN factory concept (`Is able to port?`):** **GREEN.** The sheet (fetched 2026-12-04 in this session, one row `point_to_point` / `PointToPointOp` / `SendReceive`) reads `Is able to port?` = `yes`. Other cells: `Known op issues` empty, `Smuggled pointer` = `no`, `TensorParameter relaxation` = `none`, `Porting Target` = `MeshWorkloadSpecFactoryConcept`. #68509 touches kernels only, so the code-side cross-check from the previous audit stands unchanged:
  - `Concept` = `WorkloadDescriptor` (`point_to_point_device_op.hpp:55`).
  - `Custom hash` = `no`; `Backdoor custom hash` = `yes` (`attribute_values()`, `:29-30`).
  - `get_dynamic_runtime_args` = `no`; `Override runtime args method?` = `no`; `Pybind descriptor` = `no`.
  - `Op-owned tensors?` = `no`; `Secretly SPMD Workload?` = `no` (the two endpoints run different kernels).
  - One sheet row ↔ one factory variant; invariants hold.
- **Device 2.0 (every kernel used):** **GREEN after #68509.** No CB-index free functions, no raw `noc_async_*`, no address generators, and no program semaphore by raw address remain in any of the four kernels. What is left is all allowed:
  - Raw `GlobalSemaphore` primitives, marked `legacy primitive retained`: `noc_semaphore_wait` / `noc_semaphore_set` (`writer_send.cpp:70-75`, `reader_receive.cpp`).
  - `get_noc_addr(<GlobalSemaphore addr>)`, marked `legacy primitive retained: precomposed uint64_t NoC address` (`writer_send.cpp:117`, `reader_receive.cpp:53`).
  - The fabric device API: `FabricConnectionManager`, packet headers, `fabric_set_unicast_route`, `linear::to_noc_unicast_write`, `perform_payload_send` (`ccl/common/kernels/minimal_ccl_common.hpp:21`).
  - `tt_memmove(Noc, …)` (`data_movement/common/kernels/common.hpp:218`), whose body uses the `Noc` object.

  Remaining CB/NoC use goes through `CircularBuffer` objects and `noc.async_read` / `noc.async_write` with a `TensorAccessor` or CB endpoint.
- **Feature compatibility:** GREEN — no gate fired.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | none |
  | CBDescriptor `address_offset` (non-zero) | N/A | never set |
  | GlobalSemaphore in a compute kernel | N/A | no compute kernels |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | op-allocated (`create_global_semaphore` at `point_to_point_device_op.cpp:243`, parked at `:258`) — the false-positive guard |
  | Fabric mux | N/A | direct connections via `append_fabric_connection_rt_args` (`send_program_factory.cpp:170,175`, `receive_program_factory.cpp:157,162`). `moe_utils.hpp` has mux-v2 branches the kernel never calls. |
  | RPCM with per-route or auto-selected links | N/A | no RPCM |
  | MeshSocket | N/A | none |
  | Fused CCL op signalers | N/A | none |

- **CB endpoints (GATE-free):** every CB is legal or self-loops; see the census below. No multi-binding, no dead CB.
- **Offset base pointers:** **GREEN.** Every tensor base is a bare `Buffer*` RTA; the `mesh_buffer().address()` entries are placeholders replaced by the `Buffer*` (`send_program_factory.cpp:181`, `receive_program_factory.cpp:170`). Not in the dated triage tables; no fold.
- **TensorParameter analysis (Case 2):** **GREEN — no Case 2 binding.** All three bindings feed a `TensorAccessor` (Case 1).
- **TensorAccessor 3rd argument:** **GREEN.** Two sites, both Class 2 (right size on an interleaved accessor, fixed per program because the relaxation is `none`): `reader_unary_interleaved_start_id_gen.cpp:26` (`page_bytes` = `compute_page_size_bytes()` of the input) and `writer_unary_interleaved_start_id_gen.cpp:24` (same, output). The intermediate accessors (`writer_send.cpp:58`, `reader_receive.cpp:69`) take no 3rd argument since #68281. This differs from the dated triage doc, which says Class 1; see Recipe notes.

## Port-work summary  *(mirrors the brief)*

- **Tensor bindings:** `input` Case 1 · `intermediate` Case 1 · `output` Case 1 (legacy delivery: `Buffer*` RTA → `TensorParameter` + binding; kernel uses `TensorAccessor(tensor::<name>)`).
- **TensorParameter relaxation:** `none`.
- **TensorAccessor 3rd arg:** drop at `reader_unary_interleaved_start_id_gen.cpp:26` and `writer_unary_interleaved_start_id_gen.cpp:24` (Class 2). Do not set `dynamic_tensor_shape`.
- **CB endpoints**, per program (all on that program's own cores):

  | Program | CB | Touchers | Disposition |
  |---|---|---|---|
  | send | `c_0` input pages | `reader_unary` FIFO-produces (hard-coded CB 0) · `writer_send` FIFO-consumes | **1P+1C** |
  | send | `c_1` packet header | `writer_send` only (`reserve_back`/`push_back` ×2, never popped; raw header writes) | **self-loop** (DM) |
  | send | `c_2` packet scratch | `writer_send` only (reserve+push once, then raw scratch) | **self-loop** (DM) |
  | receive | `c_0` packet header | `reader_receive` only (reserve+push once) | **self-loop** (DM) |
  | receive | `c_1` packet scratch | `reader_receive` only (reserved, NoC-read into, pushed at end) | **self-loop** (DM) |
  | receive | `c_2` output pages | `reader_receive` FIFO-produces · `writer_unary` FIFO-consumes | **1P+1C** |
  | local copy | `c_0` pages | `reader_unary` FIFO-produces · `writer_unary` FIFO-consumes | **1P+1C** |

## Heads-ups  *(mirrors the brief)*

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all four kernels live in the op's own directory and are bound by no other op's factory. They are bound outside the op by `tests/ttnn/unit_tests/operations/debug/test_generic_op.py:287,295,393,401`, which builds legacy positional `ProgramDescriptor`s from them. That test runs in the T3K CCL CI leg (`run_t3000_ccl_tests`). No `_metal2` sibling exists. See Questions 1.
- **Indexed-collection args:** none. Every kernel reads a fixed set of RTAs/CTAs at constant indices. The fabric connection words are framework-owned after the port, and the `TensorAccessorArgs` CTAs drop.
- **Fabric (CCL) specifics:** each fabric kernel opens **one side**. Legacy writes a forward present-flag, the forward args if present, a backward flag, then the backward args if present (`send_program_factory.cpp:166-176`, `receive_program_factory.cpp:153-163`). In the port, that becomes one one-target `FabricConnectionsSpec` named `forward` or `backward`, declared only on the side that exists, with `links` = the program's single worker core on link 0. The kernels' `build_from_args(conn_arg_idx)` (`writer_send.cpp:46`, `reader_receive.cpp:44`) becomes `build_from_optional_bindings(fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">())`.
- **Arg 9 is read twice.** `dst_is_forward` (`writer_send.cpp:34`) and `sender_is_forward` (`reader_receive.cpp:34`) are read at index 9, which is also where `build_from_args` starts (`conn_arg_idx = 9`, `:44` / `:37`): the forward present-flag doubles as the direction flag. When the connection args leave, this value must stay as a **named** RTA, because `connection_direction_collection(...)` (`:79` / `:61`) uses it. Don't derive it from which token is present; that is a logic change.
- **Peer resolution:** legacy passes `next_fabric_id` (the 1D neighbour from `detail::fabric_1d_routing`, wrap-aware on a ring) to `append_fabric_connection_rt_args`. Resolve it with `ccl_port.md`'s `fabric_target(mesh_device, self, next_fabric_id)` in `CMAKE_UNIQUE_NAMESPACE`. The op is 1D only; packet routing is hop-count based and the tests use `FABRIC_1D`.
- **`GlobalSemaphore`:** op-allocated. Keep `create_global_semaphore(mesh_device, available_cores, 0)` and the `Synchronize(*mesh_device, std::nullopt, {})` exactly. The semaphore moves to `MeshWorkloadArtifacts::global_semaphores` (fill it before taking a reference). The kernels take the address from `GlobalSemaphore(global_sem::<name>).address()` where they read RTA 8 (`writer_send`) / RTA 7 (`reader_receive`). Every downstream use stays: the raw `noc_semaphore_*`, the `get_noc_addr` and the packet header.
- **Smallest mesh:** cross-device tests need ≥2 devices on `FABRIC_1D`. `tests/ttnn/unit_tests/base_functionality/test_copy_point_to_point.py` uses (1,2) (N300); `tests/nightly/t3000/ccl/test_point_to_point.py` uses (2,4) (T3K). The same-device path (`tests/ttnn/unit_tests/operations/point_to_point/test_point_to_point_same_device.py`, (1,1)) runs on one card.

## Team-only

- **Out-of-directory coupling & donor shape** — roll-up **✓ clean**.

  | Op kernel | Donor | Class | Functions used | Shape |
  |---|---|---|---|---|
  | `writer_send`, `reader_receive` | `data_movement/common/kernels/common.hpp` | cross-family | `tt_memmove(Noc, uint32 dst_l1, uint32 src_l1, bytes)`, `round_up` | `Noc` + raw L1 addresses from `cb.get_*_ptr()` — no resource handle crosses; ✓ |
  | `writer_send` | `ccl/common/kernels/moe_utils.hpp` → `minimal_ccl_common.hpp` | cross-family | `perform_payload_send(WorkerToFabricEdmSender&, addr, size, header*)` | fabric sender + raw addresses; ✓ |
  | `writer_send`, `reader_receive` | `tt_metal/fabric/hw/inc/**` | `tt_metal/*` | `FabricConnectionManager`, `linear::to_noc_unicast_write(…, TensorAccessor)` | framework; `TensorAccessor` by reference (Shape 1) ✓ |
  | `writer_send`, `reader_receive` | `point_to_point/device/kernels/common.hpp` | own | `connection_direction_collection` | own |

  - **Borrowed kernel files:** none; the op owns all four.
  - **Lent:** `device/kernels/common.hpp` is included by `ccl/reduce_to_root` kernels (`root_receive_reader_kernel.cpp`, `root2_receive_reader_kernel.cpp`, `root2_writer_kernel.cpp`, `sender_writer_kernel.cpp`). It holds only a fabric-manager helper, which the port does not change.
  - **Other references:** `tests/ttnn/unit_tests/gtests/test_generic_op.cpp:33` includes `point_to_point_device_op.hpp` but uses none of its symbols (a stale include; it keeps compiling as long as the header exists).
- **Relaxation candidates:** none worth recording.
- **TTNN factory analysis:** concept `WorkloadDescriptor`, MPMD, op-owned `GlobalSemaphore` (not a tensor), no override, no pybound descriptor, target `MeshWorkloadSpecFactoryConcept`. One `PerCoordProgram` per legacy `programs` entry: `send_coord` + `receive_coord` on the cross-device path, one coord on the same-device path.

## Misc anomalies  *(team-only, non-gating)*

- **Dead "hash on tensor spec" field.** `operation_attributes_t::_input_tensor_spec` (`point_to_point_device_op.hpp:27`) is commented *"to hash on tensor spec"*, but `attribute_values()` (`:30`) leaves it out. It is probably harmless because the default hash walks `tensor_args.input_tensor`.
- **Reference members in attributes.** `receive_coord` / `send_coord` are `const MeshCoordinate&` (`point_to_point_device_op.hpp:22-23`). They are only valid while the caller's coordinates live.
- **Hard-coded CB index.** `reader_unary_interleaved_start_id_gen.cpp` hard-codes CB 0 while its partner writer takes it from CTA 0. This is an implicit contract with both factories; the port's `dfb::` binding makes it explicit.
- **Stale kernel comment.** The 3rd-arg comment in both unary kernels ("may be stale on program cache hits") doesn't apply under strict spec matching. It goes away with the port's Class 2 drop.
- **Data format of the receive-side packet CB.** `c_1` uses the output's data format with a page of raw packet bytes (`receive_program_factory.cpp`). The CB is data-movement only, so this is harmless.
- **Oversized packet-header CBs.** They are sized for 4 headers (`num_packet_headers_storable * buffering_factor`); `writer_send` uses 2 and `reader_receive` uses 1. This is harmless.

## Questions for the user

1. **RESOLVED 2026-12-04 — fork (a).** The invoker chose rung 2: `_metal2` forks of all four kernels; the legacy copies stay for `test_generic_op.py`. The brief carries the instruction. Original question kept below for the record.

   **How should the port treat `test_generic_op.py`?** It binds all four kernels with legacy positional args (`test_generic_op.py:287,295,393,401`) and runs in T3K CI (`run_t3000_unit_tests.sh:230`). The shared-kernel caution counts only *factory* binders, so read literally there is no consumer and the kernels convert in place. That would break this test.
   - **(a) Fork** all four to `_metal2` siblings (rung 2). The legacy files keep serving the test. This is the default if no one decides.
   - **(b) Convert in place**, and update or retire `test_point_to_point` in `test_generic_op.py` in the same change. **A like-for-like Python update isn't possible today.** The Metal 2.0 form of `generic_op` is bound in Python, and so are `GlobalSemaphore` parameters, but `FabricConnectionsSpec` and the kernel's fabric-connection bindings live in `advanced_options`, which the Python binding keeps "C++ only" (`ttnn/cpp/ttnn-nanobind/program_spec.cpp:178-183`). The ported `writer_send` / `reader_receive` get their connections only from those bindings (`fabric::get_token_if_present`), so a Python test can't drive them. (b) therefore means deleting or skipping the test, which loses the CI coverage, or rewriting it as a C++ gtest. Both are outside the port's scope and need explicit assignment.

## Recipe notes

- **Shared-kernel census vs test binders.** *Caution: Porting a shared kernel* says *"A hit counts only if it is a factory binding that file as a kernel source."* A Python test that builds a `ProgramDescriptor` from the op's kernel by path (`ttnn.generic_op`) is a real binder that an in-place conversion breaks, but it isn't a factory. The recipe doesn't say whether that counts. I recorded it as a question rather than picking a rung; a line in the caution would settle it.
- **Triage doc stale for `point_to_point`.** `2026-07-06_tensor_accessor_3rd_arg_triage.md` line 68 still says Class 1. After #68281 the intermediate passes no 3rd arg, and with the sheet's relaxation `none` the input/output sites are Class 2.
- **Auditing a not-yet-merged prerequisite.** This audit reads the code as it will be after #68509 (a draft PR) merges. The recipe doesn't cover issuing a GREEN conditional on an in-flight prerequisite PR. I stated the condition at the top and in the brief so a porter doesn't start on `main` before it lands.
