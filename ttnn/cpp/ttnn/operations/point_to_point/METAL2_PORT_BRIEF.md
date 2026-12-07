# Metal 2.0 Port Brief — `ttnn/cpp/ttnn/operations/point_to_point`

> Audit cleared all gates. This is your actionable input; the full record is in `METAL2_PREPORT_AUDIT.md`.
>
> **Precondition: PR #68509 (Device 2.0 kernel migration, `d0fd9e9763a`) must be merged before you start.** The audit read the op as `origin/main` + #68509. On a `main` without it, the Device 2.0 gate is RED. Check with `git log --oneline -- ttnn/cpp/ttnn/operations/point_to_point/device/kernels` that a commit titled *"[Cleanup] point_to_point: migrate kernels to the Device 2.0 data movement API"* is present. If it is missing or differs, stop and ask for a re-audit.

**Gates cleared:** Device 2.0 ✓ (with #68509) · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `b55b67dc383 2026-12-04 docs(metal_2.0): Case 2 raw-pointer gates route to the ops team` *(carry this line into the port report's Provenance section)*

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`, and `ccl_port.md` for the fabric and `GlobalSemaphore` parts). Carry them forward:

- **Current concept:** `WorkloadDescriptor` — `PointToPointOp::SendReceive::create_workload_descriptor` (`device/host/point_to_point_device_op.cpp:210`).
- **Op-owned tensors:** none.
- **Target concept:** `MeshWorkloadSpecFactoryConcept`. No `override_runtime_arguments`.
  - **Ported-from entry point:** `create_workload_descriptor` (`point_to_point_device_op.cpp:210`) → `create_mesh_workload_artifacts`.
  - **One `programs` entry per legacy entry**, each with `range = MeshCoordinateRange(coord)`:
    - **Cross-device path:** `send_coord` → the send program (`send_program_factory.cpp`), `receive_coord` → the receive program (`receive_program_factory.cpp`). The two programs differ in kernels (MPMD).
    - **Same-device path** (`send_coord == receive_coord`, `:219-232`): one entry on that coord from `local_copy_program_factory.cpp`. No fabric, no semaphore.
  - **Op-allocated `GlobalSemaphore`:** `create_global_semaphore(mesh_device, available_cores, 0)` (`:243`) and the `Synchronize(*mesh_device, std::nullopt, {})` after it stay exactly as written. The semaphore moves from `workload_descriptor.semaphores` (`:258`) to `MeshWorkloadArtifacts::global_semaphores`. Take the reference only after the vector is filled.
  - Keep the builder functions as the per-program construction units. Their signatures change from returning `ProgramDescriptor` to building that coordinate's spec and run args.
- **Gate-cleared, confirmed absent:** a `TensorParameter relaxation` that is neither `none` nor an analysis pointer · `get_dynamic_runtime_args`.
- **Custom hash:** none. The hand-written `attribute_values()` (`point_to_point_device_op.hpp:29-30`) and the custom `extract_tensor_buffers_t` specialization (`point_to_point_device_op.hpp:149-156`) stay untouched.
- **Pybind `create_descriptor`:** none (`p2p_compute_intermediate_tensor_spec` is a spec helper, not a factory binding; leave it).

## Construct — to do

**Tensor bindings** (per binding; legacy delivery is a `Buffer*` RTA in every case):

- `input` (`tensor_args.input_tensor`) — **Case 1** → `TensorParameter` / `TensorBinding`; kernel `reader_unary_interleaved_start_id_gen.cpp` uses `TensorAccessor(tensor::<name>)` instead of RTA 0 + `TensorAccessorArgs<0>` (`:26`). Bound in the send and local-copy programs.
- `intermediate` (`tensor_return_value[0]`) — **Case 1**. In `writer_send.cpp` (`:58`) it replaces RTA 0 + `TensorAccessorArgs<4>`; in `reader_receive.cpp` (`:69`) it replaces RTA 3 + `TensorAccessorArgs<4>`. Bound in the send and receive programs. It is a `UINT8` ROW_MAJOR tensor with one packet per page (#68281), so the default page size is right.
- `output` (`tensor_return_value[1]`) — **Case 1**; kernel `writer_unary_interleaved_start_id_gen.cpp` (`:24`) replaces RTA 0 + `TensorAccessorArgs<1>`. Bound in the receive and local-copy programs.

**TensorParameter relaxation:** `none`.

**TensorAccessor 3rd arg:** drop the redundant page-size arg (Class 2) at `reader_unary_interleaved_start_id_gen.cpp:26` and `writer_unary_interleaved_start_id_gen.cpp:24`, together with its RTA 3 (`page_bytes`) and the host pushes that feed it (`send_program_factory.cpp:148`, `receive_program_factory.cpp:183`, `local_copy_program_factory.cpp:99,106`). **Do not** set `dynamic_tensor_shape`. The kernels' transfer size `s.get_aligned_page_size()` then comes from the binding, and the value is the same.

**CB endpoints:**

| Program | CB → DFB | Disposition |
|---|---|---|
| send | `c_0` input pages | **1P+1C** — `reader_unary` PRODUCER, `writer_send` CONSUMER |
| send | `c_1` packet header | **self-loop** on `writer_send` |
| send | `c_2` packet scratch | **self-loop** on `writer_send` |
| receive | `c_0` packet header | **self-loop** on `reader_receive` |
| receive | `c_1` packet scratch | **self-loop** on `reader_receive` |
| receive | `c_2` output pages | **1P+1C** — `reader_receive` PRODUCER, `writer_unary` CONSUMER |
| local copy | `c_0` pages | **1P+1C** — `reader_unary` PRODUCER, `writer_unary` CONSUMER |

No dead CBs, no multi-binding. The four self-loops are data-movement self-loops: legal on Gen1, Quasar debt for later.

**Fabric connections** (per `ccl_port.md` → *One sender, or a FabricConnectionManager*):

- In both the send and receive programs, the fabric kernel opens **exactly one side** on one worker core, link 0. Legacy pushes the forward flag, the forward args if forward, a backward flag, then the backward args if backward (`send_program_factory.cpp:166-176`, `receive_program_factory.cpp:153-163`).
- In the port, declare one one-target `FabricConnectionsSpec` named `forward` or `backward`, only for the side that exists, with `links = {worker_core: 0}`. Bind it on `writer_send` / `reader_receive`.
- **Target:** `fabric_target(*mesh_device, this_fabric_id, next_fabric_id)` from `ccl_port.md`, in `CMAKE_UNIQUE_NAMESPACE`. `next_fabric_id` comes from `detail::fabric_1d_routing` as today.
- **Kernel:** `FabricConnectionManager::build_from_args<…>(conn_arg_idx)` (`writer_send.cpp:46`, `reader_receive.cpp:44`) becomes `build_from_optional_bindings<…>(fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">())`. `conn_arg_idx` and the connection words drop.

**GlobalSemaphore** (per `ccl_port.md` → *Op-allocated* and *Kernel side*):
- **Host:** one `GlobalSemaphoreParameter`, named for its role (e.g. `handshake`), declared in the send and receive programs. Bind it on `writer_send` and `reader_receive`, with `std::cref(sem)` in each program's run params.
- **Kernel:** `GlobalSemaphore(global_sem::<name>).address()` replaces RTA 8 in `writer_send` (`:33`) and RTA 7 in `reader_receive` (`:32`). Keep the legacy variable names. Every downstream use stays unchanged: `noc_semaphore_wait/set`, `get_noc_addr(...)` and the packet headers.

**Named args** — every remaining RTA/CTA is a distinct field read once at a constant index → named:
- the page range and counts;
- `packet_size_bytes` / `payload_size_bytes`;
- `page_size_bytes`, `page_segments`;
- `num_hops`;
- the direction flag (below);
- the CB-index CTAs → `dfb::` bindings;
- `alignment`.

## Watch for

- **CB endpoints (multi-binding):** none.
- **Cross-op / shared kernels:** all four kernels are op-owned and bound by no other op's factory. No `_metal2` fork exists. But `tests/ttnn/unit_tests/operations/debug/test_generic_op.py:287,295,393,401` builds legacy positional programs from all four, and it runs in the T3K CCL CI leg (`tests/scripts/t3000/run_t3000_unit_tests.sh:230`).

  **Decided (invoker, 2026-12-04): fork — shared-kernel rung 2.** Do not convert in place.
  - **Create the forks.** Make `reader_unary_interleaved_start_id_gen_metal2.cpp`, `writer_unary_interleaved_start_id_gen_metal2.cpp`, `writer_send_metal2.cpp` and `reader_receive_metal2.cpp` beside the originals in `device/kernels/dataflow/`, convert the copies, and point all three builders' `KernelSpec` sources at them.
  - **Leave the originals unchanged** except for the rung-2 pointer comment at the top of each (`port_patterns.md` → *Caution: Porting a shared kernel*). They keep serving `test_generic_op.py`.
  - **Leave `device/kernels/common.hpp` unforked.** It doesn't change, and `ccl/reduce_to_root` includes it.
  - **Name the bindings for the kernel's role, not for this op** (`tensor::src` / `tensor::dst` / `tensor::intermediate`, `dfb::in` / `dfb::out`, …), so a later consumer can reuse them.
  - **Sunset list** (record it in the port report; it is not authorization to change the test): the legacy copies can go once `test_generic_op.py::test_point_to_point` stops binding them. That needs Python `advanced_options` support (fabric connections), or a C++ rewrite of the test.

  `device/kernels/common.hpp` is included by `ccl/reduce_to_root`. Don't change it; the port doesn't need to.
- **Indexed-collection args:** none.
- **Arg 9 is read twice.** `dst_is_forward` (`writer_send.cpp:34`) and `sender_is_forward` (`reader_receive.cpp:34`) are read at index 9, which is also where `build_from_args` starts: the forward present-flag doubles as the direction flag. After the connection words drop, keep it as a **named** RTA, with the same value the host pushes today (`dst_is_forward` / `sender_is_forward`), because `connection_direction_collection(...)` (`writer_send.cpp:79`, `reader_receive.cpp:61`) uses it. Don't derive it from which token is present.
- **The kernels are already on Device 2.0** (#68509), so the port is a binding-layer change, not an idiom rewrite. Keep the `// Device 2.0 migration: legacy primitive retained` lines and their calls as they are; they are not Metal 2.0 port work.
- **`CircularBuffer` → `DataflowBuffer`** is the whitelisted swap for the CB objects (`writer_send.cpp:39-41`, `reader_receive.cpp:40-42`, `reader_unary_…:29`, `writer_unary_…:27`). The packet read in `reader_receive` (`noc.async_read(packet_buffer, packet_cb, …)`, `:89`) keeps its shape with a DFB destination.
- **The op is 1D-fabric only** (hop-count packet routing; every test uses `FABRIC_1D`). No `#if defined(FABRIC_2D)` code is reached, so the `FABRIC_2D` define rule in `ccl_port.md` doesn't bite.
- **Smallest mesh:**
  - Cross-device: ≥2 devices on `FABRIC_1D`. `tests/ttnn/unit_tests/base_functionality/test_copy_point_to_point.py` runs on (1,2) (N300). The full `tests/nightly/t3000/ccl/test_point_to_point.py` needs (2,4) (T3K); run it, since its broader CI entry is commented out.
  - Same-device: `tests/ttnn/unit_tests/operations/point_to_point/test_point_to_point_same_device.py` on (1,1).
  - `test_generic_op.py::test_point_to_point` needs (2,4). With option (a) it keeps running unchanged against the legacy kernels; re-run it to confirm the fork left them untouched.
