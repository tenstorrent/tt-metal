# Port Plan — point_to_point

Port plan for `ttnn/cpp/ttnn/operations/point_to_point`, ported from the `WorkloadDescriptor` API to Metal 2.0
(`MeshWorkloadSpecFactoryConcept`). Written during the inventory and planning steps; committed alongside the port for
review.

Line numbers refer to the original pre-port tree (`d08bd1d74da`, the Device 2.0 kernel commit of PR #68509, on top of
`17fa86228cd`). The port was later rebased onto #68768 (the local-copy DFB slot fix, on `db87c2a4063`); the only
inventory row that changes is the local-copy CB size, noted below.

## Legacy Inventory

### Legacy factory shape

- Concept: `WorkloadDescriptor` factory (`PointToPointOp::SendReceive::create_workload_descriptor`,
  `device/host/point_to_point_device_op.cpp:212`). The factory struct `SendReceive` is the one alternative of
  `program_factory_t` (`point_to_point_device_op.hpp:43-62`); it is not a direct-descriptor op.
- Variants: one factory, two runtime paths, three `ProgramDescriptor` builders:
  - **Cross-device** (`send_coord != receive_coord`): `send_program_factory` on `send_coord`, `receive_program_factory`
    on `receive_coord`, one op-allocated `GlobalSemaphore` parked in `WorkloadDescriptor::semaphores` (`:245-260`).
  - **Same-device** (`send_coord == receive_coord`): `local_copy_program_factory` on that coord (`:221-234`). No
    fabric, no semaphore.
- Custom `compute_program_hash`: none. Backdoor `attribute_values()` at `point_to_point_device_op.hpp:29-30` — left
  intact. The custom `extract_tensor_buffers_t` specialization (`point_to_point_device_op.hpp:149-156`) also stays; the
  Metal 2.0 adapter enumerates tensors with `collect_mesh_tensors` and does not call it.
- No `override_runtime_arguments`, no `get_dynamic_runtime_args`, no pybound `create_descriptor`.

### Program: send (`send_program_factory.cpp`)

#### Kernels

| unique_id | source | core_ranges | CTAs (positional) | RTAs (per core) | defines | opt_level | config |
|---|---|---|---|---|---|---|---|
| reader | `reader_unary_interleaved_start_id_gen.cpp` | `all_cores` (1 core) | `TensorAccessorArgs(input)` at 0 | 0 `input.buffer()` (Buffer*), 1 `increment`, 2 `page_idx_start`, 3 `input_page_size_bytes` | none | O2 (unset, DM) | `ReaderConfigDescriptor{}` |
| writer | `writer_send.cpp` | `all_cores` | 0 `sender_cb_id`=c_0, 1 `packet_header_cb_id`=c_1, 2 `packet_cb_id`=c_2, 3 `l1_alignment`, 4.. `TensorAccessorArgs(intermediate)` | 0 `intermediate.buffer()`, 1 `page_idx_start`, 2 `page_idx_end`, 3 `num_hops`, 4 `input_page_size_bytes`, 5 `packet_size_bytes`, 6 `num_pages_per_packet`, 7 `num_page_segments`, 8 `semaphore.address()`, 9 `dst_is_forward` (= forward present-flag), [fwd conn args], backward flag, [bwd conn args] | none | O2 (unset, DM) | `WriterConfigDescriptor{}` |

#### CBs

| index | total_size | core_ranges | data_format | page_size |
|---|---|---|---|---|
| c_0 | 2 × `round_up(input_page, max(l1, dram))` | `all_cores` | input dtype | `round_up(input_page, max(l1, dram))` |
| c_1 | 2 × 2 × `packet_header_size` | `all_cores` | RawUInt32 | `packet_header_size` |
| c_2 | `packet_size_bytes` | `all_cores` | input dtype | `packet_size_bytes` |

#### Semaphores, fabric

- Program semaphores: none.
- GlobalSemaphore: one, op-allocated (`create_global_semaphore(mesh_device, available_cores, 0)` + `Synchronize`,
  `point_to_point_device_op.cpp:243-247`), shared by the send and receive programs. `writer_send` reads its address at
  RTA 8 (`writer_send.cpp:33`).
- Fabric: `append_fabric_connection_rt_args(*mesh_device, this_fabric_id, next_fabric_id, link_idx=0, desc, c, …)`
  for exactly one side (forward if `dst_is_forward`, else backward), on the single worker core, link 0
  (`send_program_factory.cpp:172-180`). `next_fabric_id` from `detail::fabric_1d_routing`.

### Program: receive (`receive_program_factory.cpp`)

#### Kernels

| unique_id | source | core_ranges | CTAs (positional) | RTAs (per core) | defines | opt_level | config |
|---|---|---|---|---|---|---|---|
| reader | `reader_receive.cpp` | `all_cores` (1 core) | 0 `packet_header_cb_id`=c_0, 1 `packet_cb_id`=c_1, 2 `receiver_cb_id`=c_2, 3 `l1_alignment`, 4.. `TensorAccessorArgs(intermediate)` | 0 `page_idx_start`, 1 `page_idx_end`, 2 `num_pages_per_packet`, 3 `intermediate.buffer()`, 4 `packet_size_bytes`, 5 `output_page_size_bytes`, 6 `num_page_segments`, 7 `semaphore.address()`, 8 `num_hops`, 9 `sender_is_forward` (= forward present-flag), [fwd conn args], backward flag, [bwd conn args] | none | O2 | `ReaderConfigDescriptor{}` |
| writer | `writer_unary_interleaved_start_id_gen.cpp` | `all_cores` | 0 `receiver_cb_id`=c_2, 1.. `TensorAccessorArgs(output)` | 0 `output.buffer()`, 1 `increment`, 2 `page_idx_start`, 3 `output_page_size_bytes` | none | O2 | `WriterConfigDescriptor{}` |

#### CBs

| index | total_size | core_ranges | data_format | page_size |
|---|---|---|---|---|
| c_0 | 2 × 2 × `packet_header_size` | `all_cores` | RawUInt32 | `packet_header_size` |
| c_1 | `packet_size_bytes` | `all_cores` | output dtype | `packet_size_bytes` |
| c_2 | 3 × `num_pages_per_packet` × `round_up(output_page, max(l1, dram))` | `all_cores` | output dtype | `round_up(output_page, max(l1, dram))` |

#### Semaphores, fabric

- GlobalSemaphore: the same one; `reader_receive` reads its address at RTA 7 (`reader_receive.cpp:32`).
- Fabric: one side, link 0, single worker core (`receive_program_factory.cpp:159-167`).

### Program: local copy (`local_copy_program_factory.cpp`)

| unique_id | source | core_ranges | CTAs | RTAs (per core) | opt_level | config |
|---|---|---|---|---|---|---|
| reader | `reader_unary_interleaved_start_id_gen.cpp` | `all_cores` (worker grid split) | `TensorAccessorArgs(input)` | 0 `input.buffer()`, 1 `core_pages`, 2 `start_id`, 3 `page_size_bytes` | O2 | `ReaderConfigDescriptor{}` |
| writer | `writer_unary_interleaved_start_id_gen.cpp` | `all_cores` | 0 `cb_id`=c_0, 1.. `TensorAccessorArgs(output)` | 0 `output.buffer()`, 1 `core_pages`, 2 `start_id`, 3 `page_size_bytes` | O2 | `WriterConfigDescriptor{}` |

| CB | total_size | core_ranges | data_format | page_size |
|---|---|---|---|---|
| c_0 | 2 × `round_up(page, max(l1, dram))` | `all_cores` | input dtype | `round_up(page, max(l1, dram))` |

(Before #68768 the slot was `round_up(page, l1)`, which made the second slot misaligned for DRAM: #68767.)

No semaphores, no fabric.

### Tensor accessors

| host site | originating Tensor | RTA slot |
|---|---|---|
| `send_program_factory.cpp:95,148` | `input_tensor` | reader RTA 0 |
| `send_program_factory.cpp:111,184` | `tensor_return_value[0]` (intermediate) | writer_send RTA 0 |
| `receive_program_factory.cpp:99,173` | `tensor_return_value[0]` (intermediate) | reader_receive RTA 3 |
| `receive_program_factory.cpp:111,183` | `tensor_return_value[1]` (output) | writer_unary RTA 0 |
| `local_copy_program_factory.cpp:58,98` | `input_tensor` | reader RTA 0 |
| `local_copy_program_factory.cpp:69,105` | `tensor_return_value[1]` (output) | writer_unary RTA 0 |

### Work split

- send / receive: `split_work_to_cores({1, 1}, total_packets)` → one core (0,0) in `core_group_1`; page ranges per core
  from `num_packets_per_core_group_* × num_pages_per_packet`.
- local copy: `split_work_to_cores(compute_with_storage_grid_size(), num_pages)` → `core_group_1` /
  `core_group_2` with `num_pages_per_core_group_1/2`. Both groups run the same two kernels with the same CTAs; only
  RTAs differ per core. No per-group `KernelDescriptor`.

### Shared kernels

All four kernels live in `device/kernels/dataflow/` and are bound by no other op's factory (census:
`grep -rl <kernel-filename> ttnn/ tests/ models/` → only this op's three builders and
`tests/ttnn/unit_tests/operations/debug/test_generic_op.py`). Two kinds of sharing:

- **Intra-op**: `reader_unary_interleaved_start_id_gen.cpp` is bound by send + local copy;
  `writer_unary_interleaved_start_id_gen.cpp` by receive + local copy. All three builders belong to the one factory
  being ported, so they convert together.
- **Test binder**: `test_generic_op.py::test_point_to_point` builds legacy positional programs from all four.
  **Decided (invoker, 2026-12-04): rung 2 — fork.** No `_metal2` sibling exists (checked with `ls` beside the
  originals). Create `reader_unary_interleaved_start_id_gen_metal2.cpp`,
  `writer_unary_interleaved_start_id_gen_metal2.cpp`, `writer_send_metal2.cpp`, `reader_receive_metal2.cpp` beside the
  originals; originals get only the pointer comment. `device/kernels/common.hpp` (lent to `ccl/reduce_to_root`) is not
  forked or changed.

### Flags

- None beyond the brief. No unreferenced kernel files. No GlobalCircularBuffer, no non-zero `address_offset`, no mux.

## TTNN ProgramFactory

- **Concept (inherited from audit)**: `MeshWorkloadSpecFactoryConcept`.
- **Custom `compute_program_hash`**: none; backdoor `attribute_values()` at `point_to_point_device_op.hpp:29-30` —
  leave intact.
- **Implementation notes**:
  - `SendReceive` keeps its name; `create_workload_descriptor` becomes `create_mesh_workload_artifacts` (same
    parameters). `program_factory_t` is unchanged.
  - The three builders stay the per-program construction units and return `ttnn::device_operation::ProgramArtifacts`
    (`spec` + `run_params`) instead of `ProgramDescriptor`. `create_mesh_workload_artifacts` wraps each into a
    `PerCoordProgram` with `range = MeshCoordinateRange(coord)`, one entry per legacy `programs` entry.
  - The semaphore is pushed into `MeshWorkloadArtifacts::global_semaphores` at allocation, followed by the unchanged
    `Synchronize`, then referenced as `artifacts.global_semaphores.back()`.
  - No override: the cache hit refreshes the io tensor bindings; the parked semaphore keeps its address.

## Planned Spec Shape

### Program: send (on `send_coord`)

- KernelSpecs:
  - `send_reader` ← `reader_unary_interleaved_start_id_gen_metal2.cpp`; `create_reader_datamovement_config()`;
    RTAs `num_tiles`, `start_id`; tensor `src` → `input`; DFB `in0` PRODUCER of `send_pages`.
  - `send_writer` ← `writer_send_metal2.cpp`; `create_writer_datamovement_config()`; CTA `alignment`; RTAs
    `page_idx_start`, `page_idx_end`, `dst_num_hops`, `page_size_bytes`, `payload_size_bytes`, `max_pages_per_packet`,
    `page_segments`, `dst_is_forward`; tensor `intermediate` → `intermediate`; DFBs `sender` CONSUMER of `send_pages`,
    `packet_header` PRODUCER+CONSUMER of `send_packet_header`, `packet` PRODUCER+CONSUMER of `send_packet`; global
    semaphore `receive_semaphore` → `handshake`; fabric binding `forward` or `backward`.
- DataflowBufferSpecs: `send_pages` (c_0), `send_packet_header` (c_1), `send_packet` (c_2), sizes/formats as legacy
  (`entry_size` = legacy page_size, `num_entries` = total_size / page_size, `data_format_metadata` = legacy format; no
  tile set).
- SemaphoreSpecs: none.
- TensorParameters: `input` (`input_tensor.tensor_spec()`), `intermediate` (`tensor_return_value[0].tensor_spec()`).
- GlobalSemaphoreParameters: `handshake`.
- Fabric: one `FabricConnectionsSpec` named `forward` if `dst_is_forward` else `backward`;
  `targets = fabric_target(*mesh_device, this_fabric_id, next_fabric_id)`; `links = {worker core: 0}`.
- WorkUnitSpecs: one, `{send_reader, send_writer}` on `all_cores`.

### Program: receive (on `receive_coord`)

- KernelSpecs:
  - `receive_reader` ← `reader_receive_metal2.cpp`; `create_reader_datamovement_config()`; CTA `alignment`; RTAs
    `page_idx_start`, `page_idx_end`, `max_pages_per_packet`, `packet_size_bytes`, `page_size_bytes`, `page_segments`,
    `sender_num_hops`, `sender_is_forward`; tensor `intermediate` → `intermediate`; DFBs `packet_header` P+C of
    `receive_packet_header`, `packet` P+C of `receive_packet`, `receiver` PRODUCER of `receive_pages`; global semaphore
    `sender_semaphore` → `handshake`; fabric binding `forward` or `backward`.
  - `receive_writer` ← `writer_unary_interleaved_start_id_gen_metal2.cpp`; `create_writer_datamovement_config()`;
    RTAs `num_tiles`, `start_id`; tensor `dst` → `output`; DFB `out` CONSUMER of `receive_pages`.
- DataflowBufferSpecs: `receive_packet_header` (c_0), `receive_packet` (c_1), `receive_pages` (c_2).
- TensorParameters: `intermediate` (`tensor_return_value[0]`), `output` (`tensor_return_value[1]`).
- GlobalSemaphoreParameters: `handshake`. Fabric: as send, from the receive side's routing.
- WorkUnitSpecs: one, `{receive_reader, receive_writer}` on `all_cores`.

### Program: local copy (on `send_coord == receive_coord`)

- KernelSpecs: `copy_reader` (reader_unary fork, `src` → `input`, DFB `in0` PRODUCER), `copy_writer` (writer_unary fork,
  `dst` → `output`, DFB `out` CONSUMER); RTAs `num_tiles`, `start_id`; reader / writer DM helper configs.
- DataflowBufferSpecs: `copy_pages` (c_0). TensorParameters: `input`, `output`.
- WorkUnitSpecs: one, `{copy_reader, copy_writer}` on `all_cores` (both core groups).

- Per-coordinate programs: cross-device path → `{send_coord: send}`, `{receive_coord: receive}`; same-device path →
  `{coord: local copy}`. Same ranges as the legacy `programs` entries (`point_to_point_device_op.cpp:230-232,
  267-273`).
- Op-owned tensors: none. Op-owned GlobalSemaphore: one → `MeshWorkloadArtifacts::global_semaphores`.

## Preserved Multiplicity

none — no work-split multiplicity in legacy (local copy's two core groups share one `KernelDescriptor` per kernel; only
RTAs vary per core).

## Dropped Plumbing

| legacy location | legacy form | Metal 2.0 replacement |
|---|---|---|
| send reader RTA 0 (`send_program_factory.cpp:148`); local-copy reader RTA 0 (`local_copy_program_factory.cpp:98`) | `input.buffer()` | `TensorBinding{input, "src"}` |
| writer_send RTA 0 (`send_program_factory.cpp:160,184`) | `intermediate.buffer()` | `TensorBinding{intermediate, "intermediate"}` |
| reader_receive RTA 3 (`receive_program_factory.cpp:151,173`) | `intermediate.buffer()` | `TensorBinding{intermediate, "intermediate"}` |
| receive writer RTA 0 (`receive_program_factory.cpp:183`); local-copy writer RTA 0 (`:105`) | `output.buffer()` | `TensorBinding{output, "dst"}` |
| reader_unary CTAs (`send_program_factory.cpp:95`, `local_copy_program_factory.cpp:58`) | `TensorAccessorArgs(input)` / `TensorAccessorArgs<0>()` | binding |
| writer_send CTAs 4.. (`send_program_factory.cpp:111`) | `TensorAccessorArgs(intermediate)` / `<4>` | binding |
| reader_receive CTAs 4.. (`receive_program_factory.cpp:99`) | `TensorAccessorArgs(intermediate)` / `<4>` | binding |
| writer_unary CTAs 1.. (`receive_program_factory.cpp:111`, `local_copy_program_factory.cpp:69`) | `TensorAccessorArgs(output)` / `<1>` | binding |
| reader_unary RTA 3 (`send_program_factory.cpp:151`, `local_copy_program_factory.cpp:101`) | `page_bytes` → accessor 3rd arg | dropped (Class 2, brief) |
| writer_unary RTA 3 (`receive_program_factory.cpp:186`, `local_copy_program_factory.cpp:108`) | `page_bytes` → accessor 3rd arg | dropped (Class 2, brief) |
| reader_unary hard-coded `cb_id_in0 = 0` | magic CB index | `DFBBinding{…, "in0", PRODUCER}` |
| writer_unary CTA 0 | `cb_id_out` | `DFBBinding{…, "out", CONSUMER}` |
| writer_send CTAs 0-2 | `sender_cb_id`, `packet_header_cb_id`, `packet_cb_id` | `dfb::sender` (CONSUMER), `dfb::packet_header` (self-loop), `dfb::packet` (self-loop) |
| reader_receive CTAs 0-2 | `packet_header_cb_id`, `packet_cb_id`, `receiver_cb_id` | `dfb::packet_header` (self-loop), `dfb::packet` (self-loop), `dfb::receiver` (PRODUCER) |
| writer_send RTA 8 (`send_program_factory.cpp:168`) | `semaphore.address()` | `GlobalSemaphoreBinding{handshake, "receive_semaphore"}` |
| reader_receive RTA 7 (`receive_program_factory.cpp:155`) | `semaphore.address()` | `GlobalSemaphoreBinding{handshake, "sender_semaphore"}` |
| writer_send / reader_receive RTAs 10.. | forward flag (shared with RTA 9), fwd conn words, backward flag, bwd conn words (`append_fabric_connection_rt_args`) | `FabricConnectionsSpec` `forward`/`backward` + `FabricConnectionBinding`; kernel `build_from_optional_bindings` |
| positional CTAs/RTAs that remain | `get_compile_time_arg_val(3)`, `get_arg_val<uint32_t>(N)` | named: `alignment`; `num_tiles`, `start_id`; `page_idx_start`, `page_idx_end`, `dst_num_hops`, `page_size_bytes`, `payload_size_bytes`, `max_pages_per_packet`, `page_segments`, `dst_is_forward`; `max_pages_per_packet`, `packet_size_bytes`, `sender_num_hops`, `sender_is_forward` |

RTA 9 (`dst_is_forward` / `sender_is_forward`) stays a named RTA with the same value; it is not derived from which
fabric token is present.

## Applied Patterns

- port_patterns.md → *Sync-free and single-ended CBs → self-loop DFB*:
  `send_packet_header`, `send_packet` on `send_writer`; `receive_packet_header`, `receive_packet` on `receive_reader`
  (DM self-loops, one toucher each — census re-derived: each is reserved/pushed by its one kernel only).
- port_patterns.md → *Two-toucher DFB → assign 1P+1C*:
  `send_pages`, `receive_pages`, `copy_pages` — one locked FIFO producer, one locked FIFO consumer each.
- port_patterns.md → *Caution: Porting a shared kernel*, rung 2 (create
  forks) for all four kernels.
- port_patterns.md → *Unity-build hygiene*: spec
  names prefixed per builder and wrapped, with `fabric_target`, in `namespace { namespace CMAKE_UNIQUE_NAMESPACE { … } }`
  (`ttnn_op_point_to_point` is not a unity target today, so this is defensive). `fabric_target` is defined in both the
  send and the receive builder file, as `ccl_port.md` prescribes per factory file.
- ccl_port.md: *Op-allocated GlobalSemaphores*, *Kernel side: the device object*, *One sender, or a
  FabricConnectionManager*, *Resolving a legacy peer to a target*.

## Deferred / Flagged

- **TensorAccessor 3rd-arg drop and the transfer size.** The unary kernels use `s.get_aligned_page_size()` as the
  NoC transfer size. Legacy fed it the raw `compute_page_size_bytes()`; the binding feeds
  `align(page, buffer alignment)` (`tt_metal/impl/metal2_host_api/program_spec/construction/resource/tensor.cpp:114-117`).
  They differ for a DRAM-interleaved ROW_MAJOR page that is a multiple of the L1 alignment (validate's requirement)
  but not of the DRAM alignment (WH 32 B, BH 64 B). For send/receive the CB slot is padded to `max(l1, dram)`, so the
  larger transfer fits. **Local copy** padded only to L1 on the original base; that was a pre-existing bug (#68767),
  fixed by #68768, after which local copy pads to `max(l1, dram)` like
  send/receive and the larger transfer fits there too. The brief calls the drop Class 2 and says the value is the
  same; that holds for every tiled page and every DRAM-aligned row. Verified on hardware (see report).
