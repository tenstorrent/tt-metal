# Port Report — point_to_point

## Outcome

**PORTED** — `PointToPointOp::SendReceive` (the op's only factory, with its three program builders: send, receive,
local copy) is on `MeshWorkloadSpecFactoryConcept`. All tests in the confirmed set pass on Wormhole (Galaxy, 32
chips), with Watcher on and `validate_program_args` on, same counts as the pre-port baseline:

| test | mesh | baseline | port |
|---|---|---|---|
| `tests/ttnn/unit_tests/operations/point_to_point/test_point_to_point_same_device.py` | (1,1) | 8/8 (9/9 on the #68768 base) | 9/9 |
| `tests/ttnn/unit_tests/base_functionality/test_copy_point_to_point.py` | (1,2) | 3/3 | 3/3 |
| `tests/nightly/t3000/ccl/test_point_to_point.py` | (2,4) | 88/88 | 88/88 |
| `tests/ttnn/unit_tests/operations/debug/test_generic_op.py::test_point_to_point` (legacy kernels) | (2,4) | 1/1 | 1/1 |
| `tests/ttnn/unit_tests/operations/point_to_point/test_moe_p2p.py` | (4,8) | 4/4 | 4/4 |

No skips in any run. The kernel cache shows all four `_metal2` kernels JIT-compiled after the port build.

Test set: the files the brief's *Smallest mesh* section names, plus `test_moe_p2p.py` found by
`find tests -iname '*point_to_point*' -o -iname '*p2p*'`. Not run: `tests/sweep_framework/sweeps/ccl/generality/
point_to_point.py` (sweep), `tests/ttnn/unit_tests/gtests/test_generic_op.cpp` (includes the device-op header only;
it builds), docs-example and emulator tests.

Extra coverage (temporary probe, not committed): ROW_MAJOR bf16 DRAM tensors with rows of 16/32/48/80 B on the
same-device and cross-device paths, 64 rows and 8192 rows. Port passes everything legacy passes. On the original base
both failed one case (Finding 1); that bug is fixed by #68768, which the port is now rebased on. On the rebased
port the full probe passes 20/20, including the 8192-row same-device cases.

The clang-format hook reflowed one line (`point_to_point_device_op.cpp`, the `global_semaphores.push_back` call)
before the first commit; pure reformat. The rebased branch was rebuilt and re-tested in full (table above).

## Provenance

- Recipe docs (this port): `d63c9201be4 2026-12-07 docs(metal_2.0): Case 2 raw-pointer gates route to the ops team`
- Audit docs (inherited): `b55b67dc383 2026-12-04 docs(metal_2.0): Case 2 raw-pointer gates route to the ops team`
  (same subject; the doc branch was rebased between the audit and the port.)
- Base: `origin/main` at `97eaa2eb5da`, which includes the Device 2.0 kernel migration (#68509, `d6031b5c782`) and
  the local-copy DFB slot fix (#68768). Tested on a pre-merge stack of the same two changes; the op and test
  directories are byte-identical to the tested tree.
- Rebase onto #68768: git merged the port's rewrite of `local_copy_program_factory.cpp` with the fix without a
  conflict, so the DFB `entry_size` picked up the padded slot size. The merge brought the fix's `cb_slot_alignment`
  name back; renamed to `dfb_slot_alignment` to match the send/receive builders.

## TTNN ProgramFactory

### Concept realized

`MeshWorkloadSpecFactoryConcept`, as the audit chose. `SendReceive::create_workload_descriptor` became
`SendReceive::create_mesh_workload_artifacts` with the same parameters; `program_factory_t` is unchanged.
`create_mesh_workload_artifacts` emits one `programs` entry per ported-from program over the same ranges:
`{send_coord: send, receive_coord: receive}` on the cross-device path, `{coord: local copy}` on the same-device path.
The three builders keep their role and now return `ttnn::device_operation::ProgramArtifacts` (spec + run args).

The op-allocated `GlobalSemaphore` goes straight into `MeshWorkloadArtifacts::global_semaphores`; the allocation call
and `Synchronize` are unchanged, and the reference is taken after the vector is complete. No override: on a cache hit
the framework refreshes the io tensor bindings and the parked semaphore keeps its address, which matches the legacy
`WorkloadDescriptor` path.

### Device-op-class edits

- Pybind entry points removed: none.
- Custom `compute_program_hash`: none. The backdoor `attribute_values()` (`point_to_point_device_op.hpp:28-29`) and
  the custom `extract_tensor_buffers_t` specialization (`:148-155`) are untouched. The Metal 2.0 adapter enumerates
  tensors with `collect_mesh_tensors` and no longer calls the specialization; it is dead for this op after the port
  (see Open items).
- Header edits are limited to the factory: `SendReceive`'s method, the three builder declarations, and the includes
  (`workload/legacy/*` → `ttnn/metal_v2_artifacts.hpp`).

### Open items

- Relaxation candidates: none worth recording; strict matching kept on all five `TensorParameter`s.
- No friction with the concept fit.

## Handoff points

none — no capitulation, no boundary-rule violation, no kernel-lib gap. `device/kernels/common.hpp` and every
out-of-op helper (`tt_memmove`, `perform_payload_send`, fabric APIs) are called unchanged; only a plain `uint32_t`
semaphore address crosses into them.

## Findings

1. **Fixed upstream, before the port: #68767 / #68768.** Found during the port, preserved by it on the original base,
   then fixed separately and the port rebased on the fix. Original write-up:
   **Same-device copy hangs for DRAM ROW_MAJOR rows that are not DRAM-aligned, once a core gets ≥2 pages.**
   `local_copy_program_factory.cpp` pads the DFB slot only to the L1 alignment (`round_up(page, l1_alignment)`), so
   the second slot sits at a 16 B offset. A DRAM read into it violates the NoC alignment rule on WH (DRAM 32 B).
   Repro: `ttnn.point_to_point(t, c, c)` on a (1,1) mesh, `t` = bf16 ROW_MAJOR DRAM `(1,1,8192,8)` (16 B rows).
   Legacy: Watcher `NCRISC … unicast read 16 bytes to local L1[0x019e90] from DRAM … (invalid address alignment in
   NOC transaction)`, device hang. Port: identical, 32 bytes. Without Watcher this is likely silent corruption. Small
   tensors hide it (one page per core). The send/receive builders already pad to `max(l1, dram)` (#68281); the fix is
   the same one line in the local-copy builder. Same-device tests used TILE only, so CI missed it; #68768 adds one
   ROW_MAJOR case (`test_point_to_point_same_device_row_major_unaligned_row`) that fails on unfixed main without
   Watcher (wrong data).
2. **The brief's "the value is the same" for the 3rd-arg drop holds only for DRAM-aligned pages.** The binding's
   aligned page size is `align(page, buffer alignment)` (`tt_metal/impl/metal2_host_api/program_spec/construction/
   resource/tensor.cpp:114-117`); legacy passed the raw page. The unary kernels use `get_aligned_page_size()` as the
   NoC transfer size, so for a 16 B or 48 B row on WH DRAM each read/write moves 32 B / 64 B instead. On send/receive
   the DFB slots are `max(l1, dram)`-padded and the output page slot is aligned, so the extra bytes land in padding —
   verified on hardware, output identical. After #68768 the same holds on local copy. Not a
   regression on any input legacy handles, but the audit's Class 2 reasoning ("interleaved realigns, so any
   correct-magnitude value is inert") covers addressing, not transfer size. Recipe/audit owners: worth a line.
3. **Dead hash comment** (from the audit, still true): `_input_tensor_spec` (`point_to_point_device_op.hpp:26`) says
   "to hash on tensor spec" but `attribute_values()` leaves it out.

## Successes

- **CCL port guide, *One sender, or a FabricConnectionManager* and *Op-allocated GlobalSemaphores*** mapped this op
  one-to-one: a one-target spec per side, `build_from_optional_bindings`, `global_semaphores` before the reference.
  Worked first build, first run, on a 2×4 ring/line mix of coordinates (88 T3K cases).
- **Brief's "Arg 9 is read twice" heads-up** stopped me deriving the direction flag from which token is present;
  `dst_is_forward` / `sender_is_forward` stay named RTAs (`writer_send_metal2.cpp:31`, `reader_receive_metal2.cpp:31`).
- **Self-audit denominator rule** caught a vacuous pass: `ls` is a colorized alias here, so the first sweep scanned 9
  ANSI-escaped, non-existent paths and every "expect zero" check passed. Re-ran with `find` (9 files).
- **TT_FATAL census**: no guard lost; the only additions are the two `fabric_target` `TT_THROW`s, which reproduce
  legacy `append_fabric_connection_rt_args`'s failure (`send_program_factory.cpp`, `receive_program_factory.cpp`).
- **Self-loop pattern** for the four packet-header / packet-scratch DFBs: census re-derived, one toucher each, matches
  the brief.

## Friction

- **Gap — 3rd-arg drop vs transfer size** (Finding 2). The recipe says the audit cleared every 3rd-arg site and not to
  re-check; the brief said the value is the same. Checking it took a hardware probe and an extra legacy build. A
  sentence in the audit's 3rd-argument section ("if the kernel uses `get_aligned_page_size()` as a transfer size,
  confirm the L1 destination slot holds the aligned size") would have settled it statically.
- **Gap — no in-tree fabric/GlobalSemaphore precedent.** Nothing outside the quasar copies uses
  `FabricConnectionsSpec` or `GlobalSemaphoreParameter` yet, so `ccl_port.md` and the headers were the only reference.
  They were sufficient.
- **Confusion — `fabric_target` per factory file.** `ccl_port.md` says to put it in "the factory file". This op's
  factory spans two builder files that both need it, so it is defined twice (identical, in each file's
  `CMAKE_UNIQUE_NAMESPACE`). Hoisting it into a shared op header would be cleaner but is a new file the recipe does not
  describe.
- **Confusion — precondition on an unmerged PR.** The brief says to stop unless #68509 is merged. It isn't; its commit
  was on the invoker's branch, so I stacked on it and recorded the dependency.
- **Tooling — `scripts/run_safe_pytest.sh` adds `-x`.** Use `--run-all` for full counts.
- **Tooling — recovery after a hang on the Galaxy.** After the wrapper's automatic reset, fabric setup failed
  (`topology_mapper.cpp:619 … intra-mesh mapping failed`) until a second `tt-smi -r`.
- **Probe mistake (mine).** The Python binding is `ttnn.point_to_point(input, sender_coord, receiver_coord)`; the C++
  prim takes receiver first. I swapped them in the first probe and briefly misread legacy as broken.

## Open items for downstream

- **Shared kernel touches** (all in `ttnn/cpp/ttnn/operations/point_to_point/device/kernels/dataflow/`, rung 2,
  created the fork, pointer comment added to each original):
  - `reader_unary_interleaved_start_id_gen.cpp` → `reader_unary_interleaved_start_id_gen_metal2.cpp`
    (bindings: `tensor::src`, `dfb::in0`; RTAs `num_tiles`, `start_id`).
  - `writer_unary_interleaved_start_id_gen.cpp` → `writer_unary_interleaved_start_id_gen_metal2.cpp`
    (`tensor::dst`, `dfb::out`; RTAs `num_tiles`, `start_id`).
  - `writer_send.cpp` → `writer_send_metal2.cpp` (`tensor::intermediate`, `dfb::sender|packet_header|packet`,
    `global_sem::receive_semaphore`, `fabric::forward|backward`; CTA `alignment`; 8 named RTAs).
  - `reader_receive.cpp` → `reader_receive_metal2.cpp` (`tensor::intermediate`, `dfb::packet_header|packet|receiver`,
    `global_sem::sender_semaphore`, `fabric::forward|backward`; CTA `alignment`; 8 named RTAs).
  - Remaining unmigrated consumer of all four originals: `tests/ttnn/unit_tests/operations/debug/test_generic_op.py::
    test_point_to_point` (no op directory). **Sunset:** the originals can go once that test stops binding them, which
    needs Python `advanced_options` (fabric connections) support or a C++ rewrite of the test.
  - `device/kernels/common.hpp` not forked or changed (still included by `ccl/reduce_to_root`).
- **Dead specialization.** `extract_tensor_buffers_t<PointToPointOp::tensor_args_t>`
  (`point_to_point_device_op.hpp:135-157`) existed for the descriptor adapter's buffer walk; nothing calls it for this
  op now. Op owner can delete it in a follow-up.
- **Cleanup for a later pass:** the factories still read `ttnn::Tensor` (`dtype()`, `tensor_spec()`, `device()`)
  where a `MeshTensor` would do; the per-core loops could be written name-first.
- **Test coverage:** #68768 adds one same-device ROW_MAJOR case with several pages per core. This port was verified
  on Wormhole only; BH (64 B DRAM alignment) runs in CI (sanity BH p100) but not on this bench.
