# Port Report — ccl/broadcast (ported together with ccl/all_broadcast)

This report covers both ops: they were ported in one change because they are the only binders of the four
kernels in `ccl/broadcast/device/kernels/`. `ccl/all_broadcast/METAL2_PORT_REPORT.md` points here.

## Outcome

**PORTED** — both factories (`BroadcastProgramFactory`, `AllBroadcastProgramFactory`) and the four shared
kernels, converted together. Verified on a WH Galaxy (6U, 32 chips) with `validate_program_args = true` and
`TT_METAL_WATCHER=10`:

| file | mesh (`TT_MESH_GRAPH_DESC_PATH`) | result |
|---|---|---|
| `tests/nightly/t3000/ccl/test_broadcast_op.py` (1×8 tests) | 1×8 linear | 31 passed, 6 skipped |
| `tests/nightly/t3000/ccl/test_new_all_broadcast.py` (1×8 tests) | 1×8 linear | 34 passed, 6 skipped |
| `test_broadcast_op.py` (`*_2x4`, `test_broadcast_2d` incl. `FABRIC_2D`) | 2×4 | 5 passed, 1 skipped |
| `test_new_all_broadcast.py` (`*_2x4`) | 2×4 | 5 passed, 1 skipped |
| `test_broadcast_op.py` (`rejects` — #68119) | 1×4 linear | 2 passed |
| `test_new_all_broadcast.py` (`rejects` — #68119) | 1×4 linear | 2 passed |
| `tests/nightly/tg/ccl/test_all_broadcast.py` | 8×4 (system) | 5 passed, 1 skipped |
| `tests/ttnn/unit_tests/operations/ccl/test_ccl_l1_small_semaphores.py` | 8×4 (system) | **hangs — pre-existing**, see below |

Skips: every T3K skip is the test's own `bfloat8_b not supported for row-major`; the TG skip is
`test_all_broadcast_quad_host_mesh` (needs 128 devices).

**`test_ccl_l1_small_semaphores.py` hangs on this machine with or without the port.** With Watcher on, the
first case (`ccl_op=all_gather`, which does not use these kernels) and the `all_broadcast` cases all stop
with the same Watcher error: `Device 1 acteth … erisc using noc1 tried to unicast write 48 bytes … to Tensix
core 0-0 L1[addr=0x00000000]`, raised in `fabric_erisc_router.cpp`. The pre-port tree (stash, rebuild, same
command) fails both cases identically, so this is not a port regression. With Watcher **off**, the port's
`all_broadcast` case also hit the wrapper's 5 s dispatch timeout. That one is ambiguous: the test moves a 60 MB
tensor (`[1, 1, 32, 943717]`) over 32 chips, so it may be slow rather than hung. The rerun with a longer
`TT_METAL_OPERATION_TIMEOUT_SECONDS` could not be done: the hang-triage step itself hung, and after it was
stopped neither `tt-smi -r` nor two `tt-smi -glx_reset` attempts brought the Galaxy back (POST_RESET failed on
devices 2, 3, 9, 10, 11; `tt-smi -ls` shows no chips). The pre-port tree was not run with Watcher off either.

The test set was confirmed with the invoker: the two T3K nightly files, the TG file, and the L1_SMALL test.
Not runnable here: Blackhole `box` / `galaxy` / `exabox` tests (incl. `test_all_broadcast_2d_fabric.py`,
`test_broadcast_exabox.py`) and the `all_broadcast` sweep.

## Provenance

- **Recipe docs (this port):** `0a1f8cc2652 2026-12-03 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`
- **Audit docs (inherited):** `0a1f8cc2652 2026-12-03 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`
- **Code base:** branch `gchoudhary/ccl-broadcast-metal2-port` off `akertesz/op-porting-recipe` (`0a1f8cc2652`),
  which contains #68119 (`56da02703f9`, the brief's precondition). The invoker will rebase onto the final base.

## TTNN ProgramFactory

### Concept realized
`MeshWorkloadSpecFactoryConcept` for both ops, as the audit chose. `create_mesh_workload_artifacts` emits one
`PerCoordProgram` per `tensor_coords.coords()` entry with `range = MeshCoordinateRange(coord)` — the same
granularity as the legacy `WorkloadDescriptor::programs`. No override (none in legacy); the framework refreshes
tensor bindings per range on a cache hit. The two op-allocated `GlobalSemaphore`s are in
`MeshWorkloadArtifacts::global_semaphores`, allocated with the unchanged `create_global_semaphore` calls
(including `all_broadcast`'s `sem_buffer_type`) and followed by the unchanged `Synchronize`; references are taken
after both pushes. Index 0 (`init_barrier_semaphore`) → `barrier`, index 1 (`final_barrier_semaphore`) →
`out_ready`, the legacy mapping.

### Device-op-class edits
- Pybind entry points removed: none (neither op pybinds a factory entry point).
- Custom `compute_program_hash`: none. `broadcast`'s backdoor `attribute_values`
  (`device/broadcast_device_operation_types.hpp:53-58`) is untouched.
- The device-op classes are byte-identical; only the factory structs' method (in the `*_program_factory.hpp`
  headers) changed from `create_workload_descriptor` to `create_mesh_workload_artifacts`.

### Open items
- No relaxation candidates.

## Handoff points

none — no capitulation, no out-of-op call site needing a `sem::` / `tensor::` handle, no kernel-lib gap, no
removed pybind surface.

## Successes

- **`ccl_port.md` → *Op-allocated GlobalSemaphores*.** The "fill the vector before taking references" note
  applied directly (`broadcast_program_factory.cpp`, `create_mesh_workload_artifacts`); the legacy code took
  references only after both pushes, and the port keeps that order.
- **`ccl_port.md` → *Kernel side: the device object*.** Constructing `GlobalSemaphore(global_sem::…).address()`
  in place of the `get_arg_val` reads, keeping the variable names and every downstream `noc_semaphore_*` /
  packet-header use, made the writers' diff a pure argument swap.
- **`ccl_port.md` → *RoutingPlaneConnectionManager*.** `open_connections(mgr, n, idx)` →
  `open_connections(mgr, fabric::routes)` was exact; `num_connections` stayed a named RTA as the brief said
  (it also sizes `PacketHeaderPool::allocate_header_n`). The `FABRIC_2D` 2×4 test passed, confirming the
  binding's define matches legacy.
- **Recipe → *Locate and confirm the op's tests* / CCL hardware note, and the brief's Galaxy note.** One
  descriptor per mesh shape on a Galaxy worked first time.
- **Recipe → *A skip is not a pass* / baseline.** The L1_SMALL hang would have read as a port regression without
  the pre-port rerun; it is not one.
- **Headers first.** There is no non-quasar ttnn precedent for `FabricConnectionsSpec` or
  `GlobalSemaphoreParameter`; `fabric_connections_spec.hpp`, `global_semaphore_parameter.hpp` and
  `metal_v2_artifacts.hpp` were enough to write both factories, which built with zero errors on the first try.

## Friction

### Gaps
- **`ccl_port.md`'s `fabric_target` returns one target; an RPCM spec needs several.** The RPCM section says
  "targets are the legacy `dst_nodes` in the same order, resolved per above", but the helper above returns a
  whole `FabricTargets` variant for one peer. The port wrote `fabric_targets(mesh_device, self, peers)`,
  which resolves each peer and returns one `Fabric1DTargets` / `Fabric2DTargets` (`broadcast_program_factory.cpp`,
  `all_broadcast_program_factory.cpp`, inside `CMAKE_UNIQUE_NAMESPACE`). Suggest the doc show the multi-target
  form, since every RPCM port needs it.
- **Two ops in one unity build with the same helper.** Both factories carry an identical `fabric_targets` and
  identical spec-name constants. `CMAKE_UNIQUE_NAMESPACE` keeps them apart, but the duplication is the
  natural result of the recipe (no shared header is in scope). Fine for a port; a `ccl/` shared header for
  `fabric_targets` is a candidate follow-up once more CCL ops port.
- **Legacy RPCM resolves directions with `control_plane.get_forwarding_direction`, not the N/S/E/W/Z scan.**
  (Also noted by the audit.) Here both targets are immediate neighbours and every test passed, so they agree;
  `ccl_port.md` could say when they can differ.

### Confusion
- **Dead positional CTA under named args.** The recipe says "an argument the kernel reads but never uses ports
  like any other: name it"; the brief says the RM kernels' `row_size` "simply isn't declared by the kernel".
  The kernels never read index 2 at all, so the port does not emit it. Dropped at
  `broadcast_program_factory.cpp` (was `:79`, `:146`, `:168`) and `all_broadcast_program_factory.cpp`
  (was `:81`, `:146`, `:168`); zero functional change. One sentence in the recipe distinguishing "read but
  unused" from "never read" would settle it.
- **Kernel variants with different arg names.** The tile kernels read `tile_id_start` / `tile_id_end`, the RM
  kernels `row_id_start` / `row_id_end`. Rule 4 says name args after the kernel's variables, so the factory
  chooses the two RTA names by `tilized`. Works, but a reviewer may ask why the names are not unified; unifying
  would be a kernel rename beyond the port.
- **Test IDs carry no mesh shape.** Splitting runs per `TT_MESH_GRAPH_DESC_PATH` needed a function → shape map
  from the `parametrize` decorators.

## Open items for downstream

- **Shared kernel touches.**
  - (a) `ttnn/cpp/ttnn/operations/ccl/broadcast/device/kernels/broadcast_{tile,rm}_{reader,writer}.cpp`.
  - (b) **Rung 3 — in-place modification**, authorized by the invoker assigning both binders. Bundled set:
    `ccl/broadcast`, `ccl/all_broadcast` (census: the only two binders; `experimental/ccl/all_gather_async`
    binds its own copies at a different path, and `models/experimental/diffusion_gemma/tt/denoise_forward.py`
    only names the writer in a comment).
  - (c) Remaining unmigrated consumers: none.
  - Binding vocabulary for any future consumer: `tensor::src` (readers), `tensor::dst` (writers), `dfb::in0`,
    `global_sem::out_ready`, `global_sem::barrier`, `fabric::routes`; CTAs/RTAs named after the kernels'
    variables (see `METAL2_PORT_PLAN.md`).
- **Bugs and anomalies preserved as-is** (all from the audit, unchanged by the port):
  - RM work split mixes rows and pages: `base_pages_per_worker = num_rows / num_links` but
    `remainder = input_tensor_num_pages % num_links` (`broadcast_program_factory.cpp`, `all_broadcast_program_factory.cpp`,
    reader-RTA block). Wrong for width/block-sharded RM with `num_links > 1`.
  - `broadcast_rm_writer.cpp` calls `dfb0.get_read_ptr()` before `dfb0.wait_front()`. Harmless on Gen1.
  - Non-sender `broadcast` coordinates get reader RTAs and the `in0` DFB that their kernels never use at run
    time (kept: legacy allocates them).
  - `BroadcastParams::attributes()` omits `sub_device_id` while `attribute_values()` includes it.
  - `all_broadcast` doesn't force a 2-device `Ring` to `Linear`; legacy RPCM fatals on it, and the port's
    exclusive-link check will reject it too.
- **Follow-up cleanups (not port work):**
  - Per-node RTAs that are the same on every node (`out_ready_sem_noc0_x/y`, `out_ready_sem_wait_value`,
    `num_connections`) are CRTA candidates.
  - The factories still read through `ttnn::Tensor` (`padded_shape()`, `mesh_buffer()`, …) instead of the
    extracted `MeshTensor`.
  - Includes inherited from the legacy factories and unused before the port (`ccl_command_stream_builders.hpp`,
    `command_backend_runtime_args_overrider.hpp`, `ccl_types_args_emitters.hpp`, `command_lowering.hpp`) were
    left in place.
  - `using address_t` in the tile kernels is now unused.
- **Test coverage:**
  - `test_ccl_l1_small_semaphores.py` hangs on a WH Galaxy 8×4 with Watcher on, before and after the port
    (fabric router write to L1 address 0 on device 1). Worth an issue for the CCL / fabric owners; not filed
    from this port.
  - Owed: rerun `test_ccl_l1_small_semaphores.py -k all_broadcast` with Watcher off and a dispatch timeout
    well above 5 s, on the port and on the pre-port tree, once the Galaxy is recovered.
  - Blackhole and multi-host tests were not run.
