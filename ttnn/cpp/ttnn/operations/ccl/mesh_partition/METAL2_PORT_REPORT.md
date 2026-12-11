# Port Report — mesh_partition

## Outcome

**PORTED** — `MeshPartitionDeviceOperation::MeshPartition` (the only factory) is on `MeshWorkloadSpecFactoryConcept`. Host-only change in `device/mesh_partition_device_operation.hpp` and `device/mesh_partition_program_factory.cpp`; no kernel changes. Tests pass on a 2x4 Blackhole mesh (8x P150b), before and after, with and without Watcher, with `validate_program_args` on.

## Provenance

- **Recipe docs (this port):** `9163e8e4100 2026-12-10 docs(metal_2.0): Case 2 raw-pointer gates route to the ops team`
- **Audit docs (inherited):** `9163e8e4100 2026-12-10 docs(metal_2.0): Case 2 raw-pointer gates route to the ops team`

## TTNN ProgramFactory

### Concept realized
`MeshWorkloadSpecFactoryConcept`, as the audit chose.
- `create_mesh_workload_artifacts` emits one `programs` entry per coordinate of `tensor_coords.coords()`, `range = MeshCoordinateRange(coord)`. That is the same set the legacy `create_at` synthesis built (`ttnn/api/ttnn/device_operation.hpp:137-141`). Not merged, no `uses_per_device_run_args`: on row-major last-dim splits coordinates differ in CTAs, DFB sizes and slice factory.
- Each entry's spec and run args are slice's `create_program_artifacts` output, unchanged. The hand-built `Program` + `set_program_run_args` are gone; the adapter does the same two steps.
- `override_runtime_arguments(attrs, tensor_args, ret, const MeshCoordinateRange&)` returns `tensor_args = {INPUT, OUTPUT}` and nothing else. These are exactly the bindings the legacy override refreshed, and every io-tensor `TensorParameter` slice declares on the reachable factories (Tile, Rm, RmSharded). No runtime args, as in legacy.
- Tensor identity: slice's run args reference `slice_tensor_args.input` (a `ttnn::Tensor` copy) and `tensor_return_value`. A copy shares the `TensorAttributes`, so `mesh_tensor()` is the same object and the adapter's identity match (`resolve_bindings`, which `TT_FATAL`s on an unowned tensor) resolves. Every test ran through it.

### Device-op-class edits
- Pybind entry points removed: none (`mesh_partition_nanobind.cpp` binds only the user-facing op).
- Custom `compute_program_hash`: none.
- The device-op class itself (`validate_*`, `compute_output_specs`, etc.) is untouched. Only the nested `MeshPartition` factory struct in the header changed, plus an `#include "ttnn/metal_v2_artifacts.hpp"` for `MeshWorkloadArtifacts`.

### Open items
- **Override validation mode (host-only difference).** Legacy called `update_tensor_args` with `ValidationMode::FULL` on the first coordinate's program and `SKIP` on the rest, on every hit, whatever TTNN's config said. The adapter now uses `program_args_validation_mode()` on every range: FULL on all 8 with `validate_program_args` on, SKIP on all by default. Production (default config) therefore skips the one-program validation legacy did; CI/legality runs validate all programs. No device-visible effect. This is framework plumbing, not something the port can mirror without re-adding a hand-written loop.
- Dropping the override would give the same cache-hit behaviour (the framework refreshes tensor bindings per range when there is no override, and that path additionally keys the cache on tensor-arg aliasing). Kept per the brief and `ttnn_factory.md` ("translate, don't delete").

## Handoff points

none.

## Successes

- **Brief → construct was mechanical.** The brief's Construct step (signature, loop shape, override set) matched what the adapter (`MeshWorkloadSpecFactoryAdapter`, `ttnn/api/ttnn/mesh_device_operation_adapter.hpp`) and the worked example (`experimental/paged_cache` `PagedUpdateCacheMeshWorkloadFactory`) expect. It built and passed on the first try.
- **Test gap called out by the audit was real and cheap to close.** The existing tests were TILE-only plus RM on dims 0/2. The new `test_mesh_partition_rm_last_dim` covers the case where coordinates differ in CTA (`begins_bytes`), `rm_in` entry size, and slice factory (aligned devices take `SliceRmShardedProgramFactory`, misaligned ones `SliceRmProgramFactory`, in the same workload). Merging or sharing specs across coordinates would break it.

## Friction

- **Gap — editing the factory while a build runs.** The recipe says host edits are safe during a *test* run ("Running builds and tests"). It does not warn that they are not safe during a *build*. I edited the header while the baseline build was running, then reverted it and re-ran the incremental build to make sure the baseline binary came from the unmodified source (ninja rebuilt the one affected ccl unity unit). Suggest one line next to the kernel-freeze note: host sources are frozen while a build is in flight.
- **Gap — Watcher and legality-check runs on a box that can't run a listed test.** `models/demos/deepseek_v3/tests/unit/test_mesh_partition.py` exits during collection on this host ("Could not determine device type ... Invalid system name: None"): its `requires_device` list has no Blackhole P150x8 name. This happens before and after the port, so it is an infrastructure limit, not a port result. The recipe's "a skip is not a pass" covers skips but not collection-time exits. Coverage of the same paths (TILE, dim 1, cluster_axis 1, trace) comes from the nightly file.
- **Confusion (minor) — census base.** The TT_FATAL census uses `git merge-base origin/main HEAD` as the pre-port revision. On a branch stacked on an unmerged docs branch, the merge-base is fine for this op (the docs branch does not touch it), but I compared against the branch's pre-port `HEAD` instead, which is the exact pre-port tree. Worth a note that "pre-port revision" is what matters, not specifically the merge-base.

## Open items for downstream

- **Shared kernel touches:** none modified, none forked. All 7 kernels (listed in `METAL2_PORT_PLAN.md`) are slice's Metal 2.0 kernels, reused as-is (rung: reuse in place, already Metal 2.0). mesh_partition depends on slice's host internals (`SliceDeviceOperation::validate_on_program_cache_miss`, `select_program_factory`, each factory's `create_program_artifacts`, `slice_metal2_names.hpp` `INPUT`/`OUTPUT`). A change to any of these breaks mesh_partition. Open PR #67757 (slice program reuse) touches that area.
- **Findings (not fixed, per scope discipline):**
  - `device/mesh_partition_device_operation.cpp:44-45`: `output_shape` and `output_padded_shape` both come from `output_spec.padded_shape()`, so the TILE padding check at `:65-71` never fires. Tracked in #64626; open PRs #65012 and #64785.
  - `device/mesh_partition_program_factory.cpp` keeps includes the old body needed (`tt-metalium/workload/legacy/host_api.hpp`, `mesh_workload.hpp`, `work_split.hpp`, `fabric.hpp`). Some are probably unused now; trimming them is cleanup for a later pass.
  - Slice artifacts' `op_owned_tensors` are dropped (`MeshWorkloadArtifacts` has no slot). Legacy also discarded them. None of the reachable slice factories produce any today; if one ever did, mesh_partition would need a different concept.
- **Test coverage:** added `test_mesh_partition_rm_last_dim` (24 cases: W-begin aligned/misaligned × interleaved/height-sharded × cluster_axis 0/1/None × trace on/off). Not covered: bfloat8_b / fp32 RM last-dim, DRAM-interleaved RM last-dim.
- **Doc suggestion:** `audit/metal2_audit.md`'s WRAP exception could cover "a `legacy (MeshWorkload)` shell whose per-coordinate programs already come from a Metal 2.0 factory". mesh_partition is that case (see the audit's Recipe notes). The port confirmed that no PD step was needed.

## Tests run

All on 8x Blackhole P150b, 2x4 mesh (auto-detected from `p150_x8_mesh_graph_descriptor`; no `TT_MESH_GRAPH_DESC_PATH` needed, no fabric), `TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'` (checked: `ttnn.CONFIG.validate_program_args` printed `True` in every run log), one file per `scripts/run_safe_pytest.sh --run-all` invocation.

| file | baseline | baseline + Watcher | after port | after port + Watcher |
|---|---|---|---|---|
| `tests/nightly/t3000/ccl/test_mesh_partition.py` (62 cases, incl. 24 new) | 62 passed | 62 passed | 62 passed | 62 passed |
| `tests/nightly/t3000/ccl/test_ccl_topology_labels.py -k mesh_partition` | 53 passed, 37 skipped | — | 53 passed, 37 skipped | — |
| `models/demos/deepseek_v3/tests/unit/test_mesh_partition.py` | exits at collection (no BH system name) | — | not run (same limit) | — |

Watcher: `TT_METAL_WATCHER=10`; no Watcher errors or asserts in either run. Results after the rebase onto `origin/main` are in the PR description.
