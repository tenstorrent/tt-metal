# Tier-1 per-op tests

One pytest file per ttnn op that the tier-1 CI model tests call, with one case per distinct kernel path
(program factory / code-path key), shrunk to shapes and grids small enough for Quasar (8x4 tt-sim grid,
2-node emulator). The tests are generated; the runtime that interprets them lives in `_lib/`.

```
tier1_ops/
  _inventory/          static analysis + dedupe + generator (inputs to the tests)
  _lib/graph_case.py   runtime: builds inputs, calls the op, checks outputs, goldens
  _lib/op_utils.py     torch <-> ttnn helpers, PCC / bit-exact assertions
  single_device/       generated test_<op>.py, every case on a (1, 1) mesh
  multi_device/        generated test_<op>.py, cases on the recorded mesh (CCLs, fused CCL ops)
```

## Pipeline

The JSON data (`manifest.json`, `extract/*.json`, `merged.json`, generator outputs) is too large to
commit and is kept outside the repo, in the same layout under `$TIER1_OPS_DATA/..` (default
`TIER1_OPS_DATA=~/tier1_ops_json/_inventory`). `merge.py` and `gen_tests.py` read and write it there; paths
below are relative to that data directory.

1. **Static analysis** of the tier-1 CI model tests: `_inventory/manifest.json` lists the model tests;
   `_inventory/tools/extract_generators/<cluster>/` turn each model's call sites into records
   (`_inventory/extract/<cluster>.json`, format in `_inventory/SCHEMA.md`).
2. **Dedupe + shrink by program factory**: `_inventory/kernel_keys/<family>.py` maps a record to the
   kernel key its op would dispatch (program factory, code path, dtypes, layouts, memory configs) and
   shrinks shapes / grids while keeping that key (`<family>.md` documents each family).
3. **Merge**: `_inventory/tools/merge.py` merges all clusters into `_inventory/merged.json` (one case per
   op x kernel key; `covers` keeps the models and call sites it stands for) and writes the coverage report
   `_inventory/TIER1_OPS.md`.
4. **Generate**: `_inventory/tools/gen_tests.py` writes `single_device/` and `multi_device/` test files from
   `merged.json`. Generated files hold data only (`_OP`, `CASES`) and call `graph_case.run_case`; do not
   edit them, regenerate.

```
python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
```

## Running

```
# the subset that fits the 2-node Quasar emulator (single device, small, 2x1 grid)
pytest models/experimental/ops/quasar/tests/tier1_ops/single_device -m emulator

# everything single-device (tt-sim / larger parts)
pytest models/experimental/ops/quasar/tests/tier1_ops/single_device

# multi-device cases (need a mesh of the recorded shape; others skip in the fixture)
pytest models/experimental/ops/quasar/tests/tier1_ops/multi_device
```

The `ttnn_mesh_device` fixture is the shared one in `models/experimental/ops/quasar/tests/conftest.py`.
Single-device cases always open a (1, 1) mesh (`mesh.model_mesh` in a case is provenance only).
Multi-device cases open the recorded mesh shape, with a ring fabric when the call uses `Topology.Ring`;
meshes the system cannot provide are skipped by the fixture.

## What a case checks

`graph_case.run_case` (details in its module docstring):

- materializes every input with random data of the recorded per-device shape / dtype / layout / memory
  config; index-like inputs (page tables, positions, embedding ids, gather / scatter indices, masks) get
  valid values; on multi-device cases every float tensor gets a distinct shard per device;
- builds runtime objects the record names by placeholder (global semaphores, sub-device ids, the mesh,
  topologies, core coordinates) and the required CCL arguments the record omits (`REQUIRED_ARGS`);
- compute kernel configs are rebuilt for the open device's arch from their fields
  (`ttnn.init_device_compute_kernel_config(mesh_device.arch(), ...)`), never from the recorded class;
- checks output count / shape / dtype / layout / memory layout / buffer type / finiteness per device,
  then the torch golden where one is unambiguous (bit-exact for data movement, else PCC), or a
  postcondition for side-effect ops (paged caches, copy, dram_prefetcher).

## Known failures

`_lib/known_failures.py` (hand-maintained, survives regeneration) marks cases on Quasar only, by op and case id, or `"*"` for a whole op:
non-strict `xfail` for paths Quasar does not support yet, `skip` for cases that hang, and `skip` under
`TT_METAL_SIMULATOR` for cases that abort the simulator process, listed by id or matched by rule (INT32 input to a unary, tilize, untilize, typecast or WH-transpose program). An XPASS means the entry can go. A case id hashes
its record, so an entry for a changed record stops matching.

## Environment knobs

| variable | effect |
|---|---|
| `TIER1_OPS_QUASAR_COPY=auto\|1\|0` | call the `ttnn.experimental.quasar` copy of an op: on Quasar only (default), always, never |
| `TIER1_OPS_NO_GOLDEN=1` | structural checks only |
| `TIER1_OPS_STRICT_PLACEMENT=1` | also compare output shard shapes |
| `TIER1_OPS_STRICT_SHAPES=1` | fail (not warn) when an op without a golden returns a shape that differs from the statically inferred recorded one |
| `TIER1_OPS_FIT_GRIDS=1` | fit 2D-mcast matmul grids larger than the device instead of skipping |
| `TIER1_OPS_L1_SMALL_SIZE` | L1_SMALL the mesh is opened with (default 4 KiB) |
| `TIER1_OPS_RUN_KNOWN=1\|sim\|hang\|xfail` | ignore `_lib/known_failures.py`: `1` runs every known xfail / hang / simulator-abort case unmarked; `sim`, `hang`, `xfail` (or a comma list) drop only those marks |

## Decisions

- **Quasar copies where possible**: on Quasar every op that has a `ttnn.experimental.quasar.*` copy is
  called through the copy (`graph_case.QUASAR_COPY`, verified against `quasar_nanobind.cpp`), with its own
  config classes where the copy has them.
- **No skips for unsupported ops**: there are no skips or xfails for unported or unsupported ops or dtypes.
  Such a case runs and fails until the op is fixed. The only skips are device capacity: a shard grid,
  program-config grid, `sub_core_grids` or core count larger than the device, an L1 buffer that can never
  fit a bank, or a mesh the system does not have.
- **Mirrored meshes merged**: a call recorded on mesh `(R, C)` and on its mirror `(C, R)` with the cluster
  axis swapped is one case.
- **No block-float on Quasar**: records that used `BFLOAT8_B` / `BFLOAT4_B` were converted to `MXFP8_E4M3`
  (TILE tensors, where the op accepts MX) or `BFLOAT16` (see each case's `notes`). Cases with any
  `MXFP8_E4M3` tensor get a PCC floor of 0.99 (rationale in `graph_case.py`).
