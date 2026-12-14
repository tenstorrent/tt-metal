# Device regions: run on part of a machine, several runs at once

A **regions file** splits one machine into disjoint chip sets ("regions"), each with the mesh it opens as.
Point `TT_DEVICE_REGIONS` at it (or pass `run_eval.py --device-regions <file>`) and every
`scripts/run_safe_pytest.sh`, `scripts/tt-probe.sh` and `eval/eval_test_runner.sh` call **leases one free
region**, runs on it alone, and frees it when it exits:

- concurrent callers (parallel perf part-optimizers, golden shards, two eval runs) spread over the regions instead
  of queueing for the whole host; when every region is busy a caller waits for one;
- a run never touches chips outside the file, so a file with one region (or `TT_DEVICE_REGION=<name>`) runs the
  whole eval on that part of the machine only.

```
export TT_DEVICE_REGIONS=$PWD/scripts/regions/loudbox_halves_1x4.json
scripts/run_safe_pytest.sh eval/golden_tests/<op>/        # -> tt-device-lock: leased region lb1 (chips 4,5,6,7, mesh 1x4)
TT_DEVICE_REGION=lb0 scripts/run_safe_pytest.sh ...       # only region lb0
python3 scripts/tt_regions.py check "$TT_DEVICE_REGIONS"  # validate, list
python3 scripts/tt_regions.py count "$TT_DEVICE_REGIONS"  # how many calls can run at once
```

## The file

```json
{
  "description": "free text",
  "mesh_graph_desc": "bh_1x4_ring.textproto",
  "reset": "boards",
  "env": {"OPTIONAL": "env for every region"},
  "regions": [
    {"name": "lb0", "devices": [0, 1, 2, 3], "mesh_shape": [1, 4]},
    {"name": "lb1", "devices": [4, 5, 6, 7], "mesh_shape": [1, 4]}
  ]
}
```

| Field | Meaning |
|---|---|
| `devices` | UMD chip ids, as `tt-smi -ls` lists them; exported as `TT_VISIBLE_DEVICES` |
| `mesh_shape` | `[rows, cols]` the region opens as; exported as `TT_DEVICE_REGION_MESH_SHAPE` (`1x4`) |
| `mesh_graph_desc` | exported as `TT_MESH_GRAPH_DESC_PATH` (absolute, else relative to the file, the cwd or the checkout). Needed: without it 4 chips auto-discover as a 2x2 with no ring |
| `reset` | `boards`: a dirty region resets only its own boards (p150 cards). `host`: the boards only reset as a whole, so a dirty region waits until every other region's run has finished, then resets the host. `none` (a Galaxy: agents must not reset it; recovery is the site's `recover-hosts`): never reset; a clean run releases the region as it is, and a run that left it dirty (a hang, a stuck Ethernet core, a killed test) **quarantines** it: a run keeps `/tmp/tt-device.dirty.<chips>` while it runs and removes it when it ends clean, so leasing skips a region whose chips are free while a flag naming any of them remains (its own, or an overlapping region's from another regions file: a 4x4 sub-torus over four rows, say; a busy region's flag is its run's own), and fails once every region is quarantined. After recovering the machine, remove the flags. On such a machine `run_safe_pytest.sh` and `tt-probe.sh` also refuse a test selection (or probe script) of a checkout that hung twice in the last 30 min (`TT_DEVICE_HANG_LIMIT`, `TT_DEVICE_HANG_WINDOW_S`; log `/tmp/tt-device.hangs`) |
| `machine_reset` | optional, opt-in: the command that resets the WHOLE machine, e.g. `"tt-smi -glx_reset"` on a Galaxy whose owner allows it (`tt_regions.py gen --machine-reset`). A lost region (quarantined) is reset at once: the run that lost it (`run_safe_pytest.sh`, `tt-probe.sh`, `eval/eval_test_runner.sh`) gives its locks back at its end and resets the machine before it returns; leasing does it when it finds a quarantine nobody reset (a run killed halfway); a golden run checks again before its first lease. The reset takes the marker `/tmp/tt-device.reset-pending` (new leases wait), waits for every running region job (the host lock, exclusive; at most `TT_DEVICE_RESET_DRAIN_MAX_S`, 1800 s), runs the command (~35 s on a Galaxy: link resets, IPMI reset, a 30 s wait, re-init), checks every device came back and clears all quarantine flags. Never mid-test. One reset at a time: a second loss meanwhile waits for it. A failed reset (or a drain that never ends) keeps the flags, writes `/tmp/tt-device.reset-failed` and allows no new reset for `TT_DEVICE_RESET_RETRY_S` (1800 s); runs continue on the healthy regions. Every reset adds a `machine_reset` event (drain and reset seconds, reason) to the run's device timing log; its progress goes to the stderr of the run that resets. |
| `env` | extra env for the region |

Top-level `mesh_graph_desc` / `reset` / `env` are defaults; a region's own values win.

The fused-CCL golden suites need no change: they take the mesh shape from `ttnn.SystemMeshDescriptor()` and the
ring axes from the descriptor's `dim_types`, and both follow the region's `TT_VISIBLE_DEVICES` +
`TT_MESH_GRAPH_DESC_PATH`. `bh_1x4_ring.textproto` is `[RING, RING]`, so `FABRIC_2D_TORUS_XY`, `TORUS_X` and
`FABRIC_1D_RING` cells all run.

## Files here

- `bh_1x4_ring.textproto`: four Blackhole chips as a 1x4 ring (LoudBox half, Galaxy row).
- `loudbox_halves_1x4.json`: LoudBox chips 0-3 and 4-7 as two 1x4 rings.

## A Galaxy as eight 1x4 rows

A Galaxy's chip-id-to-position map differs per host, so generate the file on the Galaxy (idle) instead of
writing it:

```
python3 scripts/tt_regions.py gen --shape 1x4 \
    --system-mesh-graph-desc tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto \
    --fabric FABRIC_2D_TORUS_XY \
    --mesh-graph-desc scripts/regions/bh_1x4_ring.textproto --prefix row --out galaxy_rows_1x4.json
```

It takes the whole-host device lock (waiting for running tests), opens the whole 8x4 torus (a health check of all
32 chips as well), carves it with `create_submeshes(MeshShape(1, 4))` (the carving
`models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py` uses) and writes one region per row, `reset: none`.
`gen` only needs ttnn: before a tree is built on the node, an existing build works (e.g. a dev container's
`docker exec <container> python3 scripts/tt_regions.py gen ...`; older ttnn builds are handled).

## How the lease works

`scripts/tt-device-lock.sh`: a split run holds the whole-host lock `/tmp/tt-device.lock` **shared** and one exclusive
lock per chip (`/tmp/tt-device.lock.chip<N>`). Leasing tries each region's chip locks without waiting (starting at a
pid-derived offset so concurrent callers spread out) and keeps the first region whose chips are all free. So leased
runs, explicit `TT_VISIBLE_DEVICES` runs and whole-host runs (exclusive) all exclude each other correctly. An
explicit `TT_VISIBLE_DEVICES` wins over `TT_DEVICE_REGIONS` (children of a leased run inherit it and lease nothing).

A leased run writes its outputs under `generated/region-<name>/` of the checkout: triage report (`tt-triage/`),
inspector and watcher logs (`TT_METAL_LOGS_PATH`), profiler logs and reports (`profiler/`, `TT_METAL_PROFILER_DIR`);
values already set in the environment win. So concurrent runs in one checkout (an eval clone's parallel agents)
never overwrite each other's logs or read each other's `--profile` CSV; `--profile` also gives each chip set its own
Tracy port (8200 + lowest chip id), since tracy's own free-port pick races when two runs start together. The kernel cache (`TT_METAL_CACHE`) stays
shared: the JIT build publishes objects by atomic rename and is safe across processes (checked: two regions
compiling the same kernels into one cache at once).

Golden passes: `eval/eval_test_runner.sh` splits every golden pass at random over the regions (one child per region,
each keeping the tests whose hash of a per-pass seed and the test id lands on it: `eval/shard_plugin.py`), runs the
shares in parallel and merges them back into the pass's usual outputs (`eval/golden_split.py`); each
`test_results.json` row names the `device_region` that ran it. `EVAL_SHARD_SPLIT=0` keeps a pass on one region.

Limits: every region of one file should be the same shape and hardware (a perf number from one region is compared
with numbers from others); keep the process count in mind (each test process plus its precompile workers counts
toward the node's per-user limit: `XRUN_PRECOMPILE_WORKERS`).

## Several machines in one pool (e.g. four LoudBoxes)

A regions file can span machines: each region names its `host` (or the file gives one default `host`). Make one file
per machine on the machine itself, then merge them:

    # on each box (through srun into its hold; never build there):
    scripts/tt_regions.py gen --shape 1x4 --stamp-host --prefix lb --mesh-graph-desc scripts/regions/bh_1x4_ring.textproto \
        --out /data/$USER/regions/lb_<box>.json
    # on the login node:
    scripts/tt_regions.py merge --out /data/$USER/regions/loudboxes_1x4.json /data/$USER/regions/lb_*.json
    scripts/tt_regions.py available /data/$USER/regions/loudboxes_1x4.json   # the regions usable now

**Check every carve with a ring run before using it**: on bh-lb-a10u28 `gen` paired chips [1,2,5,6] / [0,3,4,7], which
do not take the 1x4 ring descriptor ("SAT placement: ... no embeddable MGD fallback"); that box needed the plain
halves [0-3] / [4-7] written by hand.

How the pool works:
- On the Slurm login node, `scripts/exabox/xrun` (so every `run_safe_pytest.sh` / `tt-probe.sh` /
  `eval_test_runner.sh` call) picks a free region on a host where you have a running job (`tt_regions.py available`:
  squeue, cached 30 s), holds it with a lock on the login node for the whole step, and runs the step in that host's
  job pinned to it (`TT_DEVICE_REGION`). `TT_DEVICE_REGION` narrows the choice. Hosts come and go with your jobs.
- On the node, `shell` / `count` see only that host's regions: leasing, quarantines and resets stay per machine
  (LoudBox rings: `reset: boards`, so a hang resets only that ring's cards).
- Golden passes split over every usable region of every host from the login node (one child per region).
- Perf-bucket tournaments assign only regions on hosts that are up.
- Nodes still on slurmd 23.11 are reached with the 23.11 srun client (`XRUN_SRUN23`, picked automatically).
- Another user's unreadable `/tmp/tt-device.lock` on a node moves our lock files to `/tmp/tt-device-$USER`
  (`TT_DEVICE_LOCK_DIR`).
- Builds for such a pool go to a build node (`XRUN_BUILDER=buildnode`), not to a LoudBox.
