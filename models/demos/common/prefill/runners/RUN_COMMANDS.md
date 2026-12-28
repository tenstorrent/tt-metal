# 4-rank prefill runner launch commands

## Prerequisites

Per host, once:

- A clone at the **same commit** on all four hosts. Ranks exchange a chunk plan
  derived from the checked-out code; a mismatch surfaces later as a D2D chunk
  plan error, not as a version warning.
- `bash build_metal.sh` and `bash create_venv.sh` in that clone.
- The model's TTNN weight cache reachable at the adapter's default path, or
  `PREFILL_TTNN_CACHE` pointed elsewhere:
  - glm53: `/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/GLM-5.3-Cache-prefill`
- Passwordless ssh between the hosts, both directions.

`HOSTS` order is the **pipeline order**, which must follow the physical galaxy
ring — rank N talks to rank N+1 over an inter-galaxy cable. Hostfile order is
not it. If you do not know the ring for your quad, get the connectivity dump
from a multi-host `run_cluster_validation --print-connectivity`; a single-host
run cannot see the exit cables.

## 0. Set up the shell

```bash
export TT_METAL_HOME=/path/to/tt-metal
export HOSTS=host0,host1,host2,host3
cd $TT_METAL_HOME && source python_env/bin/activate
```

## 1. Recover the cluster — before every launch

```bash
LD_LIBRARY_PATH=$TT_METAL_HOME/build/lib \
  bash $TT_METAL_HOME/tools/scaleout/exabox/recover.sh --hosts $HOSTS --max-attempts 3
```

Not optional. Fabric ethernet cores are not always freed on teardown, and a
launch onto un-retrained links fails during bringup with an error that reads
like a model bug. Roughly one bringup in eight still fails after a successful
recovery; run it again.

Give `recover.sh` only `build/lib`. A ULFM MPI library on `LD_LIBRARY_PATH`
makes the system `mpirun` fail with `undefined symbol: pmix_value_load`, and
recovery reports "MPI interface cannot be used" instead of the real cause.

Note the `MPI interface: <name>` line it prints — that interface name is what
`--tcp-interface` below wants.

## 2. Purge stale shared memory — before every launch

```bash
for h in ${HOSTS//,/ }; do
  ssh -o BatchMode=yes $h 'rm -f /dev/shm/*prefill*; pkill -f prefill_runner; true'
done
```

Before, not after. The runner unlinks its own segments at startup, but only the
rank-scoped names it can prove it owns, and the unlink is existence-based rather
than staleness-based. A segment left by a `kill -9`'d run makes the next run
unlink a ring another rank is already using.

## 3. Launch the runner

```bash
python3 $TT_METAL_HOME/ttnn/ttnn/distributed/ttrun.py \
  --mesh-graph-descriptor $TT_METAL_HOME/models/demos/common/prefill/runners/topology_configuration/ci/sc4_mgd.textproto \
  --hosts $HOSTS \
  --tcp-interface ens5f0np0 \
  --force-rediscovery \
  --mpi-args "-x PATH --tag-output" \
  bash -lc "cd $TT_METAL_HOME; \
    export PYTHONPATH=$TT_METAL_HOME; \
    export PREFILL_MANIFEST=$TT_METAL_HOME/models/demos/deepseek_v3_d_p/tt/runners/manifests/glm53.json; \
    exec python3 -m models.demos.common.prefill.runners.prefill_runner"
```

The mesh-graph descriptor is per-SKU, not per-model; `sc4_mgd.textproto` is shared
across models. For a static GLM binding, see 3b.

The runner allocates, captures its trace, warms up, logs `setup complete,
entering request loop`, and then blocks there until requests arrive. That idle
is by design: no device op completes for as long as it waits.

Replace `ens5f0np0` with the interface `recover.sh` reported. `ttrun` writes its
phase-1 discovery cache to `./generated/ttrun` under the launch directory, so
run it somewhere writable.

`PREFILL_MANIFEST` must be exported inside the `bash -lc` string. Passed through
`--mpi-args -x` it reaches only the local rank, and the other ranks will fail startup without an explicit `PREFILL_MODEL`.

## 3b. GLM-5.3 from a static rank binding

Deployments that pin hosts instead of running discovery launch from
`topology_configuration/glm53_4rank.yaml`. Rank N runs mesh N of `ci/sc4_mgd.textproto`,
the same descriptor CI uses.

Pick the variant by its manifest name:

| `GLM53_VARIANT` | KV cache | MTP | Users |
|---|---|---|---|
| `glm53` | scaled FP8 | none | 56 |
| `glm53_mtp_kv_share` | scaled FP8 | 1 level | 53 |
| `glm53_bf16` | BF16 | none | 35 |
| `glm53_mtp_kv_share_bf16` | BF16 | 1 level | 32 |

```bash
cd $TT_METAL_HOME && source python_env/bin/activate
export PYTHONPATH=$TT_METAL_HOME
export GLM53_VARIANT=glm53
python3 ttnn/ttnn/distributed/ttrun.py \
  --tcp-interface ens5f0np0 \
  --rank-binding models/demos/common/prefill/runners/topology_configuration/glm53_4rank.yaml \
  --mpi-args "--host host0:1,host1:1,host2:1,host3:1 --map-by slot --bind-to none --tag-output -x PATH" \
  -- python3 -m models.demos.common.prefill.runners.prefill_runner
```

Run it on `host0`. The `--host` order is the pipeline order from the prerequisites:
rank 0 first, each next host one cable further along the ring.

The manifest plus the runner defaults are the configuration. The runner applies
the manifest with `setdefault`, so any `PREFILL_*` variable already set in the
environment silently wins over both. Leave them unset.

Set only what is specific to the deployment:

- `PREFILL_H2D_SERVICE_ID`, matching the producer.
- Migration: `PREFILL_ENABLE_MIGRATION=1`, `PREFILL_MIGRATION_EXPORT_TO_FILE=1`,
  `PREFILL_MIGRATION_TABLE_PATH` on storage all hosts share, and
  `PREFILL_MIGRATION_DEVICE_MAP_PATH` on host-local storage.
- `PREFILL_HF_MODEL` / `PREFILL_TTNN_CACHE`, when the weights are not at the
  adapter defaults. For an MTP variant, also `TT_GLM53_MTP_TTNN_CACHE`; the
  manifest pins the MTP cache to the weka path.

### GLM-5.3 indexer key format

For BFP4 keys, set `PREFILL_INDEXER_CACHE_DTYPE: "bfloat4_b"` in the rank
binding's `global_env` and configure the same indexer key format on decode.
The default is `bfloat8_b`. This setting is independent of the main KV cache.
Plain BFP4 keys choose noticeably different tokens than BFP8 ones; fold them
(next section) to keep the accuracy.

Both live publication (`PREFILL_ENABLE_MIGRATION=1`) and file export
(`PREFILL_MIGRATION_EXPORT_TO_FILE=1`, takes precedence) describe the native
key bytes in table config 1. Each 32-token chunk of 128-wide keys occupies
2,304 bytes for BFP4 or 4,352 bytes for BFP8. Migration copies those bytes
without conversion. Regenerate the table when changing formats.

### GLM-5.3 folded BFP4 index keys

Set both in the rank binding's `global_env`, and give decode the same key
format and the same folds file:

- `PREFILL_INDEXER_CACHE_DTYPE: "bfloat4_b"`
- `PREFILL_KV_FOLDS`: path of the safetensors file of per-layer weight folds
  (`models/demos/deepseek_v3_d_p/utils/kv_folds.py`). The runner refuses it for
  another model or key format, and a file that lacks the fold of a layer whose
  index keys the run writes, the MTP layer included when MTP is on. It logs the
  file's SHA-256 and stops when the ranks' differ; the paths may.
  A producer started on its own needs the same value, or it checks folded keys
  as unfolded ones.

Folded keys are clamped to ±7 and rounded to the nearest BFP4 value in the cache
write, which stores the 1 in their last value exactly. The weight cache keeps
folded weights under names derived from the folds, beside the unfolded ones.

### Missing weight-cache pieces

The runner checks the TTNN cache at start-up, per rank and per weight category of that rank's layers, and converts
whatever is missing from the checkpoint (`PREFILL_HF_MODEL`) while the model builds. Nothing needs to be selected,
and a site that lacks a piece does not need to rsync the whole cache. A complete cache loads from disk unchanged.
This is the default for the MLA-family adapters (`builds_missing_weight_cache`); an adapter whose checkpoint layout
the reader does not handle sets it to `False`, and so does any model outside that family. Without a readable
checkpoint (`PREFILL_HF_MODEL` unset or config-only), an incomplete cache is an error. Converting expert weights
dequantises every expert of a layer inside the serving process (minutes, ~20 GB of host RAM per layer), so populate
large pieces before going live where possible. The rebuild is logged at warning level, per layer, with a completion
line.

Chunk size: `PREFILL_CHUNK_SIZE` (default in `deepseek_v3_d_p/utils/chunk_config.py`) must be identical for the runner
and the producer, and a multiple of `SP * TP * 32` (1024 on 8x4).

### Launching through `ttrun`

Copy `glm53_4rank.yaml` and add the variables to its `global_env`:

```yaml
global_env:
  PREFILL_MANIFEST: "${TT_METAL_HOME}/models/demos/deepseek_v3_d_p/tt/runners/manifests/${GLM53_VARIANT}.json"
  LOGURU_LEVEL: "ERROR"
  PREFILL_H2D_SERVICE_ID: "glm53-prefill"
  PREFILL_ENABLE_MIGRATION: "1"
  PREFILL_MIGRATION_EXPORT_TO_FILE: "1"
  PREFILL_MIGRATION_TABLE_PATH: "/shared/glm53/migration_table"
  PREFILL_MIGRATION_DEVICE_MAP_PATH: "/tmp/glm53_device_map"
```

`global_env` is the only route that reaches every rank. `ttrun` forwards only
`TT_*`, `TTNN_*` and a few other prefixes from the launching shell
(`ENV_PASSTHROUGH_PREFIXES` in `ttrun.py`), so a `PREFILL_*` export reaches
rank 0 only, and so does `--mpi-args "-x ..."`. Do not write
`"${PREFILL_ENABLE_MIGRATION}"` into `global_env` either: an unset variable
expands to an empty string, which then shadows the manifest and the runner
default.

Keep the copy's `rank_bindings` and `mesh_graph_desc_path` identical to the
checked-in file.

### Launching one container per rank (Helm)

Set the same variables in each rank's container environment, plus
`PREFILL_MANIFEST` pointing at the variant's file. Every rank needs an identical
set; a rank that differs fails later with a D2D chunk plan mismatch.

Remove any variable the manifest or the runner already decides, since the
container environment wins over both.

Use `ci/sc4_mgd.textproto` (4×[8,4] `RING,RING`) as the mesh-graph descriptor,
not a `LINE,RING` copy.

## Teardown

A clean shutdown needs no recovery. A killed run does — go back to step 1.

```bash
for h in ${HOSTS//,/ }; do
  ssh -o BatchMode=yes $h 'pkill -f prefill_runner; rm -f /dev/shm/*prefill*; true'
done
```
