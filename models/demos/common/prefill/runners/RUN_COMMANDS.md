# 4-rank prefill runner launch commands

## Prerequisites

Per host, once:

- A clone at the **same commit** on all four hosts. Ranks exchange a chunk plan
  derived from the checked-out code; a mismatch surfaces later as a D2D chunk
  plan error, not as a version warning.
- `bash build_metal.sh` and `bash create_venv.sh` in that clone.
- The model's TTNN weight cache reachable at the adapter's default path, or
  `PREFILL_TTNN_CACHE` pointed elsewhere:
  - kimi27: `/mnt/weka/model-cache/scratch/moonshotai/Kimi-K2_7-Code-Cache/Kimi-K2_7-Code-Cache-prefill`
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
    export PREFILL_MANIFEST=$TT_METAL_HOME/models/demos/deepseek_v3_d_p/tt/runners/manifests/kimi27.json; \
    exec python3 -m models.demos.common.prefill.runners.prefill_runner"
```

The mesh-graph descriptor is per-SKU, not per-model; `sc4_mgd.textproto` is shared
across models. For glm53, swap the manifest path to `glm53.json`, or use the
static binding in 3b.

The runner allocates, captures its trace, warms up, logs `setup complete,
entering request loop`, and then blocks there until requests arrive. That idle
is by design: no device op completes for as long as it waits.

Replace `ens5f0np0` with the interface `recover.sh` reported. `ttrun` writes its
phase-1 discovery cache to `./generated/ttrun` under the launch directory, so
run it somewhere writable.

`PREFILL_MANIFEST` must be exported inside the `bash -lc` string. Passed through
`--mpi-args -x` it reaches only the local rank, and the other ranks fall back to
defaults — which shows up much later as a D2D chunk plan mismatch.

## 3a. GLM-5.3 (MTP) and Kimi-K3.1 on SC4 [RING,RING]

The SC4 configuration CI gates for both models: eight [4,4] stages, every stage a ring on
both mesh axes, 2560-token chunks. Four stages sit inside a Galaxy; the other four (seam
stages) span two neighbouring hosts, so the pod runs **12 ranks** on 4 hosts. tt-run
discovery binds them against `ci/sc4_4x4_rr_mgd.textproto`; a static 4-rank binding cannot
express a two-host stage.

Each configuration is one manifest. It holds the stage layout and the fabric and socket
settings, so the launch adds nothing to it:

| Manifest | Model | Chunks per forward | Users |
|---|---|---|---|
| `glm53_sc4_rr_mtp_kv_share.json` | GLM-5.3, MTP, scaled FP8 KV | 1 | 52 |
| `glm53_sc4_rr_mtp_kv_share_packed.json` | GLM-5.3, MTP, scaled FP8 KV | 4 | 51 |
| `kimi_k3_1_sc4_rr.json` | Kimi-K3.1, scaled FP8 KV | 1 | 100 |
| `kimi_k3_1_sc4_rr_packed.json` | Kimi-K3.1, scaled FP8 KV | 4 | 90 |

Chunks per forward is `PREFILL_FORWARD_TOKENS_BUDGET / PREFILL_CHUNK_SIZE` (10240 / 2560
for the `_packed` ones). Up to that many 2560-token chunks, from one request or several,
run in one forward. The producer reads the budget from the same manifest
(`PREFILL_PRODUCER_MANIFEST`), and a scheduler that builds forwards itself must use the
same budget, chunk size and `PREFILL_STAGE_HOSTS`.

```bash
export MANIFEST=$TT_METAL_HOME/models/demos/deepseek_v3_d_p/tt/runners/manifests/glm53_sc4_rr_mtp_kv_share.json
python3 $TT_METAL_HOME/ttnn/ttnn/distributed/ttrun.py \
  --mesh-graph-descriptor $TT_METAL_HOME/models/demos/common/prefill/runners/topology_configuration/ci/sc4_4x4_rr_mgd.textproto \
  --hosts $HOSTS \
  --tcp-interface ens5f0np0 \
  --force-rediscovery \
  --mpi-args "-x PATH --tag-output" \
  bash -lc "cd $TT_METAL_HOME; \
    export PYTHONPATH=$TT_METAL_HOME; \
    export PREFILL_MANIFEST=$MANIFEST; \
    exec python3 -m models.demos.common.prefill.runners.prefill_runner"
```

The hosts can be listed in any order; discovery finds the ring. The weight caches are the
adapters' defaults (`PREFILL_TTNN_CACHE` overrides): GLM-5.3 reads
`glm_5_3_bh_16dev/4x4_sp1` under its cache root, and Kimi-K3.1 reads its 4x4 cache at TP axis
0 under `Kimi-K3.1-Cache-prefill`. The manifest also sets `TT_METAL_*` runtime options.
The runner applies them before the device opens, so they do not need exporting. As with
every manifest, a variable already set in the environment wins, so leave these unset.

## 3b. GLM-5.3 8x4 from a static rank binding

The one-stage-per-Galaxy 8x4 layout at 5120-token chunks. CI no longer gates it on SC4;
use 3a. Deployments that pin hosts instead of running discovery launch it from
`topology_configuration/glm53_4rank.yaml`. Rank N runs mesh N of `ci/sc4_mgd.textproto`.

Pick the variant by its manifest name:

| `GLM53_VARIANT` | KV cache | MTP | Users |
|---|---|---|---|
| `glm53` | scaled FP8 | none | 54 |
| `glm53_mtp_kv_share` | scaled FP8 | 1 level | 52 |
| `glm53_bf16` | BF16 | none | 34 |
| `glm53_mtp_kv_share_bf16` | BF16 | 1 level | 31 |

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

For the 8x4 layout (3b), use `ci/sc4_mgd.textproto` (4×[8,4] `RING,RING`) as the
mesh-graph descriptor, not a `LINE,RING` copy. The [RING,RING] 4x4 layout (3a) needs 12
ranks and the bindings that discovery produces; it has no per-rank container recipe yet.

## Teardown

A clean shutdown needs no recovery. A killed run does — go back to step 1.

```bash
for h in ${HOSTS//,/ }; do
  ssh -o BatchMode=yes $h 'pkill -f prefill_runner; rm -f /dev/shm/*prefill*; true'
done
```
