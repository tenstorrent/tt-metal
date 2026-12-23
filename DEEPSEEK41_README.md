# DeepSeek-V4.1-Flash prefill on Tenstorrent: start here

For a Claude Code session (and its human) picking up this model. Give this file to your Claude first. It covers what
the bring-up is, its current state and defaults, how to set up, run and measure it, the prefill → decode (PD) serving
hand-off, the open items, and where everything is. It states the current facts; the history is in the ledger
(`supervision.md`, `results/`, `BREADCRUMBS.md`).

Facts are as of 2026-12-05, branch `dnijemcevic/model_bringup` (= `dnijemcevic/model_bringup_batching`, pushed together)
at `ae8ea68fe38`, through VX.1P (2026-12-05, identity at 8192). The head holds every accepted pick through DT.1, the
FIX.50 isolation fix, the VX.1 / VX.1P identity checks and framework rule F339 (section 9). Items marked **(unverified)**
were not checked against code or a run while this was written.

**One branch.** `dnijemcevic/model_bringup`; `dnijemcevic/model_bringup_batching` is an alias of the same branch (push
both names). `dnijemcevic/model_bringup_backup_20261202` (`0b09a80c16f`) keeps the separate model_bringup line of
before 2026-12-02; its MB.* ledger evidence is read-only in `bringup/ledgers/galaxy_8x4-full/results/MB_ledger/`
(README.md there). Sections 1-11 describe the default: a single request a chunk at 5,120 tokens. Section 12 is the
experimental showcase: 8,192-token chunks, single and packed (several requests a chunk), pending tt-d-gen's segment
support.

**Prompt leakage in the packed gather-engine path, 2026-12-01 .. `9327611673d` (fixed).** From GE.1 (2026-12-01) until
FIX.50's commit `9327611673d` (2026-12-05), when the gather engine took a packed chunk (longest segment history
>= 393,216), segments in lanes >= 1 read lane 0's index keys for their history rows: the wrong top-k, and another
request's keys. The engine's piece table was built before the lanes were bound. Every push in that window carried it.
The isolation tests never reached the engine (histories <= 40,960), and ladder segments share one text. Fixed in
`9327611673d` (lanes bound before the table is built); the packed isolation tests now also run with the engine forced on
(section 12.3). Report: `results/FIX_engine_isolation_report.md`.

## 1. What this is

Chunked prefill of `deepseek-ai/DeepSeek-V4.1-Flash` (text decoder only: no vision, no MTP), all 40 layers, on a
Blackhole Galaxy 8x4: 32 x p150b chips, fabric `FABRIC_2D_TORUS_XY`, SP = 8 mesh rows (the sequence is split over
them), TP = 4 mesh columns (the hidden size is split over them). "Prefill" = computing the prompt's caches; a separate
decode machine (tt-blaze) generates the tokens after a hand-off.

- The gated bring-up framework (`models/demos/common/bringup`) organizes the work as tasks with gates (tests that must
  pass) in a ledger (section 9).
- The model code is `models/demos/deepseek_v41_flash_d_p/tt/`. Every switch is in `tt/settings.py`.
- The model's own ops are forks in `ttnn/ttnn/bringup/ds41/` (`ttnn.bringup.ds41.<op>`), the MoE block included.
- The tt-d-gen inference server drives the model through the adapter in `tt/runners/`.

| Item | State |
|---|---|
| Deployment box / spec | Galaxy 8x4: `models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml` (deploy seq 1,044,480, chunk 5,120) |
| Seed run | QuietBox 2x2, partial (layers 0-3, 14, 20, 21, 24, scaled model): `bringup/spec.yaml`, ledger in `bringup/` |
| Accuracy now (5,120, rung `last`, 40 layers) | err_final_hidden 0.1351 (limit 0.2422), top-5 1.0; determinism max abs diff 0.0 (fresh process). CC.1 / DS.Z5; VX.1 shows the head bit-identical to it |
| Accuracy now (8,192, 40 layers) | err_final_hidden 0.1387 (from 0, limit 0.2586) / 0.1338 (last, limit 0.2422), top-5 1.0, determinism 0 |
| Identity | VX.1 / VX.1P: 91 of 91 entries identical at 5,120 and at 8,192 vs `bt_cc1_5120` / `bt_cc1_8192`, repeat 0 |
| Perf now (PL.6, served entry, 5,120 chunk, layers 0-20) | 77.8k steady new tok/s at 51,200 history, 75.7k at 139,264, 72.6k at 524,288, 64.7k at 1,024,000 (section 3) |
| Serving rebuilds | 0 program builds after warm-up, 0 ids uploads a chunk (`tests/test_no_rebuild.py`, cold program cache) |
| Running now | WD.1 (where a chunk's wall over device time goes; investigation) |
| Open in the ledger | FIX.11, FIX.13 (TODO, not queued); section 10 |

## 2. Current defaults

`tt/settings.py` is the source of truth: each entry carries its owner decision and measurements; read it before
flipping one. Environment variable = `DS41_<NAME>`. Call-time switches (read per chunk, listed in
`bringup/hooks.py batch_call_settings`) let both A/B sides run in one model load; load-time ones need a reload.

Fixed paths (no switch): the MoE block (`ttnn.bringup.ds41.moe_block`, Python side `tt/moe_block/`, adapter
`tt/moe_block_v2_adapter.py`) with fused head and tail; attention and the residual / mHC streams on each chip's own
S/(SP TP) rows; the fabric CCLs with bf16 TP partial sums; the engram host job in C++ (`tt/csrc/engram_host.cpp`), hidden
behind the device; the 8x4 matmul configs (`tt/mm_configs.py`: `GALAXY160` / `GMM160` for 5,120 chunks, then the rule).

| Switch | Default | Other values | What it does |
|---|---|---|---|
| `MATMUL_FIDELITY`, `ATTN_FIDELITY` | `HiFi2` | `HiFi4` (comparison) | Matmul fidelity |
| `DENSE_WEIGHTS`, `GEMM_INPUTS` | `bfp8` | `bf16` | Dense fp8 checkpoint weights and their GEMM inputs as bfp8 |
| `FP32_ACC` | `needed` | `all` | fp32 DEST only at the sites that need it (today every long reduction) |
| `EXPERTS_IMPL` | `bfp4_mse` | `bfp4`, `bfp8` | Routed experts bfp4 with an MSE-chosen exponent |
| `HISTORY_FORMAT` | `bfp4` | `bf16` | Prefill's own attention history: the served 4-bit records gathered as they are |
| `CKV_FORMAT` / `COMPRESS_KV_SERVED` | `bf16` / `bfp4_rows` | `bfp4_rows` / `bf16` | The SERVED compressed KV is 320-byte bfloat4_b row records (owner 2026-12-21: decode reads 4-bit); encoded once a chunk, every served write moves the records |
| `WINDOW_KV_FORMAT` | `bf16_tiles` | `bfp8_tiles`, `bfp8_blocks`, `bf16` | Window KV computed and read in bf16 |
| `INDEX_K_FORMAT` / `INDEX_K_COPY` / `INDEX_K_SERVED` | `bfp8` / `bfp8` / `fp8_row192` | | Indexer scores bfp8 keys; served index keys as Blaze's 192-byte fp8 rows |
| `INDEXER_BLOCK_SELECT` | `on` | `off` | Exact block-max pre-selection before the indexer top-k |
| `INDEXER_BLOCK_SELECT_MIN` | `auto` (262,144 keys) | a key count | Below it the plain top-k (`tt/indexer.py BSEL_MIN_AUTO`) |
| `MM_TUNED256` | `on` | `packed` | The 8,192-chunk matmul re-sweep (`GALAXY256` / `GMM256`), single and packed; call-time |
| `POS_DYNAMIC` | `on` | `off` | Every per-chunk value is a runtime value: serving builds no program after warm-up; ids reordered on the device |
| `SINGLE_IDS_READBACK` | `once` | `per_row` | The single serving entry reads the chunk's ids back with one wait |
| `SDPA_HIST_READ` | `history` | `capacity` | Gathered-history owner slots of R + 256 rows (no DRAM bank aliasing); sparse_sdpa reads only the history |
| `HBAG_SEND_NOC` | `noc0` | `noc1` | `high_bw_all_gather` senders on NOC0 on the gather column |
| `FFN_FEED_PORTS` | `beyond` | `grid` | mhc_post's feed port cores on column 11, past the matmul cap |
| `SINGLE_GATHER_ENGINE` | `on` | `off` | A single request's history sends on the gather engine, only at chunk >= 8,192 (`SINGLE_GATHER_MIN_CHUNK`) and history >= 917,504 (`SINGLE_GATHER_ENGINE_MIN_HIST`): never at 5,120 |
| `GATHER_ENGINE_HOST` | `v2` | `v1` | The engine's host work cut (table written in place) |
| `GATHER_TABLE_SOURCE` | `device` | `host` | The engine's per-chunk table derived on the device from the chunk header (serving rule: no per-chunk host tables) |
| `FABRIC_PROGRAMS` | `mesh` | `per_chip` | gather_engine, chunk_program (owned sends, derive) and layer_send as one mesh program a call |
| `GATHER_ENGINE_ALWAYS` | `off` | `on` | `on` = the engine takes every chunk with a history; the packed isolation tests run it on (EA.1: correct, but 4x2k walls +1.0..+1.7 ms) |
| `POST_COLLAPSE`, `NORM_IN_MHC`, `FFN_FEED` | `on` | `off` | mHC / norm / FFN-input fusions |
| `ENGRAM_TABLE` | `resident` (tests: `mmap`) | `mmap` | Engram tables in host RAM vs the checkpoint mmap. Timed runs set resident |
| `STATIC_TABLES` | `off` | `on` | No per-user, per-chip KV history: each chunk gathers the slot's served rows |
| `DECODER_SKIP` | `off` | `exact`, `replay128`, `decode` | `decode` = prefill runs layers 0-19 + layer 20's KV head only (decode's cut). Every perf measurement and the dsv4-disag engine run `decode`; the shipped default stays `off` until the owner decides |
| `PREFILL_END` | `cap` | | The serving runtime stops computing at decode's cap (64-token block) |
| `WINDOW_KV_KEEP` / `REINDEX_SERVE` / `KV_BLOCK_SIZE` | `snapshot128` / `alias` / 64 | | 128-row window snapshot per layer; re-index layers served as aliases of layer 20 |
| `MAX_WORKER_CORES` | 110 | | Galaxy power rule: at most 110 cores of a chip run matmul; every other op may use the full 12 x 10 grid. Never set `MAX_WORKER_CORES=0` on a Galaxy |

## 3. Perf and accuracy headline

**Perf: the 5,120 ladder** (PL.6, 2026-12-04, `results/PL.6.json`, commit `7498b237f74`; the later commits are
bit-identical at 5,120 (VX.1) and change only the gather engine, which a 5,120 chunk never runs). agentic_cc text, layers 0-20 loaded (`DECODER_SKIP=decode`), resident engram table, `POS_DYNAMIC=on`. The
ladder measures the serving entry (`SKIP_ENTRY=served`, default: a served slot, `runtime._run` with its readback and
served writes); `private` (the model's private state) is kept for continuity. Steady chunk = mid-request, resumed =
first chunk after a prefix hit (128 rows of encoder replay). Wall = clean warm median of 10 timed runs, each preceded by
the real previous chunk, program-cache misses refused; device = one profiled run, slowest chip; serving = the same
steady chunk through `adapter.prefill_chunk` with tt-d-gen's per-layer D2H ack. Walls vary by ±1-2.6 ms run to run:
judge changes by device ms and interleaved runs.

| History | 51,200 | 131,072 | 139,264 | 262,144 | 524,288 | 786,432 | 1,024,000 |
|---|---|---|---|---|---|---|---|
| steady wall ms | 65.8 | 67.4 | 67.6 | 68.5 | 70.5 | 76.7 | 79.1 |
| steady new tok/s | 77.8k | 76.0k | 75.7k | 74.7k | 72.6k | 66.8k | 64.7k |
| resumed wall ms | 67.9 | 68.5 | 68.8 | 70.3 | 72.6 | 77.3 | 80.0 |
| resumed new tok/s | 73.5k | 72.9k | 72.6k | 71.0k | 68.8k | 64.6k | 62.4k |
| steady device ms | 56.9 | 59.0 | 59.7 | 61.4 | 63.9 | 70.6 | 71.8 |
| resumed device ms | 57.9 | 60.6 | 60.9 | 62.1 | 64.8 | 71.5 | 72.4 |
| serving wall ms | 66.1 | 67.3 | 67.7 | 68.6 | 70.3 | 77.7 | 78.9 |
| steady new tok/s, private | 79.4k | 76.5k | 76.1k | 74.5k | 72.9k | 66.1k | 65.1k |

- Wall over device time: 6-9 ms a steady 5,120 chunk (host work the device waits for).
- Device ms by section, steady 5,120 chunk at 139,264 (PL.6, `steady_device_ms_<section>_p<h>` in the json): experts
  28.4, attention 18.5, ffn_residual 3.7, attn_residual 3.1, indexer 1.9, q_a 1.6, compressor 1.5.
- The MoE block's fused matmuls (~25 ms a chunk) take their blocking at load: not tunable by a call-time switch.
- The 8,192 ladders (single and every packing): section 12.4.

**Accuracy** (5,120: CC.1 / DS.Z5 accept gates, rung `last`, all 40 layers, every gated limit holds; the head's 5,120
records are bit-identical to them, VX.1):

| Metric | Value | Limit |
|---|---|---|
| err_final_hidden | 0.1351 | 0.2422 |
| top5_overlap | 1.000 | >= 0.9943 |
| err_layer_L39 | 0.7678 | 1.5332 (L39 swings 0.70-0.91 on rounding-only changes, DS41-188) |
| determinism_max_abs_diff (fresh process) | 0.0 | == 0 |

At 8,192 (DS.Z8, PF.3 and FIX.50 gates, `tests/packed/test_chunk8192_reference.py`): err_final_hidden 0.1387 from 0
(limit 0.2586), 0.1338 last (0.2422), 0.1565 on the replay path (0.2422); top-5 1.0; determinism 0.

## 4. Setup on a new Galaxy

Everything under `/scratch` is node-local. A new box has none of it. The shared masters are on NFS `/data` and are
readable by other users.

```bash
# 1. Checkout (origin = github.com/tenstorrent/tt-metal); not re-run for this doc (unverified as a sequence)
git clone https://github.com/tenstorrent/tt-metal.git && cd tt-metal
git checkout dnijemcevic/model_bringup
git submodule update --init --recursive
# tt_ops_code_gen has update=none in .gitmodules. Without it the fork tests that import `eval` fail (the root symlink eval -> it)
git -c submodule.tt_metal/third_party/tt_ops_code_gen.update=checkout submodule update --init tt_metal/third_party/tt_ops_code_gen

# 2. Build: Release, no tests (the build_metal.sh defaults). Afterwards `build` must be a symlink to build_Release.
./build_metal.sh
# After a C++ change to a bring-up fork: cmake --build build --target install (Python loads the installed copies)

# 3. venv (./python_env)
./create_venv.sh

# 4. Every session, from the repo root
export PYTHONPATH=$PWD && source python_env/bin/activate
S=models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml
```

The data paths come from the spec. `paths.art` is `/scratch/$USER/bringup`, and the framework appends the model
name (`core/spec.py:art`):

| What | Where | How it gets there |
|---|---|---|
| HF checkpoint, rev `5254448103b6254fc646dacbca1cbbf20e9216c1`, all 48 shards (476 GiB) | `/scratch/$USER/bringup/deepseek_v41_flash_d_p/hf_full` | Download once (below). Dense weights and the engram tables are read from it |
| Goldens (master, 85 GB) | `/data/dnijemcevic/bringup/deepseek_v41_flash_d_p/golden_full/galaxy_8x4` | Fixed |
| Goldens (node-local mirror) | `/scratch/$USER/bringup/deepseek_v41_flash_d_p/golden_full/galaxy_8x4` | `reference.golden sync`; the orchestrator syncs at run/resume start |
| Routed-expert weight cache (master) | `/data/dnijemcevic/bringup/deepseek_v41_flash_d_p/tt_cache/8x4/v1` | Fixed, read-only. The block reads `.moe_blk.<key>`, else an older name of the same layout (`_LEGACY_KEYS`, `.moe_main.*` via `_MAIN_ALIAS` in `tt/moe_block_v2_adapter.py`); sizes: unverified |
| Weight cache (node-local mirror) | `/scratch/$USER/bringup/deepseek_v41_flash_d_p/tt_cache/8x4/v1` | `core.weight_cache pull`; the orchestrator pulls at run/resume start. A miss rebuilds that layer from the checkpoint |

```bash
python -c "from huggingface_hub import snapshot_download as d; d('deepseek-ai/DeepSeek-V4.1-Flash', \
  revision='5254448103b6254fc646dacbca1cbbf20e9216c1', \
  local_dir='/scratch/$USER/bringup/deepseek_v41_flash_d_p/hf_full', max_workers=8)"
python -m models.demos.common.bringup.reference.golden status|sync --spec $S
python -m models.demos.common.bringup.core.weight_cache status|pull --spec $S
```

- Local disk: about 1.2 TB (checkpoint, weight cache, goldens).
- `ENGRAM_TABLE=resident` needs ~190-210 GB of host RAM for the two engram tables; a full 40-layer load holds ~200 GB
  host RSS (a fresh node: ~329 GiB available before a load, ~125 GiB with the model held).
- `push` is for the master's owner only. A user who cannot write the master only pulls.
- Node environment: `bringup/ledgers/galaxy_8x4-full/overseer_tools/node_env.sh` (source it before launching; adjust it
  per node). It sets the safe runner's recovery to `recover-hosts --skip-mpi-stress-test --skip-sys-triage` and the
  legacy-lock workaround (section 10).

## 5. Run the model

The rules in section 10 apply. **Do all device work through the resident runner** (one model load held in one
process; a later request reaches its first chunk in ~1-2 s). A direct `scripts/run_safe_pytest.sh` makes the runner step
aside, which costs a fresh device open (2-4 min load, plus host RAM the driver leaks until a reboot).

```bash
R="python -m models.demos.common.bringup.resident"
$R start --spec $S          # when the first device work is ready
$R submit --spec $S --cmd "<safe-runner command(s), && joined>" [--task T] [--fresh]
$R status|stop --spec $S
```

New test files mark `BATCH_SHARED = True` (+ `BATCH_ITEM_VARS` for per-run env, `BATCH_LAYERS`) to run in the held
process. The commands below are what the 5,120 gates run (DS.Z5's and PL.6's `gate.cmd`, VX.1's in `tasks.yaml`);
prefix `BRINGUP_SPEC=$S` outside the orchestrator.

```bash
P="BRINGUP_CHUNK=5120 DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
SR="scripts/run_safe_pytest.sh --run-all --no-precompile"

# accuracy: ladder rung `last` (golden 0-51200 prefix, last chunk on device, all 40 layers, every metric vs its limit)
BRINGUP_CHUNK=5120 BRINGUP_RUNG=last $SR models/demos/common/bringup/tests/test_ladder.py
# the 5,120 perf ladder (steady + resumed walls, device ms, exposed host per rung; SKIP_ENTRY served (default) / private / both)
$P SKIP_ENTRY=both SKIP_POS=51200,131072,139264,262144,524288,786432,1024000 $SR models/demos/deepseek_v41_flash_d_p/tests/test_skip_positions.py
# no program build after warm-up in serving (PASS/FAIL, run cold: first in a fresh process)
$P $SR models/demos/deepseek_v41_flash_d_p/tests/test_no_rebuild.py
# identity vs a recorded reference (91 entries; CROSS_LABEL names this run's record)
BRINGUP_CHUNK=5120 CROSS_LABEL=<label> CROSS_REF_LABEL=bt_cc1_5120 $SR models/demos/deepseek_v41_flash_d_p/tests/test_cross_branch.py

# "What is the capital of France?" -> Paris, on the device model (no server)
$SR models/demos/common/bringup/tests/test_smoke.py
# the full 56k prefill, all 11 chunks on device
DS41_ENGRAM_TABLE=resident BRINGUP_RUNG=s56320 $SR models/demos/common/bringup/tests/test_ladder.py
```

- **Determinism** (bit-identical repeats) outranks everything. The framework adds it to every model-level gate
  (`core/gate.py with_determinism`, `testing/model_determinism.py`) and runs it in a fresh process, once per accept gate;
  `tests/test_determinism.py` adds the `DECODER_SKIP=decode` sequence the serving runtime takes.
- **Walls.** `test_skip_positions.py` measures its own clean walls (above). For the framework's single-position
  profile (`test_profile.py`) only `BRINGUP_PROFILE_WALL=1` runs give clean walls (the gate splits profile and wall).
- **Box check:** `models/demos/common/bringup/tests/test_box.py` once after a reboot.
- Matmul config sweeps: `tests/perf/test_matmul_sweep.py` (capture, then `-k test_sweep_card` in parallel single-card
  processes, `P23_SHARD=i/N`; resident runner stopped first). Two recipes in its docstring: the 5,120 one
  (`P23_WIDE=1` -> `GALAXY160` / `GMM160`) and the 8,192 one (`P23_EXACT=1` -> `GALAXY256` / `GMM256`).

**Serving runner (tt-d-gen).** The serving-contract tests drive the model with the real tt-d-gen engine
(`serving.server_repo` in the spec: `/scratch/$USER/tt-d-gen-dsv4disag`, `jazpur/dsv4-disag` at `05e48380113`).
Build: `./build_dgen.sh --bindings --blaze --no-kvm-client` (unverified for this checkout), or the `dgen-build` agent
(`models/demos/common/bringup/agents/dgen-build.md`). Check: `python -m models.demos.common.bringup.testing.dgen_engine find`.

```bash
T=models/demos/deepseek_v41_flash_d_p/tests/bringup/contract
$SR models/demos/common/bringup/tests/test_contract.py
for t in test_kv_layout test_adapter_acks test_runner_contract test_runner_smoke test_runner_dsv4disag test_cache_starts; do
  BRINGUP_CHUNK=5120 $SR $T/$t.py || break; done
```

## 6. Accuracy

There is no fixed bar. Every gated metric has a limit of `e2e.calib` (2.0) x the official reference's own drift
from full precision. The golden is the fp32 reference; the drift comes from the bf16/fp8/fp4 reference
(`<rung>-official`, `drift-<rung>.json` beside the golden). Code: `testing/e2e_limits.py`, `reference/drift.py`.

| Metric | Meaning |
|---|---|
| `err_layer_L00..L39` | per-layer output rel L2 (`pcc_layer_*` is diagnostic only) |
| `err_state_<cache>_L*`, `overlap_state_*` | the served caches: window_kv, compress_kv, index_k, topk_idx (overlap), candidates, engram_tail |
| `err_final_hidden` | final norm output rel L2 |
| `top5_overlap`, `top1_match`, `pcc_logits_tail` | token-level agreement of the last rows' logits |
| `determinism_*` | bit-identical repeats (== 0) |

- Rungs: `s10240`, `last` (golden 51k prefix + 1 chunk, the accept check), `s56320` (the full 56k).
- Owner rule: bit-identity to the previous code is not a criterion; a change may move rounding (e.g. a matmul's fp32
  summation order, DS41-390) as long as every limit holds and repeats are exact.
- Identity checks (`tests/test_cross_branch.py`): a change that claims identical bytes is checked against the current
  references `bt_cc1_5120` / `bt_cc1_8192` (91 entries each; VX.1 / VX.1P: 0 differ, repeat 0).
- The precision policy is realistic precision only: there is never a max-precision device run
  (`models/demos/common/bringup/README.md`, "Switches"; the spec's `agents.rules`).

## 7. The PD serving hand-off (prefill → decode)

Prefill (this model, tt-metal) computes the prompt's caches. tt-d-gen's KV Manager copies ("migrates") them to the
decode machine (tt-blaze). Both sides publish a KV address table; tt-d-gen moves the records between them.

| Document | What |
|---|---|
| `models/demos/deepseek_v41_flash_d_p/bringup/serving_contract.md` | How tt-d-gen drives prefill: input, chunk header, served caches, acks; the `PREFILL_END=cap` and `DECODER_SKIP=decode` contract changes |
| `models/demos/deepseek_v41_flash_d_p/bringup/migration_configs.md` | The served config table (v3, generated from the code): per config the layers, record bytes, entry counts, cap rule, open points |

What is served (config names as tt-d-gen uses them): `0_window_kv` (layers 0-39, a 128-row snapshot at cap),
`1_compress_kv_r2` / `2_index_k_r2` (layers 2, 8, 14), `3_compress_kv_r1` / `4_index_k_r1` (layer 20; layers 24, 28, 32,
36 as aliases of 20's index rows). Compressed KV is served as 320-byte bfloat4_b row records (`COMPRESS_KV_SERVED=bf16`:
bf16 rows); index keys as fp8 192-byte rows.

- Set `DS41_RELOAD_REPLICA_MAP` to the file emitted by Blaze's `--kv-replica-map` for the same reload ring.
  This selects only the physical writers for each history. Each writer aliases its producer's slab, independently
  for compressed KV and packed index keys. The window snapshot still has a row for every decoder. Table creation
  checks config order, token units, byte counts and producer IDs. Leave the variable unset for the original table.
- `DECODER_SKIP=decode`: prefill stops at P = (N - 128) // 64 x 64 and never runs layers 21-39; decode runs [P, N)
  itself. The chunk header carries `global_write_start` (encoder replay below it). Under it layers 20-39's snapshot
  records are not written.
- tt-d-gen `jazpur/dsv4-disag` @ `05e48380113` implements this contract: stop P = `decode_prompt_start`,
  `global_write_start` = the record's `cached_prefix`, replay from `cached_prefix - 128`, and the prompt's previous
  token ids (`prefill_token_window`) for the engram tail. That engine marks no chunk last, so the model runs
  `DECODER_SKIP=decode` for it. Tested end to end by `tests/bringup/contract/test_runner_dsv4disag.py` (DG.1,
  `results/DG.1_report.md`).
- The bounded-replay path is stateless given the served caches and the header's ids (`tests/test_stateless.py`, ST.1);
  the steady path still reads the slot's carries.

## 8. Known issues

Model lessons: `models/demos/deepseek_v41_flash_d_p/bringup/known_issues.md` (DS41-n entries; long forms in
`known_issues_detail.md`); shared ones: `models/demos/common/bringup/knowledge/known_issues.md`. Read them before
changing anything. The ones that bite most often:

- Every device open can leak host RAM in the driver until a reboot (up to ~27 GiB an open; ~90 GiB over two days of
  runs on 12-03 .. 12-05). Check `free -g` before full-model loads; section 10 has the hand-off line.
- Isolation tests must reach the changed code (F339, section 9): a packed path that only runs at long histories is
  covered only by the engine-forced runs, not by the default fast tier / deep sweep.
- Ladder A/Bs put the same text in every segment: they cannot catch cross-request leakage.
- New kernels hung the box: bounded waits, every awaited semaphore signalled, NOC writes inside buffers, fabric
  payloads <= 6,208 B, smallest shape first.
- Random test inputs hide a summation-order change in bfp8 matmuls (DS41-390): confirm matmul config changes on a real
  chunk.
- The sparse_sdpa row_bfp4 H=32 cases do not build (SFPI internal compiler error; owner-waived in the spec's
  `fork_waivers`; H=64 on the 8x4 builds).

## 9. Operating the bring-up

**Read first:** `models/demos/common/bringup/README.md` (how-to, task ids, gates, exit codes, resident runner).
Skills: `models/demos/common/bringup/skill/{bringup,rebase-bringup,bringup-fork-op,bringup-fork-tests}/SKILL.md`;
link them into `~/.claude/skills/`. Agent definitions: `models/demos/common/bringup/agents/`; link them into
`~/.claude/agents/`.

**The ledger** (`models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/`):

| File | What |
|---|---|
| `tasks.yaml` | each task's brief, allowed `paths`, `gate.cmd` + `metrics`, A/B env. Escape `'` as `''`, validate after every edit, keep it under 500 KB |
| `approvals.yaml` | the owner's approvals; any edit to what was approved voids it |
| `state.chunks/`, `state_metrics.chunks/` | verdicts and metrics |
| `results/<task>.json`, `results/<task>_*.md` | the gate's metrics; reports (latest: `HANDOFF_20261205.md`, `FIX_engine_isolation_report.md`, `PK.1_report.md`, `PK.2_report.md`, `EG.1_report.md`, `OP.2_report.md`, `DT.1_report.md`; the MB.* reports in `MB_ledger/`). Ladder jsons over 500 KB (`PL.1.json`, `PL.3.json`, `PL.5.json`) stay uncommitted on the node |
| `supervision.md` | the overseer's log, newest at the end: read its tail first |
| `HANDOFF_20261119.md` | the working rules (fast iteration, owner rules) and packing facts |
| `spec.yaml`, `overseer_tools/` | box, paths, limits, waivers, serving; the overseer's launcher scripts and `node_env.sh` (node-specific) |

**The orchestrator** (runs agents, measures A/B, runs gates, commits):

```bash
B="python -m models.demos.common.bringup"; O="python -m models.demos.common.bringup.orchestrator"
$B status --spec $S                         # the ledger
$O run|resume --spec $S [--until <task>] [--attempts 3]   # --until runs a task and its deps, then stops
$O pause --spec $S                          # stop before the next task
$O decide --task <T> --accept|--reject|--rerun --spec $S   # a perf pick, from its A/B table
$O measure --task <T> --part <run> --spec $S               # one measurement (e.g. determinism, last)
$B gate <task> --spec $S [--check | --unit U | --continue | --status | --no-commit | --commit-only]
```

- **A/B accept flow (perf picks).** An agent makes the change behind a call-time switch; the orchestrator measures off
  and on in one load and stops with exit code 3; the decision follows the owner's rule (a device win with every gate
  unit passing is accepted); the accept gate (switch default flipped) runs accuracy on all 40 layers plus fresh-process
  determinism, the ladder and the cold no-rebuild check, then commits. Exit codes: 0 done, 3 waiting, 1 stopped.
- **Isolation rule (F339, `models/demos/common/bringup/dev/BREADCRUMBS.md`).** Isolation / prompt-leakage tests declare
  themselves with `ISOLATION_TEST` (DS41: `tests/packed/test_packed_fast_tier.py`, `test_packed_deep_sweep.py`, both
  with their `*_engine` tests, and `tests/test_stateless.py::test_stateless`). A gate whose task changes the model's
  `tt/` or `ttnn/ttnn/bringup/ds41/` traces the changed Python files during its isolation units and FAILS when a changed
  function is not reached or no isolation unit runs. A C++ change names its Python entry (`isolation_reach`). Owner
  waivers only (`tests.isolation_waivers`). Traced tests run up to ~2x slower on host Python.
- **Logs:** `/scratch/$USER/bringup/deepseek_v41_flash_d_p/runs/galaxy_8x4-full/run1/` (`orchestrator.log`,
  `logs/<task>.log`, `agents/*.jsonl` (large: extract the last message with a script), `ab/<task>/table.md`).
- **Never edit `tasks.yaml` or `approvals.yaml` while a task runs** (write the change as a patch outside the tree and
  apply it at the next stop), and never switch branches while any orchestrator process is alive (check `ps`, not only
  the log).
- Run measurements yourself on the resident runner; agents only for code changes (they submit to the runner too).

## 10. Rules and pitfalls

**Device**
- Before every device run check that nobody holds a chip: `fuser /dev/shm/TT_UMD_LOCK*` prints nothing when free.
- Run on the device only through `scripts/run_safe_pytest.sh` (`--run-all --no-precompile`) or the resident runner.
  One device job at a time, never next to a running orchestrator.
- Never wrap a device command in `timeout`: the safe runner detects hangs, collects triage and resets the box.
- Reset only with the safe runner's `recover-hosts` (`scripts/lib/tt_device_pool.sh`) or `tt-smi -glx_reset`. **Never
  `tt-smi -r`** on a Blackhole Galaxy. By hand: `HOSTS=$(hostname) recover-hosts --skip-mpi-stress-test --skip-sys-triage`
  in `bash -ic` (add `--skip-reset` for a box check). sys-triage's `tt-fw-terminal` step took the host down twice.
- Never loosen a limit to make a test pass. No fork regression suites on the 8x4: run the tests you add and the
  model-level checks.
- If `/tmp/tt-device.lock` is a stale file of another user, point `TTPOOL_LEGACY_LOCK` / `TTPOOL_LEGACY_DIRTY` at files of
  your own (`node_env.sh` does).
- If commits fail in pre-commit ("No module named pip") after a killed job: `pre-commit clean`, `pre-commit
  install-hooks`, clear `~/.cache/virtualenv` (caches only).

**Host RAM**
- The framework refuses a device open when MemAvailable minus the expected load (~215 GB, `BRINGUP_HOST_MEM_LOAD_GB`)
  leaves less than `BRINGUP_HOST_MEM_RESERVE_GB` (default 40 GiB, `core/hostmem.py`); the refusal is an infrastructure
  stop, not a failure.
- Owner hand-off line: stop and hand off for a node reset when the RAM available with the model held falls to
  20-30 GB. Until then keep going: restart the orchestrator with `BRINGUP_HOST_MEM_RESERVE_GB=25` when the default
  reserve refuses a run.

**Owner rules (binding)**
- Fast iteration first: never load what you do not need (CPU, one layer, layers 0-20, the full 40 only in the accept
  gate); write the one-line reason before any full load.
- Do not break tt-d-gen compatibility (served caches, formats, addresses, acks, chunk header, the engine's device
  input). The model does not know the next chunk: no per-prompt precompute, no extra host round trips.
- Serving never rebuilds: every position-, slot- or layout-derived value is a runtime value. No per-chunk table is
  derived on the host.
- A perf-only change that breaks correctness exposes a bug: investigate it, never just reject it.
- Perf picks: order the queue by expected saving; starting a pick expected to save < ~1 ms a chunk needs the owner; a
  solid >= ~0.5 ms win on a finished pick is accepted; queue the in-rules variant before parking a fix for the owner.

**Known failures and waivers** (the galaxy spec's `tests:` section): `unit_waivers` (tt-d-gen's fixed 0.99 window-KV
rule fails by rounding on a few layers; the gated rel-L2 checks pass), `fork_waivers` (SFPI ICE cases), per-step
`waivers` with their reasons. The Galaxy cannot run 2x2 / 1x4 submesh fork cases; those go to a QuietBox
(`bringup/REBASE_STATUS.md`).

**Open items:**
- WD.1 (running): where a chunk's 10-12.5 ms of wall over device time goes in every packing and history (10-13 % of a
  chunk, the largest item outside the MoE), plus a per-op breakdown of the largest non-MoE device sections; ranked picks.
- `origin/main` moved (`d0124b720f4`): the next rebase (`rebase-bringup` skill).
- FIX.11 (layer 0 attention precision vs the reference), FIX.13 (DS41-141, window-KV rise): TODO, not queued.
- `DECODER_SKIP` stays `off` until the owner decides. Packed serving waits for tt-d-gen's segment support (section 12).
- known_issues DS41-489 / DS41-490 need their corrections (region switches are tt_metal's load / clear calls; the tails
  region is ~0.21 ms device) at the run-end knowledge curation.

## 11. Where things are

Repo paths relative to `models/demos/deepseek_v41_flash_d_p/` unless absolute.

| Path | What |
|---|---|
| `DEEPSEEK41_README.md` (repo root) | this file |
| `tt/model.py`, `tt/*.py` | the all-device model (`TtDS41Model`) and its steps |
| `tt/settings.py` | every switch, with its default and its why |
| `tt/mm_configs.py` | matmul program configs (`GALAXY160`, `GMM160`, `GALAXY256`, `GMM256`, the rule) |
| `tt/runners/adapter.py`, `tt/runners/kv_contract.py` | the tt-d-gen prefill adapter and the served KV table |
| `tt/moe_block_v2_adapter.py`, `tt/moe_block/` | the MoE block's adapter and Python side (C++: `ttnn/ttnn/bringup/ds41/moe_block`) |
| `tt/gather_engine.py`, `tt/single_gather.py`, `tt/gather_hide.py` | the device-side gather engine, its single-path use, the gather-hide regions |
| `reference/` | CPU reference (`ds41_ref.py`, `hf_oracle.py`, `kernels.py`, `weights.py`, `packed_ref.py`) |
| `tests/test_skip_positions.py`, `tests/test_no_rebuild.py`, `tests/test_determinism.py`, `tests/test_cross_branch.py`, `tests/test_stateless.py`, `tests/fresh_common.py` | perf ladder, no-rebuild check, determinism, identity, stateless replay, fresh-traffic helpers |
| `tests/bringup/contract/` | serving-contract tests |
| `tests/bringup/test_c_*`, `test_swap_*` | frozen per-step component and swap tests |
| `tests/perf/` | probes and sweeps (`test_matmul_sweep.py`) |
| `bringup/ledgers/galaxy_8x4-full/` | the 8x4 run: spec, tasks, approvals, state, results, supervision.md, hand-offs |
| `bringup/known_issues.md`, `repo_map.md`, `BREADCRUMBS.md`, `opportunities.md` | knowledge files (BREADCRUMBS: append-only, one section per task attempt) |
| `bringup/serving_contract.md`, `bringup/migration_configs.md` | the PD contract and served table |
| `bringup/spec.yaml`, `bringup/tasks.yaml`, `bringup/plan.md` | 2x2 seed run and sharding plan |
| `models/demos/common/bringup/` | the framework: `README.md`, `resident.py`, `orchestrator.py`, `core/isolation.py`, `tests/`, `testing/`, `knowledge/perf_guide.md`, `dev/BREADCRUMBS.md` (F-rules) |
| `ttnn/ttnn/bringup/ds41/` (`ttnn/ttnn/bringup/INDEX.md`) | the model's forked ops (`ttnn.bringup.ds41.*`) |
| `scripts/run_safe_pytest.sh` | the only direct way to run on the device |
| `/scratch/$USER/bringup/deepseek_v41_flash_d_p/{hf_full,golden_full,tt_cache,runs}` | node-local checkpoint, mirrors, run dirs |
| `/data/dnijemcevic/bringup/deepseek_v41_flash_d_p/{golden_full/galaxy_8x4,tt_cache}` | shared masters: goldens and weight cache |

## 12. 8,192-token chunks: single and packed (experimental showcase)

Not the default: the 5,120 single request (sections 1-11) is. Packed prefill waits for tt-d-gen's segment support (its
packer must send chip-aligned segments, `PACKED_RULES.md`). Packed prefill (continuous batching): one 8,192-token chunk
(256 rows a chip) carries several requests ("segments"), each continuing its own slot's served history. Design:
`models/demos/deepseek_v41_flash_d_p/bringup/PACKED_DESIGN.md`; binding owner rules for every packed task:
`bringup/PACKED_RULES.md`; the tt-d-gen ask: `bringup/drafts/tt_d_gen_packed_ask.md`.

### 12.1 What the packed path is

- **Chip-aligned lanes** (the one packed path): each segment owns a contiguous run of whole chips (starts, lengths and
  splits multiples of 256 rows; last chip padded; 1-32 chips a segment; up to 8 segments, `PACKED_SEGS_MAX`). Rows of
  two requests never share a chip. Ladder layouts (`tests/packed/ladder_common.py`): 1 x 8,192, 2 x 4,096, 4 x 2,048,
  4 x 1,792 + a 5th request's first 1,024 tokens (`4x1792s`), 2 x 1,536 + 4 x 1,280 (`6x1k3`), 8 x 1,024.
- Token-wise work runs once over all 8,192 rows; attention, compressor, indexer and sparse_sdpa run ONCE a layer with
  per-segment arguments (no row moves). Prefix-hit (replay) segments run in the same call; an unsupported layout raises,
  it never falls back to a slower path.
- Each segment's history and index keys are gathered only to the chips it owns (`tt/owned_gather.py`, `tt/owned_keys.py`).
  When the longest segment history is >= 393,216 (`GATHER_ENGINE_MIN_HIST`) the device-side gather engine sends them
  (`PACKED_GATHER_ENGINE=on`); shorter chunks use the gather plan.
- No host tables and no program builds per layout: the host uploads token ids + the chunk descriptor (per segment slot,
  start, length, write_start); every per-chunk table is derived on the device (`tt/glued_derive.py`, `tt/lane_rows.py`,
  the engine table via `GATHER_TABLE_SOURCE=device`).
- Serving entry: `tt/runners/adapter.py prefill_packed`. Code: `tt/packed.py` (descriptor, `GluedChunk`),
  `tt/packed_glued.py`, `tt/packed_device.py`; CPU reference `reference/packed_ref.py`.
- Single-request chunks (5,120 or 8,192) run the single-request path.

### 12.2 Switches (all in `tt/settings.py`)

| Switch | Default | What it does |
|---|---|---|
| `PACKED`, `PACKED_MOE`, `PACKED_GATHER_HIDE`, `PACKED_ATTN_ONECALL`, `PACKED_HOST_FAST`, `PACKED_LANE_BALANCE`, `PACKED_LONG_HIDE`, `PACKED_GLUED`, `PACKED_GLUED_ONECALL`, `PACKED_GLUED_DYNAMIC` | `off` | Select the packed path (call-time). Every packed gate and ladder sets them all `on` together with `POS_DYNAMIC=on` (the env `$PK` below) |
| `PACKED_SEGS_MAX` | 8 | Most segments a packed chunk holds (load-time: sizes buffers and programs) |
| `PACKED_WARM_CONT1` | `on` | Engine warm-up also covers a continuing, non-aligned one-segment chunk |
| `PACKED_SEG_WRITES`, `PACKED_GLUE_BATCH` | `multi` | Per-segment served writes, history packs and index-key decodes as one targets call each |
| `PACKED_SNAPSHOT_SEND` | `once` | The window snapshot fan-out once a chunk for every segment (`layer_send` kind `SNAP_ONCE`); same bytes on every chip, contract kept |
| `PACKED_REGION_PREP` | `ahead` | The first gather plan and packs made before layer 0 is queued; owned sends' geometry cached |
| `PACKED_GATHER_ENGINE` / `GATHER_ENGINE_MIN_HIST` | `on` / 393,216 | The gather engine for chunks whose longest segment history reaches the threshold |
| `HIST_OWNED_LINKS` | `2` | Fabric links a direction of the owned history send (load-time) |
| `GLUED_CARRY_CHIPS` | `on` | The glued window send copies a segment's carry / ring pieces only to the chips that read them |
| `MOE_HEAD_ORDER` / `MOE_SHARED_OWNER_MOVE` | `packed` / `fused` | Free MoE head order on packed chunks; the shared expert's owner-row move inside the ds41 moe_tail (bit-identical) |
| `MM_TUNED256` | `on` | The 8,192-chunk matmul re-sweep (`GALAXY256` / `GMM256`), single and packed (`packed` = packed chunks only) |
| `INDEXER_BLOCK_SELECT_MIN_PACKED` | `auto` (196,608 keys) | Block-select threshold for packed chunks |

### 12.3 Tests and ladders (from the PL.5 / PL.5S, DS.Z8 and FIX.50 gates)

```bash
PK="DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on DS41_PACKED_HOST_FAST=on \
DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on DS41_PACKED_GLUED_ONECALL=on \
DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
L=51200,131072,139264,262144,524288,786432,1024000
M=models/demos/deepseek_v41_flash_d_p/tests

# accuracy at 8192 (40 layers, vs the reference limits; from 0 and last)
BRINGUP_CHUNK=8192 $SR $M/packed/test_chunk8192_reference.py
# single 8192 ladder (served entry + private); packed ladders, one packing a run (the gate chains them)
BRINGUP_CHUNK=8192 $PK SKIP_ENTRY=both SKIP_POS=$L $SR $M/test_skip_positions.py
BRINGUP_CHUNK=8192 $PK LADDER_POS=$L LADDER_CASES=4x2k $SR $M/packed/test_packed_walls.py   # 1x8k 2x4k 4x2k 4x1792s 6x1k3 8x1k
# cold strict no-rebuild on every layout (single8192, one4k, one1600, lanes4x2k, lanes4x1600s, lanes6mix, lanes8mix, lanes8x1k, lanes2x3k)
NO_REBUILD_PACKED_STRICT=1 BRINGUP_CHUNK=8192 $PK $SR $M/test_no_rebuild.py
# isolation (ISOLATION_TEST): no cross-request leakage, bit-exact vs prompt-by-prompt; each file runs the shipped default
# AND the engine forced on (*_engine, GATHER_ENGINE_ALWAYS=on). Fast tier 26 segments, deep sweep 484
BRINGUP_CHUNK=8192 $PK $SR $M/packed/test_packed_fast_tier.py
BRINGUP_CHUNK=8192 $PK $SR $M/packed/test_packed_deep_sweep.py
BRINGUP_CHUNK=8192 $SR $M/test_stateless.py
# identity vs the 8192 reference
BRINGUP_CHUNK=8192 CROSS_LABEL=<label> CROSS_REF_LABEL=bt_cc1_8192 $SR $M/test_cross_branch.py
```

Ladder method (`tests/packed/ladder_common.py`): every segment of a packed chunk sits at the same history; steady and
resumed (128 replay rows a segment); wall = median of 10 timed runs after the real previous chunk, program-cache misses
refused; tok/s = new tokens / wall.

### 12.4 Latest results (ledger `results/`)

New tok/s (new tokens / wall), layers 0-20, agentic_cc, `DECODER_SKIP=decode`. Single 8192: PL.5S (served entry,
`results/PL.5S.json`, `eee260e6c97`); packings: PL.5 (`results/PL.5.json`, `e0cfb7a6127`), 2026-12-04. DT.1, FIX.50 and
the later commits do not move them (VX.1P: identical bytes). Resumed = 128 replay rows a segment, fewer new tokens a chunk.

| Case, k steady / resumed | 51,200 | 131,072 | 139,264 | 262,144 | 524,288 | 786,432 | 1,024,000 |
|---|---|---|---|---|---|---|---|
| single 8192 (served) | 89.6 / 86.5 | 88.9 / 85.7 | 87.6 / 85.1 | 86.1 / 81.3 | 81.6 / 78.8 | 73.3 / 71.9 | 71.4 / 68.7 |
| 1 x 8192 (packed path) | 92.0 / 88.3 | 88.0 / 87.4 | 90.9 / 87.3 | 85.2 / 82.1 | 82.4 / 81.0 | 75.0 / 71.9 | 72.0 / 70.0 |
| 2 x 4096 | 89.4 / 86.6 | 88.4 / 85.4 | 88.1 / 86.1 | 84.5 / 81.6 | 80.4 / 78.0 | 73.5 / 70.6 | 70.6 / 69.3 |
| 4 x 2048 | 87.5 / 82.8 | 87.8 / 82.8 | 85.7 / 81.9 | 83.8 / 78.9 | 79.2 / 74.0 | 72.6 / 69.1 | 70.7 / 66.0 |
| 4 x 1792 + 1024 | 87.6 / 81.1 | 88.1 / 81.2 | 87.0 / 79.9 | 84.0 / 78.1 | 79.8 / 73.2 | 72.9 / 66.7 | 70.0 / 64.9 |
| 2 x 1536 + 4 x 1280 | 86.2 / 78.2 | 87.4 / 79.6 | 86.3 / 78.8 | 84.0 / 76.4 | 78.6 / 71.5 | 71.7 / 65.4 | 69.0 / 62.8 |
| 8 x 1024 | 85.7 / 74.0 | 86.7 / 75.6 | 86.5 / 75.8 | 83.0 / 72.8 | 77.9 / 68.8 | 70.6 / 61.8 | 67.1 / 58.9 |

- Steady device ms, single 8192 served: 78.5 at 51,200, 80.1 at 139,264, 89.2 at 524,288, 100.5 at 1,024,000; 4 x 2048:
  79.3, 81.9, 92.0, 104.7; 8 x 1024: 82.2, 82.1, 93.1, 109.8.
- Every packing pays 10-13 ms of wall over device time in most cells (PL.5 `host_exposed_ms`, 8.4-14.5 overall), flat
  in segments and history: WD.1 investigates it.
- Private-state single 8192 (continuity): 92.3k / 93.0k / 83.7k / 70.9k steady at 51,200 / 139,264 / 524,288 /
  1,024,000.
- For comparison, the 5,120 single request (section 3): 77.8k / 75.7k / 72.6k / 64.7k at the same histories.
- Owner target (`PACKED_RULES.md`): 4 x 2k over ~139k >= 67k new tok/s: met (85.7k).
- Accuracy (8,192 chunk, 40 layers): err_final_hidden 0.1338 / limit 0.2422 (last), 0.1387 / 0.2586 (from 0); top-5
  1.0; determinism max abs diff 0.0; cold strict no-rebuild PASS on every layout; fast tier and deep sweep 0
  mismatches with the shipped default and with the engine forced on (FIX.50).

### 12.5 Ledger state

- `tasks.yaml` holds this branch's tasks; the MB.* tasks of the separate model_bringup line are in
  `results/MB_ledger/tasks_MB.yaml` (read-only).
- Owner item: no state in the serving path. `tests/test_stateless.py` (ST.1) shows the bounded-replay path serves
  without the slot's carries; the steady path still reads them.
- Serving needs tt-d-gen's packer to agree to 256-aligned segments (`PACKED_RULES.md`).
- The gather engine's thresholds stay 393,216 (packed) / 917,504 (single, chunk >= 8,192): a cheaper engine does not
  pay below them (EG.1), and the engine always on costs 4 x 2k +1.0..+1.7 ms wall (EA.1, `GATHER_ENGINE_ALWAYS=off`).
