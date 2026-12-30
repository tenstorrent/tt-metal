# Galaxy Field Diagnostic Coverage: model tier rule book

FDC model tier: one Blackhole galaxy, one command, 3 model tests (a GLM-5.3 two-layer stage, two Kimi-K3.1 single
layers), each as collect, smoke or soak, under one load pattern: average (default), hot-chip or hot-ubb.

| item | value |
|---|---|
| branch | `mbezulj/fdc-model-soak` (from `main` @ `d5fc245c609`, 2026-12-24 12:09 CET) |
| runner | `tests/fdc/model_tier/fdc_model_runner.py` |
| shipped config | `tests/fdc/model_tier/config.json` |
| model code | imported from `models/`, never edited there |
| weights | random init, seeded. No checkpoint, no weight cache, no Weka |
| scope | single galaxy only. Hardware gates and matmul ND are in the exabox health check, not here |

## Tests

Never a bare layer number: always the model name with it.

| test key | test | stresses | E / top-k | indexer control |
|---|---|---|---|---|
| `glm-5.3-l6-l7` | GLM-5.3-L6-L7 | one pipeline stage: layer 6 DSA with own indexer + MoE, layer 7 DSA with shared indexer (reuses layer 6's top-k) + MoE | 256 / 8 | crafted hidden-state inputs into layer 6, prefix 527,360 |
| `kimi-k3.1-l1` | Kimi-K3.1-L1 | KDA linear attention + LatentMoE | 896 / 16 | none (no indexer, no prefix) |
| `kimi-k3.1-l3` | Kimi-K3.1-L3 | gated DSA + LatentMoE | 896 / 16 | crafted inputs, prefix 527,360 |

- MoE load for all 3: router score bias. The test overrides `state_dict["gate_weights"]["e_score_correction_bias"]`
  before the first MoE head build (GLM-5.3-L6-L7: both gates). Never from a weight cache entry.
- GLM-5.3-L6-L7 is built as production builds a stage: `TtPrefillTransformer`, first layer 6, 2 layers, not first
  rank, not last rank. Both layers hold one draw of routed + shared experts; each has its own gate and attention.
  MoE counts = layer 7 (the MoE block's last call); indexer picks = layer 6's top-k.
- Indexer picks drive KV dispatch only from a chunk start at or past the model's cutoff: GLM-5.3 168,960
  (= 165 x 1024), Kimi-K3.1 256,000. So the chunk starts at `tests.<key>.prefix_tokens` 527,360 (about half the 1M
  context) over a synthesized, seeded random KV and index-K prefix; cache `kv_cache_rows` 532,480. The prefix is not
  prefilled. Production cutoffs: every indexer layer dispatches (GLM-5.3 layer 7, a shared layer, from any start).

## Modes

Step key = `<test>:<mode>`, e.g. `kimi-k3.1-l3:soak`. 9 steps in all.

| mode | what runs | default length (config.json) | device? |
|---|---|---|---|
| `collect` | pytest `--collect-only` of the exact id, config check, load plan on CPU | `modes.collect.timeout_s` 300 s | no |
| `smoke` | traced; PCC vs CPU reference on iteration 0 (`kimi-k3.1-l1` only); every iteration bit-exact vs iteration 0; load check on iteration 0 | `modes.smoke.duration_s` 300 s | yes |
| `soak` | traced; iterations until duration; PCC on iteration 0 (`kimi-k3.1-l1` only); every iteration bit-exact vs iteration 0; load check on iteration 0 and last | `modes.soak.duration_s` 3600 s | yes |

- The 3 steps of a mode run one after the other. A full soak run is >= 3 h.
- Every device step: collect gate first (all selected ids must collect), then reset (`config.json` `reset`,
  `tt-smi -glx_reset_auto`) before each step.
- Step 0, once, before the first device step: fabric probe (section 05), then chip map. The chip map: reset; on 4x4
  bind the tray half; the first selected device test runs with `FDC_MODE=map`, opens the mesh, writes
  `<run dir>/chip_map/chip_map.json` and returns. `status.json` `chip_map` = {`status` ok|failed, `reason`, `log`, `map`}.
- After every device step, its own `chip_map.json` must equal step 0's (same bdf, tray, asic per mesh coord), else
  the step FAILs `chip map differs from step 0: ...`.
- Traced, as production: a `SubDeviceTraceController` is set on the model before the eager passes; two eager
  forwards, capture through the controller, then iteration 0 = the first replay. Sparse-MLA overlap on (model
  default `auto`): the capture splits into segments at sub-device manager load and clear (`FDC note
  trace_segments=N`). The forward reads slot, start and end from device metadata only. Replays run back to back,
  the last one synced.
- Not as production: no per-layer acks; no next-chunk metadata rewrite (the chunk stays fixed, so iteration 0 stays
  the reference); Kimi-K3.1 runs one layer; two eager passes before capture.
- No CPU reference with a prefix: indexer tests check bit-exact output over consecutive iterations only.
- Clocks: `duration_s` counts from the start of iteration 0 (setup, prefix load, warm-up and capture excluded);
  `timeout_s` counts from pytest launch (reset excluded).
- `determinism_reps` (smoke, 3) = minimum number of iterations after iteration 0, run even if `duration_s` has elapsed.
- Runner -> pytest: exact node id from `config.json` `tests.<key>.id` (no `-k` / `-m`), plus env `FDC_MODE
  FDC_DURATION_S FDC_DETERMINISM_REPS FDC_PROGRESS_S FDC_LOAD FDC_HOT_CHIP FDC_HOT_UBB FDC_HOT_BIAS FDC_SEED FDC_STAGE
  FDC_PREFIX_TOKENS FDC_KV_CACHE_ROWS FDC_INDEXER FDC_HOT_ASIC FDC_HOT_TRAY FDC_OUT` (`FDC_OUT` = step dir).
- Metal env set by the runner: `TT_METAL_OPERATION_TIMEOUT_SECONDS` (= `hang_secs`) and
  `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` (tt-triage hook), as `tests/didt/runner/steps.py:226-238`
  `triage_env`; on 4x4 and sub-torus also `TT_VISIBLE_DEVICES` and `TT_MESH_GRAPH_DESC_PATH`. Values from your shell are dropped.

## 00 Repo setup

- Build only on the CPU build sandbox (skill `sandbox-build`). Never on slurm-login, never on a galaxy.
- Checkout on `/data`, own `python_env` (never a symlink to another checkout's).

```bash
# on the build sandbox, inside tmux
cd /data/<user>/<checkout>
git fetch origin && git checkout mbezulj/fdc-model-soak
git submodule update --init --recursive
export CCACHE_DIR=/data/<user>/.ccache UV_PYTHON_INSTALL_DIR=/data/<user>/uv-python UV_LINK_MODE=copy
export SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0  # NFS checkout on the sandbox
[ -d python_env ] || ./create_venv.sh --python-version 3.10 --bundle-python --env-dir "$PWD/python_env" --force </dev/null
source python_env/bin/activate
./build_metal.sh -c                       # -c = ccache, always
```

- Check: `sandbox-build` skill `check_checkout.sh <checkout>`; every line PASS.
- Interactive = inside a galaxy-sbatch `--pty` job or a reservation on the node. Never a bare ssh to an unallocated
  galaxy (`ci-provisioner` takes idle nodes).
- On the galaxy: run from the repo root, `python_env` active, inside tmux, console log on `/data`:

```bash
tmux new -A -s fdc
cd /data/<user>/<checkout> && source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
FDC=tests/fdc/model_tier
LOG=/data/<user>/logs/fdc-$(hostname -s)-$(date +%Y%m%d-%H%M).log
```

## 01 Collect only

No device. Seconds to ~1 min. Run first after every pull or config change.

```bash
python $FDC/fdc_model_runner.py --co 2>&1 | tee $LOG                 # same as --mode collect
python $FDC/fdc_model_runner.py --list                               # steps and ids, then exit
```

- Takes the chip snapshot (exit 2 if it fails); opens no device.
- Pass: exit 0, 3 `<test>:collect` steps PASS, load plan printed (bias vector, placement, hot experts, expected
  per-chip share, prefix), `<test>_collect/load_plan.json` and `collect_gate.log` written.

## 02 Smoke

A few minutes per test (`modes.smoke.duration_s`, default 300 s). Default when no `--mode` is given.

```bash
python $FDC/fdc_model_runner.py 2>&1 | tee $LOG                      # 3 smoke steps, average load, 8x4
python $FDC/fdc_model_runner.py --mode smoke --only glm-5.3-l6-l7:smoke 2>&1 | tee $LOG
```

## 03 Soak

60 min per test (`modes.soak.duration_s`, default 3600 s). Run smoke first; soak only after smoke is PASS or WARN.

```bash
python $FDC/fdc_model_runner.py --mode soak --only kimi-k3.1-l3:soak 2>&1 | tee $LOG   # one test, 60 min
python $FDC/fdc_model_runner.py --mode soak 2>&1 | tee $LOG          # all 3 soak steps, >= 3 h, reservation only
```

- `--only`: comma-separated exact step keys; overrides `--mode`; keys of different modes may be mixed
  (`status.json` `mode` = the `--mode` value, or `custom` when `--only` spans more than one mode). `--skip` leaves
  keys out. Unknown keys -> exit 2 (as `tests/didt/didt_runner.py:102-105`).

## 04 Load patterns

One pattern per run; it applies to every selected step.

| pattern | flags | MoE | indexer (GLM-5.3-L6-L7, Kimi-K3.1-L3) |
|---|---|---|---|
| average (default) | `--load average` | zero bias, seeded random router weight | natural/random init inputs |
| hot-chip | `--load hot-chip --hot-chip R,C` or `--hot-asic TRAY,ASIC` | bias `load.hot_bias` (2.0) on that chip's experts, 0 elsewhere | all picks from KV on that chip |
| hot-ubb | `--load hot-ubb --hot-ubb U` or `--hot-tray TRAY` | bias `load.hot_bias` (2.0) on all experts of the UBB's 8 chips, 0 elsewhere | all picks from KV on the UBB's 8 chips |

- Crafted steering (GLM-5.3-L6-L7 layer 6, Kimi-K3.1-L3): hot-chip proven on CPU only; hot-ubb not yet proven on CPU.
  GLM-5.3 layer 7 reuses layer 6's top-k, so the same picks drive both layers.
- KV ownership is not expert placement: the chip at SP position `s`, TP position `t` holds KV stripe `s*TP + t` of
  each chunk. Every stage runs `sp_axis` 0: mesh `(r,c)` -> stripe `r*4 + c`.

```bash
python $FDC/fdc_model_runner.py --mode smoke --load hot-chip --hot-chip 0,0 2>&1 | tee $LOG
python $FDC/fdc_model_runner.py --mode soak --only glm-5.3-l6-l7:soak --load hot-ubb --hot-ubb 2 2>&1 | tee $LOG
python $FDC/fdc_model_runner.py --mode smoke --load hot-chip --hot-asic 3,5 2>&1 | tee $LOG   # tray 3, ASIC 5
```

- `R,C` = mesh coordinate (row, col) of the stage mesh. Default `load.hot_chip` = `0,0`.
- `U` = UBB index by mesh block. Default `load.hot_ubb` = 0.
- `TRAY,ASIC` / `TRAY` = physical position. The runner maps it to mesh coords from the step 0 chip map before any
  test runs and logs `load.hot_from` `physical` with the resolved `load.hot_mesh`. Use it for a suspect chip. Chip
  map failed -> every device step FAILs `physical hot target not resolved: <reason>` without running. A mesh target
  runs without the map.
- Ranges: 8x4 R 0-7, C 0-3, U 0-3; 4x4 R 0-3, C 0-3, U 0-1; sub-torus no `--hot-ubb` (use `--hot-tray`). TRAY 1-4,
  ASIC 1-8. Out of range, mesh and physical flags together, a physical target not on the stage's chips, or a flag not
  matching `--load` -> exit 2.
- Experts per chip (epc): 8x4 GLM-5.3 8, Kimi-K3.1 28; 4x4 and sub-torus GLM-5.3 16, Kimi-K3.1 56.
- Expert placement (random init): block chip `n = e // epc`. Every stage runs `sp_axis` 0: mesh `(n // 4, n % 4)`,
  row-major, checked on device on 8x4, sub-torus and tray half. The run logs it in `status.json` `load.placement`.

| stage | pattern | GLM-5.3 hot experts | Kimi-K3.1 hot experts |
|---|---|---|---|
| 8x4 | hot-chip (0,0) | 0-7 | 0-27 |
| 8x4 | hot-ubb U0 | 0-15, 32-47, 64-79, 96-111 | 0-55, 112-167, 224-279, 336-391 |
| 8x4 | hot-ubb U2 | 16-31, 48-63, 80-95, 112-127 | 56-111, 168-223, 280-335, 392-447 |
| 4x4 | hot-chip (0,0) | 0-15 | 0-55 |
| 4x4 | hot-ubb U0 | 0-31, 64-95, 128-159, 192-223 | 0-111, 224-335, 448-559, 672-783 |
| 4x4 | hot-ubb U1 | 32-63, 96-127, 160-191, 224-255 | 112-223, 336-447, 560-671, 784-895 |
| 4x4 sub-torus | hot-chip (0,0) | 0-15 | 0-55 |

UBB index by mesh block, `u = (row // 4) + (R // 4) * (col // 2)`, R = mesh rows:

```
8x4 (R=8)          col 0-1               col 2-3
  rows 0-3     U0  tray 1 (pinned)    U2  tray 2 or 3
  rows 4-7     U1  tray 2 or 3        U3  tray 4 (on galaxies measured)

4x4 (R=4)          col 0-1               col 2-3
  rows 0-3     U0                     U1
```

- 8x4 mesh (0,0) is tray 1 ASIC 1: the graph descriptor pins it. No other position is fixed.
- Trays 2 and 3 swap per galaxy. Never assume a tray: read it from the run (`status.json` `chips[]` and the
  step's chip-map line: mesh coord -> `dev bdf tray asic asic_id`).
- 4x4: which trays form the half is per galaxy. Read them from the run.
- Sub-torus: holds part of several trays, no whole UBB; `--hot-tray T` = its chips of tray T.

## 05 Stage

| stage | flags | chips | chunk | mesh |
|---|---|---|---|---|
| 8x4 (default) | `--stage 8x4` | 32 | 5120 | full galaxy, `sp_axis` 0, fabric from the probe |
| 4x4 | `--stage 4x4 [--half top\|bottom]` (default `top`) | 16 | 2560 | one tray half, [LINE, RING], `sp_axis` 0 |
| 4x4 sub-torus | `--stage 4x4-subtorus` | 16 | 2560 | [RING, RING], `sp_axis` 0 |

```bash
python $FDC/fdc_model_runner.py --mode smoke --stage 4x4 --half bottom 2>&1 | tee $LOG
python $FDC/fdc_model_runner.py --mode smoke --stage 4x4-subtorus 2>&1 | tee $LOG
```

- 4x4 narrows the galaxy the same way as `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:29-48`
  (`TT_VISIBLE_DEVICES` + `single_4x4_sp1_mgd.textproto`).
- Sub-torus narrows with `SUBTORUS_4X4_ENV` (`models/demos/deepseek_v3_d_p/tests/attn_res/model/harness.py:58-65`):
  `TT_VISIBLE_DEVICES` 2,3,6,7,...,30,31 + `single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto`. No binding file.
- Needs the per-host binding
  `models/demos/common/prefill/runners/topology_configuration/pipeline_prefill_request_intragalaxy_2rank_4x4.<host>.yaml`,
  written by `models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4 --out <run dir>` on an idle
  galaxy: nothing is written under `models/`. The runner generates it (as `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:37-39`): device work,
  after the reset, before the first 4x4 step. `--co` never generates it: a missing binding is a collect FAIL
  (`no 4x4 binding`).
- top = rank 0 = 8x4 mesh rows 0-3; bottom = rank 1 = rows 4-7; mesh row order inside a half comes from the topology mapper, read it from the chip map
  (`models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py:20-22`). Which physical chips that is comes from the
  file; the run logs it.
- Every stage runs `sp_axis` 0; the test logs it.
- Fabric probe, before the first device step: main's `test_fabric_availability.py` opens 8x4 on the whole galaxy with
  TorusXY, TorusX, TorusY and FABRIC_2D. 8x4 steps run on the first that opens, in that order (`FDC_FABRIC`); none
  opens -> every 8x4 step FAILs with the probe result. `status.json` `fabric` holds `opens` and `chosen`.
  `--fabric xy|x|y|2d` skips the probe. 4x4 keeps TorusX, the sub-torus TorusXY.
- 4x4 spreads experts over half the chips: per-expert load on a hot chip is lower than on 8x4.

## 06 Under SLURM

- Submit with the `galaxy-sbatch` skill. It adds `srun --propagate=NONE` and the `sg slurmusers` wrapper; without
  them the job gets `ulimit -u 512` and `tt-smi` reset fails with `Operation not permitted`.
- Every submit gets `--exclude=bh-glx-110-a01u02`. Use `--pty`: the reset needs sudo.
- `--cd` and `--venv` are absolute `/data` paths. Know the checkout's branch and HEAD before submitting.

```bash
# on the laptop (plugin cache); newest skill version
GS=$(ls -d ~/.claude/plugins/cache/galaxy-skills/galaxy-skills/*/skills/galaxy-sbatch/galaxy-sbatch.sh | sort -V | tail -1)
C=/data/<user>/<checkout>
FR='export TT_METAL_HOME=$PWD PYTHONPATH=$PWD; python tests/fdc/model_tier/fdc_model_runner.py'
bash $GS submit --any --exclude bh-glx-110-a01u02 --pty --time 00:30:00 --cd $C --venv $C/python_env -- "$FR --co"
bash $GS submit --any --exclude bh-glx-110-a01u02 --pty --time 02:00:00 --cd $C --venv $C/python_env -- "$FR --mode smoke"
bash $GS submit --any --exclude bh-glx-110-a01u02 --pty --time 02:00:00 --cd $C --venv $C/python_env -- "$FR --load hot-chip --hot-chip 0,0"
bash $GS submit --any --exclude bh-glx-110-a01u02 --pty --time 02:00:00 --cd $C --venv $C/python_env -- "$FR --load hot-ubb --hot-ubb 2"
bash $GS submit --any --exclude bh-glx-110-a01u02 --pty --time 02:00:00 --cd $C --venv $C/python_env -- "$FR --stage 4x4 --half bottom"
bash $GS submit --any --exclude bh-glx-110-a01u02 --pty --time 02:00:00 --cd $C --venv $C/python_env -- "$FR --mode soak --only kimi-k3.1-l3:soak"
bash $GS watch <jobid>
```

| mode | `--time` | why |
|---|---|---|
| collect | `00:30:00` | no device |
| smoke | `02:00:00` | 3 x `modes.smoke.timeout_s` (1200 s) + resets + step 0 + collect gate |
| soak, one test (`--only <test>:soak`) | `02:00:00` | 1 x `modes.soak.timeout_s` (4800 s) + reset (up to 3 x 600 s) + collect gate |

- Soak: one sbatch per test (`--only <test>:soak`); 3 soaks in one job (>= 3 h) hit the partition time limit.
- Own sbatch without the script: `srun --propagate=NONE` and `sg slurmusers -c '...'`, as in
  `tests/didt/didt_runner.py` header.
- Never cancel `ci-provisioner` jobs (fleet health check, ~10 min, may reboot the node). Wait or pick another node.
- Never cancel another user's job. `bash $GS cancel` only on your own.
- SLURM and the login node print UTC. Report times in CET.

## 07 config.json

Never edit the shipped `config.json` for a one-off. Copy it, edit the copy, pass `--config`.

```bash
cp $FDC/config.json /data/<user>/fdc-soak-2h.json      # edit, then:
python $FDC/fdc_model_runner.py --config /data/<user>/fdc-soak-2h.json --mode soak 2>&1 | tee $LOG
```

| to change | key | default |
|---|---|---|
| smoke length | `modes.smoke.duration_s` | 300 |
| smoke: min iterations after iteration 0, run even past `duration_s` | `modes.smoke.determinism_reps` | 3 |
| soak length | `modes.soak.duration_s` | 3600 |
| soak progress line interval | `modes.soak.progress_s` | 600 |
| step timeouts | `modes.<mode>.timeout_s` | collect 300, smoke 1200, soak 4800 |
| hang detection | `hang_secs` | 300 |
| reset before each device step | `reset.cmd`, `reset.tries`, `reset.timeout_s` | `tt-smi -glx_reset_auto`, 3, 600 |
| PCC floor (`kimi-k3.1-l1` only) | `thresholds.pcc_min` | 0.99 |
| hot share floor | `thresholds.hot_share_min` | 0.99 |
| average spread ceiling | `thresholds.avg_max_over_mean` | 1.5 |
| default load / hot chip / hot UBB | `load.pattern`, `load.hot_chip`, `load.hot_ubb` | average, [0,0], 0 |
| hot bias, seed | `load.hot_bias`, `load.seed` | 2.0, 1234 |
| default stage / half | `stage`, `half` | 8x4, top |
| prefix (chunk start) | `tests.<key>.prefix_tokens` | 527360 for glm-5.3-l6-l7, kimi-k3.1-l3; kimi-k3.1-l1 absent |
| KV cache rows | `kv_cache_rows` | 532480 |
| run-dir parent | `--out DIR` (CLI only) | `generated/fdc_model/` |

- Keep `timeout_s` > `duration_s` (soak: by at least the setup time).
- `status.json` `config` records path and sha256: a copied config is visible in the result.

## 08 Reading a run

- Run dir: `generated/fdc_model/LOG_YYYY_MM_DD_HH_MM_<host>_<commit>/`, one per invocation. Named in UTC (a
  deliberate difference from `tests/didt/didt_runner.py`, which uses the galaxy's local clock). `status.json`
  `start`/`end` are epoch seconds. Times printed in the terminal are CET.
- Top: `status.json` (rewritten atomically after every change: the only result) and `collect_gate.log`. Step 0 chip
  map dir `chip_map/`: `pytest.log`, `chip_map.json`.
- Per device step dir `<test>_<mode>/` (`:` -> `_`): `pytest.log`, `load.json` (requested vs achieved per chip),
  `crash_triage.csv` on HANG. Collect step dir `<test>_collect/`: `pytest.log`, `load_plan.json` (plan only).

| status | meaning |
|---|---|
| PASS | ran to duration, no hang, PCC >= `pcc_min` on iteration 0 (`kimi-k3.1-l1`), every iteration bit-exact vs iteration 0, load within target |
| WARN | clean (no hang, PCC ok where checked, bit-exact) but load missed target (hot share < `hot_share_min`, or average max/mean > `avg_max_over_mean`). Nothing else is WARN |
| FAIL | PCC < `pcc_min` (`kimi-k3.1-l1`), any non-bit-exact output, exception, collect failure, `timeout_s` hit before `duration_s`, dispatch timeout with an empty/missing triage CSV (reason `timeout, no triage data`), chip map differs from step 0, or physical hot target not resolved |
| HANG | dispatch timeout (`hang_secs`) with a non-empty tt-triage CSV only |
| SKIP / PENDING / RUN | not run / not started / running |

| exit | meaning |
|---|---|
| 0 | every selected step PASS or WARN |
| 1 | any step FAIL or HANG |
| 2 | config or usage error (unknown key, flag out of range), chip snapshot failed, or `chips[]` != 32; before any device work |

- A FAIL or HANG never stops the other steps.
- Collect gate failure: that test's `<test>:collect` step FAIL (reason `collect failure`); its device steps SKIP
  (reason `collect failed`); other tests' steps still run; exit 1.
- Step fields: `key status reason details log start end devices fallbacks` (`fallbacks` [] in v1) + `metrics`
  {`iterations duration_s pcc deterministic load_check`}.
- `load_check`: hot loads {`result moe_hot_share idx_hot_share limit`} (`idx_hot_share` only when the indexer is
  steered); average {`result max_over_mean limit idx_max_over_min`}. `result` = `ok` or `miss`.
  `idx_max_over_min` (average load, indexer tests: per-chip pick max/min) is info only: no threshold, never changes
  the verdict.
- Top block `load` {`pattern`, `hot_from`, `hot_chip` or `hot_ubb`, `hot_asic` or `hot_tray` (physical only), `hot_mesh`,
  `stage`, `half` (4x4 tray half only), `sp_axis`, `placement`}.
- Top block `chip_map` {`status` ok|failed, `reason`, `log`, `map`}: step 0's map, mesh coord -> `bdf tray asic`.
- `devices[]` entry: `dev bdf tray asic asic_id kmd hung mesh`; missing fields are omitted.
- Naming a chip: never a bare number. `dev` is run-local. Always `dev bdf tray asic asic_id kmd` + mesh `[r,c]`,
  from `devices[]` or `chips[]` joined on `dev` (skill `galaxy-chip-id`). Missing fields stay missing.
- HANG: read `crash_triage.csv` top-down (skill `tt-triage`).

## 09 Stop and flag

Stop the session, paste the block below plus the line's extra item into the team's workstream thread, and wait.
HANG or hardware failure: also a DIIM ticket (skill `file-diim-gwdt`).

| trigger | action / extra paste |
|---|---|
| any HANG | `crash_triage.csv` path, `devices[]` of the step |
| GDDR training failure, or `tt-smi` hangs | stop; ask for a node power cycle now; no retries; tt-smi output |
| reset fails | stop the run; reset output |
| collect fails (stale or renamed id) | failing key + pytest collect error (that test's device steps SKIP; others ran) |
| PCC FAIL (`kimi-k3.1-l1`) or non-bit-exact output on average load | step key, `metrics`, `devices[]` |
| PCC FAIL or non-bit-exact on hot load | rerun that step once on average load; paste both |
| achieved load < target (WARN) on 2 runs of the same step and load | both `load.json` |
| `chips[]` count != 32 (exit 2, no device work), or step chip-map lines != 32 (8x4) / 16 (4x4, sub-torus) | `chips[]` |
| step FAIL `chip map differs from step 0` | step 0's and the step's `chip_map.json` |
| stray process blocks the galaxy (`Waiting for lock 'CHIP_IN_USE_0_PCIe' ... held by PID <n>`) | kill only while holding a reservation on the node and only if it blocks; else ask |
| host reboots during a run | step running at the time, SLURM node state and reason |

```bash
RUN=generated/fdc_model/LOG_...                         # the run dir
echo "host: $(hostname -s)  commit: $(git rev-parse --short HEAD)  run: $RUN  date: $(TZ=Europe/Paris date '+%F %H:%M %Z')"
python3 - "$RUN/status.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
print("mode", s.get("mode"), "load", s.get("load"), "chips", len(s.get("chips", [])))
for t in s["steps"]:
    print(t["key"], t["status"], t.get("reason", ""), t.get("metrics", {}))
    for d in t.get("devices", []):
        print("   ", " ".join(f"{k}={d[k]}" for k in ("dev", "bdf", "tray", "asic", "asic_id", "kmd", "mesh", "hung") if k in d))
EOF
ls $RUN/*/crash_triage.csv 2>/dev/null
```

## 10 Don'ts

- No tier 0 steps here (hardware gates, matmul ND): they are in the exabox health check.
- No real weights, no weight cache, no Weka.
- No multi-galaxy runs.
- No `-k` / `-m` selection: exact step keys and node ids only.
- No edits under `models/`: model code is imported as is.
- No edits to the shipped `config.json` for a one-off; copy and `--config`.
- No cancelling other users' jobs or `ci-provisioner` jobs.
- No runs, builds or claude on slurm-login.
- No `pkill`, no blanket kill of strays without a blocking lock.
