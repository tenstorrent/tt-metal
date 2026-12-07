# pi0.5 on a 16-chip Blackhole Galaxy

TTNN implementation of the **π₀.₅** vision-language-action policy (SigLIP + Gemma-2B VLM +
Gemma-300M adaRMS action expert, flow-matching denoise), run as a **16-chip pipeline** on half
of a Blackhole Galaxy (`tt/tt_bh_glx/pipeline_16_decode.py`). It uses the upstream openpi
`pi05_libero` checkpoint (action horizon 10). It comes with PCC tests, trace + 2CQ perf and
LIBERO simulator rollouts.

This page covers setup and how to test. The single-chip path on this branch, the older 28-chip
spatial pipeline (superseded: ~50 ms vs 26.6 ms here), the full perf-flag table, architecture
and dtype details are in [`README_full.md`](README_full.md).

## Results at a glance

| | 16-chip pipeline |
|---|---|
| e2e latency, 2 cams, 5 steps (2CQ) | **24.05 ms** |
| e2e latency, 3 cams, 5 steps (2CQ) | **26.58 ms** |
| e2e latency, 3 cams with slot 3 padded (what LIBERO feeds), 5 steps (2CQ) | **24.07 ms** |
| PCC vs torch | prefill (TP=8) 0.994 · fused denoise layer 0.9999 |
| LIBERO, 400 episodes | **388/400 (97.0%)**; single chip on the same checkpoint: 389/400 |

Measured on one 32-chip BH Galaxy, 2026-12-07.

## How it works

```
Galaxy (4,8) mesh, rows 0-1 used, rows 2-3 left free
row 0:  P P P P P P P P   SigLIP data-parallel + prefix build + TP=8 VLM prefill
row 1:  D D D D D D D D   8-stage streamed denoise (matmul_decode), Euler loop
```

Per chunk: the prefill trace replays on row 0; the KV cache moves row 0 → row 1 over
device-direct fabric sockets (`PI0_KV_SOCKET=1`, no host round trip); the denoise trace replays on
row 1; and the next chunk's inputs upload on CQ1 during compute (2CQ). Tiny tiles
(`PI05_TILE_HEIGHT=16`) are the default.

**Chip selection is automatic.** Which physical chips form rows 0-1 differs between Galaxies.
The first run opens the (4,8) mesh once in a subprocess (~25 s), records the 16 chips' PCI
addresses and caches them in `~/.cache/tt-metal/pi05/decode16_visible_devices.json` (delete it to
probe again). An explicit `TT_VISIBLE_DEVICES` overrides this; `PI0_16_FULL_MESH=1` opens all 32
chips instead and is also the fallback if the probe fails.

## Setup

```bash
# 1. Build tt-metal from this branch and create the venv
git clone -b sdawle/pi05_tiny_tile_integration --recurse-submodules https://github.com/tenstorrent/tt-metal.git
cd tt-metal
sudo ./install_dependencies.sh   # must run as root
./build_metal.sh
./create_venv.sh                 # creates python_env/ (uv-managed)
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
```

**2. Checkpoint: upstream openpi `pi05_libero`.** The Hugging Face mirror (`openpi/pi05_libero`)
is gated. The identical public original on GCS converts with openpi's exporter (~12 GB download,
needs `uv` and ~44 GB RAM, about a minute of CPU):

```bash
export PI05_CACHE=$HOME/pi05_cache
# download the Orbax checkpoint (the directory name must contain "pi05")
mkdir -p $PI05_CACHE/pi05_libero_jax && (cd $PI05_CACHE/pi05_libero_jax && \
  curl -sfL "https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints/pi05_libero/&fields=items(name)" \
  | python3 -c "import json,sys; [print(i['name']) for i in json.load(sys.stdin)['items']]" \
  | while read -r n; do f=${n#checkpoints/pi05_libero/}; mkdir -p "$(dirname "$f")"; \
      curl -sfL --retry 5 -o "$f" "https://storage.googleapis.com/openpi-assets/$n"; done)
# openpi env at a pinned commit, plus its AdaRMS transformers patch, then convert (bf16)
[ -d $PI05_CACHE/openpi ] || git clone https://github.com/Physical-Intelligence/openpi.git $PI05_CACHE/openpi
(cd $PI05_CACHE/openpi && git checkout 215abfb217dbac7d5f1273282331b9b1866c0479 && \
  UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 uv sync && \
  cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/ && \
  JAX_PLATFORMS=cpu .venv/bin/python examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir $PI05_CACHE/pi05_libero_jax --config_name pi05_libero --precision bfloat16 \
    --output_path $PI05_CACHE/pi05_libero_upstream)
cp -r $PI05_CACHE/pi05_libero_jax/assets $PI05_CACHE/pi05_libero_upstream/
```

The result is `model.safetensors` (~7.2 GB), `config.json` (`action_horizon: 10`) and
`assets/physical-intelligence/libero/norm_stats.json`. A `libGL.so.1` traceback from the exporter
is harmless.

Every command below runs from the tt-metal root with `TT_METAL_HOME` and `PYTHONPATH` set.
`_bench_runs/pi05_production.env` holds the validated perf flags but also sets
`PI05_CHECKPOINT_DIR` to the author's machine, so **always export your own after sourcing it.**

## Perf

The perf test applies `_bench_runs/pi05_production.env` and the 16-chip flags (`PI0_TP=8`,
`PI0_TP4_ATTN_HEADPAR=1`, `PI0_MLP_BS=1`, `PI0_MLP_FUSED_RS=0`, `PI0_KV_SOCKET=1`) itself, so
only the checkpoint and camera count need setting. `PI0_VLM_CHUNK_SIZE` does not need setting:
the env file's 1024 gives the same result at 2 cameras as 768 (24.07 vs 24.05 ms, within run-to-run
noise). Reset once before the first run; back-to-back runs do not need a reset in between.

```bash
export PI05_CHECKPOINT_DIR=$HOME/pi05_cache/pi05_libero_upstream   # without it the test skips
tt-smi -glx_reset

# 3 cameras
PI0_NUM_CAMERAS=3 python_env/bin/python -m pytest \
  models/experimental/pi0_5/tests/perf/test_perf_tt_bh_glx_16_e2e_trace_2cq.py -x -q -s

# 2 cameras
PI0_NUM_CAMERAS=2 python_env/bin/python -m pytest \
  models/experimental/pi0_5/tests/perf/test_perf_tt_bh_glx_16_e2e_trace_2cq.py -x -q -s

# 3 cameras with slot 3 padded + masked, which is what LIBERO feeds (2 real cameras)
PI0_NUM_CAMERAS=3 PI05_BENCH_PAD_LAST_CAMERA=1 python_env/bin/python -m pytest \
  models/experimental/pi0_5/tests/perf/test_perf_tt_bh_glx_16_e2e_trace_2cq.py -x -q -s
```

The result is the `2CQ (20 iters)` line; the tables use its `mean`.

| Config (5 steps) | 2CQ e2e |
|---|---|
| 2 cameras | 24.05 ms |
| 3 cameras | 26.58 ms |
| 3 cameras, slot 3 padded | 24.07 ms |

## PCC

There is no single end-to-end PCC test for this pipeline; check its two halves. Run a perf test
once first so the chip list (`decode16_visible_devices.json`) exists. The prefill test passes only
with the flags the 16-chip pipeline uses: with plain `PI0_TP=8` it hits a matmul subblock
`TT_FATAL`, and without `PI0_CCL_TOPOLOGY=linear` it fails with "Could not find any forwarding
direction from (M0, D0) to (M0, D7)".

```bash
tt-smi -glx_reset
BDFS=$HOME/.cache/tt-metal/pi05/decode16_visible_devices.json
ROW0=$(python3 -c "import json;print(','.join(json.load(open('$BDFS'))['bdfs'][:8]))")
set -a; source _bench_runs/pi05_production.env; set +a
unset PI0_VLM_MLP_MINIMAL
export PI05_CHECKPOINT_DIR=$HOME/pi05_cache/pi05_libero_upstream

# row 0: TP=8 VLM prefill vs torch (gate 0.99)
TT_VISIBLE_DEVICES=$ROW0 PI0_CCL_TOPOLOGY=linear PI0_TP=8 PI0_TP4_ATTN_HEADPAR=1 PI0_MLP_BS=1 PI0_MLP_FUSED_RS=0 \
  python_env/bin/pytest -sq models/experimental/pi0_5/tests/pcc/test_pcc_tt_bh_glx_stages.py::test_prefill_tp4_pcc

# row 1: one fused denoise layer (matmul_decode, ragged mask) vs oracle, on one chip
TT_VISIBLE_DEVICES=${ROW0%%,*} python_env/bin/pytest -sq \
  models/experimental/pi0_5/tests/perf/test_denoise_single_layer_l1_vs_dram.py -k "l1_single_layer_pcc"
```

| Test | PCC |
|---|---|
| TP=8 VLM prefill vs torch | 0.994041 |
| Fused denoise layer vs oracle | 0.999863 |

`tests/pcc/test_pcc_pi05_pipeline_denoise_vs_torch.py` tests the older 4-chip ring (P150x4)
denoise, not this pipeline, and does not run on the 16-chip layout.

## LIBERO

### One-time setup

```bash
export PI05_SIM=$HOME/pi05_sim; mkdir -p $PI05_SIM             # any writable dir

# 1. PaliGemma tokenizer (public)
curl -L -o $PI05_SIM/paligemma_tokenizer.model \
  https://storage.googleapis.com/big_vision/paligemma_tokenizer.model

# 2. LIBERO from source (the PyPI package is broken) + headless render packages
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git $PI05_SIM/libero_repo
sudo apt install -y libosmesa6 libegl1-mesa xvfb ffmpeg

# 3. Python deps into python_env. robosuite 1.4.0 and mujoco 3.2.3 are both required
#    (mujoco 3.17+ fails robosuite's joint-type assert). Do not pin numpy.
export VIRTUAL_ENV=$PWD/python_env
uv pip install "robosuite==1.4.0" "mujoco==3.2.3" bddl easydict cloudpickle gym imageio-ffmpeg
uv pip install --no-deps -e $PI05_SIM/libero_repo

# 4. LIBERO's first import asks a Y/N question on stdin; answer it once (writes ~/.libero/config.yaml)
echo n | PYTHONPATH=$PWD:$PI05_SIM/libero_repo python_env/bin/python -c "import libero.libero"
```

### Run

```bash
export PI05_SIM=$HOME/pi05_sim
source _bench_runs/pi05_production.env
export PI05_CHECKPOINT_DIR=$HOME/pi05_cache/pi05_libero_upstream    # after the source
LIBERO_ENV="PI0_TOKENIZER_PATH=$PI05_SIM/paligemma_tokenizer.model LIBERO_REPO_PATH=$PI05_SIM/libero_repo \
  MUJOCO_GL=osmesa TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PI05_SIM/libero_repo"
ROLL="models/experimental/pi0_5/eval/libero_rollout.py --checkpoint $PI05_CHECKPOINT_DIR \
  --action-horizon 10 --state-in-prompt false --steps-sweep 5 --replan-steps 5 \
  --suites libero_spatial libero_object libero_goal libero_10 --task-range 0 9"

# 16-chip pipeline (do not set TT_VISIBLE_DEVICES; chips are picked automatically)
tt-smi -glx_reset
env $LIBERO_ENV python_env/bin/python -u $ROLL --backend ttnn_16_decode --num-episodes 10

# optional: single chip on the same checkpoint, on a chip outside rows 0-1, for comparison
env $LIBERO_ENV TT_VISIBLE_DEVICES=<chip> python_env/bin/python -u $ROLL --backend ttnn --num-episodes 10
```

`--num-episodes 1` runs 40 episodes (a quick check); `10` runs 400. Add
`--video-dir <dir>` for per-episode mp4s. The log ends with per-suite totals and a
`GRAND TOTAL` line. The `ttnn_16_decode` rollout path is not traced yet (~200 ms per chunk vs
~24 ms in the perf test), so rollout wall-clock is not a perf number.

### Results, 400 episodes (5 steps, 2026-12-07)

| Suite | 16-chip (`ttnn_16_decode`) | single chip (`ttnn`), same checkpoint |
|---|---|---|
| libero_spatial | 99/100 | 99/100 |
| libero_object | 99/100 | 98/100 |
| libero_goal | 97/100 | 99/100 |
| libero_10 | 93/100 | 93/100 |
| **Total** | **388/400 (97.0%)** | **389/400 (97.25%)** |

The two paths match within one episode. Every failure is a step-cap timeout; `libero_10` task 8
("put both moka pots on the stove") accounts for 4 of the 16-chip's 12 losses.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Checkpoint not found, or a path under `/home/tt-admin` | Export `PI05_CHECKPOINT_DIR` after sourcing `pi05_production.env`. |
| Mesh open times out or keeps retrying | `tt-smi -glx_reset` (about 30 s), then rerun. On Galaxy, `tt-smi -r` needs CPLD firmware ≥ 1.16. |
| 16-chip run picks the wrong chips after a hardware change | Delete `~/.cache/tt-metal/pi05/decode16_visible_devices.json`. |
| `AssertionError` in robosuite `get_joint_qpos_addr` | `uv pip install "mujoco==3.2.3"` |
| LIBERO hangs at start with no output | Run LIBERO setup step 4 once. |
| `$HOME/.cache` is a broken symlink | Set `TT_METAL_CACHE=$PWD/.tt_metal_cache` (and `UV_CACHE_DIR` for uv). |
