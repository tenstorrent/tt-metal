# pi0.5 on a single Blackhole chip

TTNN implementation of the **π₀.₅** vision-language-action policy (SigLIP + Gemma-2B VLM +
Gemma-300M adaRMS action expert, flow-matching denoise) on **one Blackhole chip** (p150, or one
chip of a BH Galaxy), with a PyTorch reference, PCC tests, trace + 2CQ perf, and LIBERO
simulator rollouts.

This page covers setup and how to test. Architecture, directory layout, dtype mapping, p150a
and 11×10-grid numbers, the PCC investigation and the 1×8 / real-robot demo are in
[`README_full.md`](README_full.md).

## Results at a glance

| | `pi05_base` (horizon 50) | upstream openpi `pi05_libero` (horizon 10) |
|---|---|---|
| e2e latency, 2 cams, 5 steps | 36.45 ms | 33.35 ms |
| e2e latency, 3 cams, 5 steps | 42.58 ms | 39.72 ms |
| e2e latency, 2 cams, 10 steps | 51.58 ms | 45.28 ms |
| e2e latency, 3 cams, 10 steps | 59.01 ms | 53.00 ms |
| Full-model PCC vs torch (10 steps) | 0.926 (gate 0.92) | 0.9966 |
| LIBERO, 400 episodes | not fine-tuned for LIBERO | 389/400 (97.25%) |

Latency is measured on one chip of a BH Galaxy. The lerobot `pi05_libero_finetuned` checkpoint
scores 388/400 (97.0%) on LIBERO. Full tables
are under [Perf](#perf), [PCC](#pcc) and [LIBERO](#libero).

## Checkpoints

| Checkpoint | Horizon | Used for | How to get it |
|---|---|---|---|
| openpi `pi05_base` | 50 | perf, PCC | `download_pi05_base.sh` (Setup step 2) |
| lerobot `pi05_libero_finetuned` | 50, state in prompt | LIBERO | `download_pi05_libero.py` (LIBERO setup step 2) |
| openpi `pi05_libero` ("upstream") | 10 | perf, PCC, LIBERO | convert from public GCS (LIBERO setup step 3) |

The tests read `action_horizon` from the checkpoint's `config.json`; only `PI05_CHECKPOINT_DIR`
changes between checkpoints.

## Setup

```bash
# 1. Build tt-metal from this branch and create the venv
git clone -b sdawle/pi05_p150_pi05_base_model --recurse-submodules https://github.com/tenstorrent/tt-metal.git
cd tt-metal
./install_dependencies.sh        # needs sudo
./build_metal.sh
./create_venv.sh                 # creates python_env/ (uv-managed)
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD

# 2. pi05_base: download from GCS, convert, verify, link at weights/pi05_base (needs python_env)
models/experimental/pi0_5/p150/weights/download_pi05_base.sh
```

Every command below runs from the tt-metal root with `TT_METAL_HOME` and `PYTHONPATH` set.
`common/pi05_production.env` holds the validated perf flags but also sets `PI05_CHECKPOINT_DIR`
to the author's machine, so **always export your own `PI05_CHECKPOINT_DIR` after sourcing it.**

## Perf

End-to-end `sample_actions` with trace + 2CQ (mean of 20 timed chunks, D2H included). The test
applies `common/pi05_production.env` itself (5 denoise steps, `PI0_VLM_CHUNK_SIZE=1024`) and runs on
device 0 unless `TT_VISIBLE_DEVICES` is set, so only the checkpoint, the camera count and, for 10
steps, `PI05_NUM_DENOISE_STEPS` need setting. The chunk size does not need changing for 2 cameras:
1024 measures the same as 768 (36.41 vs 36.45 ms). No reset is needed between runs.

```bash
export PI05_CHECKPOINT_DIR=$PWD/models/experimental/pi0_5/p150/weights/pi05_base   # or the upstream dir; required
T=models/experimental/pi0_5/p150/tests/perf/test_perf_ttnn_full_e2e_trace_2cq.py

PI0_NUM_CAMERAS=3 python_env/bin/python -m pytest $T -x -q -s                            # 3 cams, 5 steps
PI0_NUM_CAMERAS=2 python_env/bin/python -m pytest $T -x -q -s                            # 2 cams, 5 steps
PI0_NUM_CAMERAS=3 PI05_NUM_DENOISE_STEPS=10 python_env/bin/python -m pytest $T -x -q -s  # 3 cams, 10 steps
PI0_NUM_CAMERAS=2 PI05_NUM_DENOISE_STEPS=10 python_env/bin/python -m pytest $T -x -q -s  # 2 cams, 10 steps
```

Without the `PI05_CHECKPOINT_DIR` export the env file's path (the author's machine) is used and the
test does not run.

The result is the `Per-chunk avg` line.

| Config | `pi05_base`, reference | `pi05_base`, BH Galaxy | `pi05_libero`, BH Galaxy |
|---|---|---|---|
| 2 cams, 5 steps | 35.76 ms | 36.45 ms | **33.35 ms** |
| 3 cams, 5 steps | 41.11 ms | 42.58 ms | **39.72 ms** |
| 2 cams, 10 steps | 50.13 ms | 51.58 ms | **45.28 ms** |
| 3 cams, 10 steps | 56.93 ms | 59.01 ms | **53.00 ms** |

"Reference" is the author's single BH chip. The two "BH Galaxy" columns were measured on one chip
of a 32-chip BH Galaxy on 2026-12-07, so compare them with each other. Horizon 10 pads the
action suffix to one tile (32 rows) instead of two (64), which makes every denoise step cheaper.

## PCC

TTNN vs the PyTorch reference, from the same inputs and noise. The full-model test needs
`PI0_UPSTREAM_MASKS=1` (prefix-offset RoPE positions for the suffix) and `PI0_DENOISE_FP32=1`:

```bash
export PI05_CHECKPOINT_DIR=$PWD/models/experimental/pi0_5/p150/weights/pi05_base   # or the upstream dir
P=models/experimental/pi0_5/p150/tests/pcc

# full model, 10 steps, 2 cams
TT_VISIBLE_DEVICES=0 PI0_DEVICE_ID=0 PI0_UPSTREAM_MASKS=1 PI0_DENOISE_FP32=1 PI0_NUM_CAMERAS=2 \
  python_env/bin/pytest -sq $P/test_pcc_pi05_model_libero.py

# components
TT_VISIBLE_DEVICES=0 python_env/bin/pytest -sq $P/test_pcc_siglip_vs_torch.py $P/test_pcc_prefix_vs_torch.py \
  $P/test_pcc_suffix_vs_torch.py $P/test_pcc_paligemma_vs_torch.py
```

| Test | `pi05_base` | `pi05_libero` |
|---|---|---|
| **Full model e2e** | 0.926 | **0.9966** |
| SigLIP vision tower | 0.9942 | 0.9974 |
| Prefix language embedding | 0.99998 | 0.99998 |
| Suffix embed_actions / embed_suffix | 0.99987 | 0.99980 |
| Suffix project_output | 0.9992 | 0.9967 |
| PaliGemma embed_image | 0.9993 | 0.9997 |
| PaliGemma VLM block 0 | 0.9976 | 0.9984 |

One suffix test (`embed_state`) is skipped on purpose: it is a no-op for pi0.5.

**Why `pi05_base` e2e is ~0.93.** On the test's random images and tokens, `pi05_base` outputs
small actions (std ≈ 0.07) after nearly cancelling noise with std ≈ 1, so a small absolute error
is a large fraction of the result. The per-step velocity matches torch at PCC ≥ 0.9997, and
bf16 activations (0.9999) and bf8 weights (0.9995) are ruled out. bf16 accumulation in the
attention matmuls (`fp32_dest_acc_en=False`) adds an error that leans one way; forcing fp32
accumulation lifts five seeds from a mean of 0.982 to 0.992. Details are in
[`README_full.md`](README_full.md).

## LIBERO

### One-time setup

```bash
export PI05_SIM=$HOME/pi05_sim PI05_CACHE=$HOME/pi05_cache     # any writable dirs
mkdir -p $PI05_SIM $PI05_CACHE

# 1. PaliGemma tokenizer (public)
curl -L -o $PI05_SIM/paligemma_tokenizer.model \
  https://storage.googleapis.com/big_vision/paligemma_tokenizer.model

# 2. lerobot pi05_libero_finetuned (public, no HF login)
python_env/bin/python models/experimental/pi0_5/p150/weights/download_pi05_libero.py \
  --out $PI05_SIM/pi05_libero_finetuned

# 3. Optional: upstream openpi pi05_libero. The HF mirror is gated; the public GCS original
#    converts with openpi's exporter (~12 GB download, needs uv and ~44 GB RAM).
mkdir -p $PI05_CACHE/pi05_libero_jax && (cd $PI05_CACHE/pi05_libero_jax && \
  curl -sfL "https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints/pi05_libero/&fields=items(name)" \
  | python3 -c "import json,sys; [print(i['name']) for i in json.load(sys.stdin)['items']]" \
  | while read -r n; do f=${n#checkpoints/pi05_libero/}; mkdir -p "$(dirname "$f")"; \
      curl -sfL --retry 5 -o "$f" "https://storage.googleapis.com/openpi-assets/$n"; done)
[ -d $PI05_CACHE/openpi ] || git clone https://github.com/Physical-Intelligence/openpi.git $PI05_CACHE/openpi
(cd $PI05_CACHE/openpi && git checkout 215abfb217dbac7d5f1273282331b9b1866c0479 && \
  UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 uv sync && \
  cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/ && \
  JAX_PLATFORMS=cpu .venv/bin/python examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir $PI05_CACHE/pi05_libero_jax --config_name pi05_libero --precision bfloat16 \
    --output_path $PI05_CACHE/pi05_libero_upstream)
cp -r $PI05_CACHE/pi05_libero_jax/assets $PI05_CACHE/pi05_libero_upstream/

# 4. LIBERO from source (the PyPI package is broken) + headless render packages
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git $PI05_SIM/libero_repo
sudo apt install -y libosmesa6 libegl1-mesa xvfb ffmpeg

# 5. Python deps into python_env. robosuite 1.4.0 and mujoco 3.2.3 are both required
#    (mujoco 3.17+ fails robosuite's joint-type assert). Do not pin numpy.
export VIRTUAL_ENV=$PWD/python_env
uv pip install "robosuite==1.4.0" "mujoco==3.2.3" bddl easydict cloudpickle gym imageio-ffmpeg
uv pip install --no-deps -e $PI05_SIM/libero_repo

# 6. LIBERO's first import asks a Y/N question on stdin; answer it once (writes ~/.libero/config.yaml)
echo n | python_env/bin/python -c "import libero.libero"
```

### Run

```bash
export PI05_SIM=$HOME/pi05_sim
source models/experimental/pi0_5/p150/common/pi05_production.env
LIBERO_ENV="PI0_TOKENIZER_PATH=$PI05_SIM/paligemma_tokenizer.model LIBERO_REPO_PATH=$PI05_SIM/libero_repo \
  MUJOCO_GL=osmesa TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PI05_SIM/libero_repo TT_VISIBLE_DEVICES=0"
R=models/experimental/pi0_5/p150/libero_sim/libero_rollout.py
COMMON="--backend ttnn --steps-sweep 5 --replan-steps 5 \
  --suites libero_spatial libero_object libero_goal libero_10 --task-range 0 9"

# lerobot finetune (the script's defaults: horizon 50, state in prompt)
env $LIBERO_ENV python_env/bin/python -u $R --checkpoint $PI05_SIM/pi05_libero_finetuned $COMMON --num-episodes 10

# upstream openpi pi05_libero: horizon 10, no state in prompt
env $LIBERO_ENV python_env/bin/python -u $R --checkpoint $HOME/pi05_cache/pi05_libero_upstream \
  --action-horizon 10 --state-in-prompt false $COMMON --num-episodes 10
```

`--num-episodes 1` runs 40 episodes (a quick check); `10` runs 400. Add
`--video-dir <dir>` for per-episode mp4s. The log ends with per-suite totals and a
`GRAND TOTAL` line. More flags: [`libero_sim/README.md`](libero_sim/README.md).

### Results, 400 episodes (5 steps, one chip of a BH Galaxy, 2026-12-07)

| Suite | `pi05_libero_finetuned` | upstream `pi05_libero` |
|---|---|---|
| libero_spatial | 100/100 | 99/100 |
| libero_object | 95/100 | 98/100 |
| libero_goal | 98/100 | 99/100 |
| libero_10 | 95/100 | 93/100 |
| **Total** | **388/400 (97.0%)** | **389/400 (97.25%)** |
| Inference per chunk (median) | 50 ms | 45–50 ms |

Every failure is a step-cap timeout. `libero_10` task 8 ("put both moka pots on the stove") is
the hardest task for both checkpoints. With the finetuned checkpoint about 25% of chunks take
~340 ms: the robot state in the prompt changes its token count, which is part of the trace key
under `PI0_UPSTREAM_MASKS=1`, so the trace is captured again.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Checkpoint not found, or a path under `/home/tt-admin` | Export `PI05_CHECKPOINT_DIR` after sourcing `pi05_production.env`. |
| `AssertionError` in robosuite `get_joint_qpos_addr` | `uv pip install "mujoco==3.2.3"` |
| LIBERO hangs at start with no output | Run LIBERO setup step 6 once. |
| Hugging Face download fails | Your shell may set `HF_HUB_OFFLINE=1`; prefix the download with `HF_HUB_OFFLINE=0`. |
| Device hangs, or a mesh fails to open | `tt-smi -r` (on a Galaxy: `tt-smi -glx_reset`), then rerun. |
