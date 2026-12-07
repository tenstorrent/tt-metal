# PI0.5 (`pi0_5`) — Tenstorrent

End-to-end TTNN implementation of the **π₀.₅** (PI0.5) vision-language-action policy on Blackhole, with a PyTorch reference, LIBERO simulator integration, and real-weights trace+2CQ perf on **both** a single Blackhole chip (the base `pi05_base` checkpoint, action_horizon 50) and a 1×8 Blackhole mesh (the upstream `pi05_libero` checkpoint, 10-action chunks, 5 denoise steps, 2/3 cameras). Task-success (LIBERO) requires a fine-tuned checkpoint (`pi05_libero`); `pi05_base` is used for the single-chip PCC/perf bring-up.

The supported multi-chip path is the **1×8 single-mesh pipeline** (`pipeline_1x8.py`):
SigLIP DP + prefill TP=8 + denoise on one 1×8 Blackhole mesh.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                             PI0.5 Model                                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────────────────────────┐   ┌──────────────────────────┐│
│  │         PREFIX EMBEDDING            │   │    SUFFIX EMBEDDING      ││
│  │                                     │   │                          ││
│  │  ┌───────────┐   ┌───────────────┐  │   │           ┌────────┐     ││
│  │  │  Images   │   │   Language    │  │   │           │ Noisy  │     ││
│  │  │  (224x224)│   │ (200 tokens,  │  │   │           │Actions │     ││
│  │  │  (3 views)│   │  task prompt) │  │   │           │(50, 32)│     ││
│  │  └─────┬─────┘   └───────┬───────┘  │   │           └───┬────┘     ││
│  │        │                 │          │   │               │          ││
│  │        ▼                 │          │   │               ▼          ││
│  │  ┌───────────┐           │          │   │      ┌────────────────┐  ││
│  │  │  SigLIP   │           │          │   │      │ action_in_proj │  ││
│  │  │  Vision   │           │          │   │      │  (32 → 1024)   │  ││
│  │  │  Tower    │           │          │   │      └────────┬───────┘  ││
│  │  │(27 blocks)│           │          │   │               │          ││
│  │  └─────┬─────┘           │          │   │               │          ││
│  │        │                 │          │   │  ┌──────────┐ │          ││
│  │        ▼                 │          │   │  │ sincos(t)│ │          ││
│  │  ┌───────────┐           │          │   │  └─────┬────┘ │          ││
│  │  │Projector  │           │          │   │        ▼      │          ││
│  │  │(1152→2048)│           │          │   │  ┌──────────┐ │          ││
│  │  └─────┬─────┘           │          │   │  │ time_mlp │ │          ││
│  │        │                 │          │   │  │ in→silu→ │ │          ││
│  │        ▼                 ▼          │   │  │ out→silu │ │          ││
│  │  ┌───────────────────────────────┐  │   │  └─────┬────┘ │          ││
│  │  │  Image Embeds + Lang Embeds   │  │   │        │      │          ││
│  │  │  (Gemma 2B embedding)         │  │   │  adarms_cond  │          ││
│  │  └───────────────┬───────────────┘  │   └────────┼──────┼──────────┘│
│  │                  │                  │            │      │           │
│  └──────────────────┼──────────────────┘            │      │           │
│                     │                               │      │           │
│                     ▼                               │      ▼           │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │               DUAL-EXPERT TRANSFORMER (18 layers)                │  │
│  │  ┌────────────────────────┐    ┌────────────────────────┐        │  │
│  │  │     Gemma 2B VLM       │    │   Gemma 300M Expert    │        │  │
│  │  │   (processes prefix)   │    │ ★ AdaRMSNorm variant ★ │        │  │
│  │  │   Plain RMSNorm        │    │                        │        │  │
│  │  │                        │    │   adaRMS Dense per     │        │  │
│  │  │  Q_vlm ──┐             │    │   layer:               │        │  │
│  │  │  K_vlm ──┼─► SHARED ◄──┼────┼─ scale, shift, gate    │        │  │
│  │  │  V_vlm ──┘   ATTN      │    │   ← from adarms_cond   │        │  │
│  │  │                        │    │                        │        │  │
│  │  │  MLP_vlm               │    │   normed = RMS(x)      │        │  │
│  │  │                        │    │   out = normed*(1+s)+b │        │  │
│  │  │                        │    │   residual ← gate * .  │        │  │
│  │  └────────────────────────┘    └────────────────────────┘        │  │
│  └────────────────────────────────────┬─────────────────────────────┘  │
│                                       │                                │
│                                       ▼                                │
│                       ┌──────────────────────────────┐                 │
│                       │     FLOW MATCHING DENOISER   │                 │
│                       │     (5 denoising steps)      │                 │
│                       │                              │                 │
│                       │  for t in [1.0 → 0.0]:       │                 │
│                       │    v_t = action_out_proj(    │                 │
│                       │           expert_out)        │                 │
│                       │    x_t ← x_t + dt · v_t      │                 │
│                       └──────────────┬───────────────┘                 │
│                                      │                                 │
│                                      ▼                                 │
│                        ┌──────────────────────────┐                    │
│                        │      Action Output       │                    │
│                        │     [batch=1, 50, 32]    │                    │
│                        └──────────────────────────┘                    │
└─────────────────────────────────────────────────────────────────────────┘
```

**Key architectural details:**
- **Shared Attention**: VLM and Expert share K,V tensors (concatenated), but have separate Q and MLPs (same as PI0)
- **AdaRMSNorm in Expert**: each layer reads `(scale, shift, gate)` from a Dense projection of `adarms_cond` (time-derived). `out = RMSNorm(x)·(1+scale) + shift`; residual is gated.
- **Action horizon**: `pi05_base` predicts a **50-action** chunk (`action_horizon=50`, tile-padded to 64); the suffix carries 50 noisy action tokens `(50, 32)`. The single-chip fused expert kernels are extended to a 2-tile suffix to run this natively (see the single-chip Tests section).
- **Language prompt**: `pi05_base` (`discrete_state_input=False`) feeds the task description only — there is no separate state token in the suffix and no state projection weight in either expert. (A checkpoint trained with `discrete_state_input=True`, e.g. the lerobot `pi05_libero_finetuned`, instead discretizes the 8-dim robot state into 256 bins appended to the prompt; select it at rollout with `--state-in-prompt true`.)
- **Flow Matching**: same Euler integration as PI0; from N(0,I) → the 50-action chunk. **10** denoising steps (openpi training default); the perf-tuned path uses **5** (~half the device time, validated on the LIBERO fine-tune).
- **Dual Experts**: VLM (2B) processes images + language; Expert (300M, adaRMS) processes only the action tokens.

---

## Directory layout

```
pi0_5/p150/
├── common/
│   ├── configs.py            # GemmaConfig, SigLIPConfig, PaliGemmaConfig, ...
│   ├── weight_loader.py      # PI0WeightLoader, categorize_weights, Pi0_5WeightLoader
│   ├── checkpoint_meta.py    # action_horizon_from_checkpoint (reads config.json)
│   ├── prod_env.py           # apply_production_env_defaults() loader
│   └── pi05_production.env   # validated production perf-flag defaults
├── reference/                    # PyTorch reference (PCC + libero pytorch backend)
│   ├── torch_denoise.py
│   ├── torch_gemma.py        # GemmaAttn/MLP/Block + AdaRMSGemmaBlock
│   ├── torch_paligemma.py    # PaliGemmaBackbone + Pi0_5PaliGemmaBackbone
│   ├── torch_prefix.py
│   ├── torch_siglip.py
│   ├── torch_siglip_hf.py    # HF-SigLIP wrapper (upstream pi05_libero compat)
│   ├── torch_suffix.py       # SuffixEmbedding + Pi0_5SuffixEmbedding
│   └── torch_pi0_5_model.py  # Pi0_5Model
├── tt/                       # TTNN implementation
│   ├── ttnn_{common,gemma,paligemma,prefix,siglip,suffix}.py
│   ├── ttnn_pi0_5_model.py   # Pi0_5ModelTTNN (single-chip)
│   └── tt_bh_glx/            # 1×8 single-mesh pipeline (see below)
│       ├── pipeline_1x8.py   #   Pi0_5GLX1x8Pipeline (supported multi-chip path)
│       ├── heads.py          #   _PrefillHead / _DenoiseHead (shared, standalone)
│       ├── stage_prefill_tp8.py, *_slice.py, mesh_setup.py
├── libero_sim/               # LIBERO simulator rollout (see libero_sim/README.md)
│   └── libero_rollout.py     #   checkpoint → policy → success rate / videos
├── demo/                     # real-robot deployment (see demo/README.md)
│   ├── policy.py             #   build_policy() + headless Pi0_5LiberoAdapter re-export
│   ├── robot_runtime.py      #   RobotInterface / run_realrobot / MockRobot
│   ├── demo_realrobot.py     #   in-process CLI demo (log-only; --enable-motion)
│   └── policy_server.py      #   remote policy server (HTTP/JSON)
├── tests/                    # single-chip (Blackhole) only
│   ├── pcc/                  # TTNN-vs-torch correctness
│   │   ├── test_pcc_siglip_vs_torch.py
│   │   ├── test_pcc_prefix_vs_torch.py
│   │   ├── test_pcc_suffix_vs_torch.py
│   │   ├── test_pcc_paligemma_vs_torch.py
│   │   └── test_pcc_pi05_model_libero.py   # full-model e2e
│   └── perf/                 # latency / throughput
│       ├── test_perf_ttnn_full_e2e_trace_2cq.py
│       └── test_core_grid_bounds.py   # no op runs outside a capped compute grid
└── weights/                  # checkpoints (not tracked; see weights/README.md)
    └── download_pi05_libero.py  # download + prepare + verify the LIBERO fine-tune
```

---

## Prerequisites

Build tt-metal from this branch and set up the Python env:

```bash
git clone -b sdawle/pi05_p150_pi05_base_model https://github.com/tenstorrent/tt-metal.git --recurse-submodules
cd tt-metal
./install_dependencies.sh
./build_metal.sh
./create_venv.sh
export TT_METAL_HOME=$(pwd)
export PYTHONPATH=$(pwd)
```

**Model checkpoint** — the single-chip PCC/perf path (and every single-chip number in this
README) uses the openpi base checkpoint **`gs://openpi-assets/checkpoints/pi05_base`**
(public JAX/Orbax), converted to torch safetensors at `weights/pi05_base`. One command
downloads, converts, verifies and links it (details in
[`weights/README.md`](weights/README.md#pi05_base--single-chip-pccperf)):

```bash
models/experimental/pi0_5/p150/weights/download_pi05_base.sh   # → $HOME/pi05_cache/pi05_base, linked at weights/pi05_base
```

**Resetting / selecting devices** (Blackhole Galaxy = 32 chips, numbered 0–31):

```bash
tt-smi -r                    # reset all devices  (Galaxy: `tt-smi -glx_reset` also works)
tt-smi -r 0,1                # reset only specific device(s) by number (0..31)
TT_VISIBLE_DEVICES=0,1 <cmd> # run on a specific device subset only
```

The 1×8 pipeline (LIBERO `--backend ttnn_1x8`, demo) needs 8 chips on one healthy tray — e.g.
`TT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15`. Reset first if mesh-open reports a
fabric router-sync / ethernet-handshake timeout.

---

## Quickstart

Set the environment once. The single-chip PCC/perf tests default to the base checkpoint
in `weights/pi05_base` (converted from `gs://openpi-assets/checkpoints/pi05_base`); LIBERO task-success needs a fine-tuned checkpoint (see
[`weights/download_pi05_libero.py`](weights/README.md)):

```bash
export PYTHONPATH=$PWD TT_METAL_HOME=$PWD
export PI05_CHECKPOINT_DIR=$PWD/models/experimental/pi0_5/p150/weights/pi05_base
```

### TTNN — e2e trace + 2CQ perf (single chip, Blackhole)

Pin one device with `TT_VISIBLE_DEVICES=0`. Two knobs vary the workload
(defaults from `pi05_production.env`):

- `PI0_NUM_CAMERAS` — 2 or 3 cameras (3 = training spec; 2 also set `PI0_VLM_CHUNK_SIZE=768`).
- `PI05_NUM_DENOISE_STEPS` — denoise steps (5 = perf-tuned, 10 = training default).

```bash
source models/experimental/pi0_5/p150/common/pi05_production.env   # perf flags (tests auto-apply too)
# the env file sets PI05_CHECKPOINT_DIR to the author's machine -- re-export yours after sourcing it
export PI05_CHECKPOINT_DIR=$PWD/models/experimental/pi0_5/p150/weights/pi05_base

# 3 cameras (env-file default PI0_VLM_CHUNK_SIZE=1024)
TT_VISIBLE_DEVICES=0 PI0_NUM_CAMERAS=3 PI05_NUM_DENOISE_STEPS=5 \
  python_env/bin/pytest -sq models/experimental/pi0_5/p150/tests/perf/test_perf_ttnn_full_e2e_trace_2cq.py

# 2 cameras: also set PI0_VLM_CHUNK_SIZE=768, or the numbers will not match the tables below
TT_VISIBLE_DEVICES=0 PI0_NUM_CAMERAS=2 PI0_VLM_CHUNK_SIZE=768 PI05_NUM_DENOISE_STEPS=5 \
  python_env/bin/pytest -sq models/experimental/pi0_5/p150/tests/perf/test_perf_ttnn_full_e2e_trace_2cq.py
```

### LIBERO sim — task-success rollout (single chip)

Needs a **fine-tuned** checkpoint — `pi05_base` is not fine-tuned for LIBERO (it produces
near-0%). Do the one-time setup in [LIBERO simulator rollout](#libero-simulator-rollout) first
(tokenizer, checkpoint, LIBERO, mujoco pin), then:

```bash
export PI05_SIM=$HOME/pi05_sim                                     # same dir as in the setup
source models/experimental/pi0_5/p150/common/pi05_production.env   # perf flags
export PI05_CHECKPOINT_DIR=$PI05_SIM/pi05_libero_finetuned         # after the source (env file sets another path)

LIBERO_ENV="PI0_TOKENIZER_PATH=$PI05_SIM/paligemma_tokenizer.model LIBERO_REPO_PATH=$PI05_SIM/libero_repo \
  MUJOCO_GL=osmesa TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PI05_SIM/libero_repo TT_VISIBLE_DEVICES=0"
ROLL="models/experimental/pi0_5/p150/libero_sim/libero_rollout.py --checkpoint $PI05_CHECKPOINT_DIR \
  --backend ttnn --steps-sweep 5 --replan-steps 5 \
  --suites libero_spatial libero_object libero_goal libero_10 --task-range 0 9"

# Quick check — 40 episodes (1 init/task × 10 tasks × 4 suites)
env $LIBERO_ENV python_env/bin/python -u $ROLL --num-episodes 1

# Full run — 400 episodes (10 init/task × 10 tasks × 4 suites)
env $LIBERO_ENV python_env/bin/python -u $ROLL --num-episodes 10
```

For the upstream openpi `pi05_libero` checkpoint, see [Run](#run) below.

---

## Tests

Skipped automatically if the checkpoint (`weights/pi05_base`, or `$PI05_CHECKPOINT_DIR`)
is missing. The PCC and perf tests run on a **single Blackhole chip** and default to the
`pi05_base` checkpoint. All commands assume:

```bash
export PYTHONPATH=$PWD TT_METAL_HOME=$PWD
```

### Single chip (Blackhole) — `pi05_base`

The single-device path (`tt/ttnn_pi0_5_model.py`) runs the **base** checkpoint
(`pi05_base`, action_horizon = **50** → tile-padded to 64). The fused expert kernels
`kv_sdpa` and `nlp_create_qkv_heads_rope` are extended to a **2-tile suffix** (Q/seq
tiled across cores), so horizon-50 runs natively on one chip; `concat_heads_matmul`
stays 1-tile and the O-projection falls back to `nlp_concat_heads` + `linear` for
seq > 32. Pin one device with `TT_VISIBLE_DEVICES=0`. The checkpoint default is
`weights/pi05_base`:

```bash
export PI05_CHECKPOINT_DIR=$PWD/models/experimental/pi0_5/p150/weights/pi05_base
```

**Perf — e2e trace + 2CQ (device 0).** Two workload knobs (`PI0_NUM_CAMERAS` 2/3, `PI05_NUM_DENOISE_STEPS` 5/10):

```bash
source models/experimental/pi0_5/p150/common/pi05_production.env
export PI05_CHECKPOINT_DIR=$PWD/models/experimental/pi0_5/p150/weights/pi05_base   # env file hardcodes another path
TT_VISIBLE_DEVICES=0 PI0_NUM_CAMERAS=3 PI05_NUM_DENOISE_STEPS=5 \
  python_env/bin/pytest -sq models/experimental/pi0_5/p150/tests/perf/test_perf_ttnn_full_e2e_trace_2cq.py
# 2 cameras: PI0_NUM_CAMERAS=2 PI0_VLM_CHUNK_SIZE=768
```

#### Single Chip BH, e2e trace + 2CQ (pi05_base, horizon 50)

| Denoise steps | 2 cameras | 3 cameras |
|---|---|---|
| **5 steps** | 35.76 ms | 41.11 ms |
| **10 steps** | 50.13 ms | 56.93 ms |

#### Single Chip BH, e2e trace + 2CQ (openpi `pi05_libero`, horizon 10)

The same test runs the upstream openpi `pi05_libero` checkpoint (the one used for LIBERO with
`--action-horizon 10 --state-in-prompt false`); `action_horizon` is read from the checkpoint's
`config.json`, so only `PI05_CHECKPOINT_DIR` changes. Get it with step 2b of the
[LIBERO setup](#one-time-setup) (public GCS original, converted with openpi's exporter). Measured on one chip of a 32-chip BH Galaxy,
production env, 2-camera runs with `PI0_VLM_CHUNK_SIZE=768`. On this host `pi05_base` runs 2–4%
slower than the table above (36.45 / 42.58 / 51.58 / 59.01 ms), so compare against those:

```bash
source models/experimental/pi0_5/p150/common/pi05_production.env
export PI05_CHECKPOINT_DIR=<path>/pi05_libero_upstream
TT_VISIBLE_DEVICES=0 PI0_NUM_CAMERAS=2 PI0_VLM_CHUNK_SIZE=768 PI05_NUM_DENOISE_STEPS=5 \
  python_env/bin/pytest -sq models/experimental/pi0_5/p150/tests/perf/test_perf_ttnn_full_e2e_trace_2cq.py
```

| Denoise steps | 2 cameras | 3 cameras |
|---|---|---|
| **5 steps** | 33.35 ms | 39.72 ms |
| **10 steps** | 45.28 ms | 53.00 ms |

Horizon 10 pads the action suffix to one tile (32 rows) instead of two (64), so every denoise
step is cheaper: 7–9% faster than `pi05_base` on the same host at 5 steps, 10–12% at 10 steps.

#### Single Chip p150a, e2e trace + 2CQ (openpi `pi05_base`, horizon 50)

Standalone **p150a** (host: AMD Ryzen 9 7900X), checkpoint converted from
`gs://openpi-assets/checkpoints/pi05_base`. Mean of 3 fresh-process repeats per config
(20 timed chunks each, D2H included; repeats agree within 0.05 ms); AICLK held at 1350 MHz.
2-camera runs set `PI0_VLM_CHUNK_SIZE=768`, 3-camera runs use the env-file default 1024.
Measured after merging tt-metal `main` (2026-10-01) with the default approximate-exp softmax in
SDPA and `kv_sdpa`; `PI0_SDPA_EXP_APPROX=0` switches the SDPA ops to exact exp (+1.3 ms at
2 cameras, +2.1 ms at 3 cameras, 5 steps):

```bash
source models/experimental/pi0_5/p150/common/pi05_production.env
export PI05_CHECKPOINT_DIR=$PWD/models/experimental/pi0_5/p150/weights/pi05_base   # env file hardcodes another path
TT_VISIBLE_DEVICES=0 PI0_NUM_CAMERAS=2 PI0_VLM_CHUNK_SIZE=768 PI05_NUM_DENOISE_STEPS=5 \
  python_env/bin/pytest -sq models/experimental/pi0_5/p150/tests/perf/test_perf_ttnn_full_e2e_trace_2cq.py
```

| Denoise steps | 2 cameras | 3 cameras |
|---|---|---|
| **5 steps** | 35.36 ms | 39.43 ms |
| **10 steps** | 50.42 ms | 55.69 ms |

| | Physical Tensix grid | Tensix cores | Usable compute grid (what ttnn reports) |
|---|---|---|---|
| p150a (this board) | 14×10, no harvested columns | 140 | 13×10 = 130 |

Usable = 140 minus one Tensix column reserved for fast dispatch (`DispatchCoreType.WORKER`,
axis `COL`). Verified via firmware `ENABLED_TENSIX_COL=0x3fff`, UMD Tensix harvesting mask
`0x0`, and `device.compute_with_storage_grid_size()` = 13×10.

#### Single Chip p150a, restricted to an 11×10 compute grid

Same board, setup and method as above, with the compute grid capped at 11×10 = 110 cores via
`TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=10,9` (inclusive end core; the dispatch column is unchanged).
The model sizes its configs from `compute_with_storage_grid_size()`; on a grid narrower than 12
columns SigLIP uses its interleaved path instead of the (12, 8) block-sharded one. The extra cost is all
in image encode + VLM prefill (per denoise step is unchanged); e2e PCC 0.9692 vs 0.9787 on 13×10.

```bash
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=10,9 TT_VISIBLE_DEVICES=0 PI0_NUM_CAMERAS=2 PI0_VLM_CHUNK_SIZE=768 \
  PI05_NUM_DENOISE_STEPS=5 python_env/bin/pytest -sq models/experimental/pi0_5/p150/tests/perf/test_perf_ttnn_full_e2e_trace_2cq.py
# Check that no op runs on a core outside the grid (device profiler; defaults to 11x10):
PI0_CORE_GRID=11x10 PI0_NUM_CAMERAS=3 python_env/bin/pytest -sq models/experimental/pi0_5/p150/tests/perf/test_core_grid_bounds.py
```

| Denoise steps | 2 cameras | 3 cameras |
|---|---|---|
| **5 steps** | 36.87 ms (+1.51 vs 13×10) | 42.21 ms (+2.78) |
| **10 steps** | 51.83 ms (+1.41) | 58.40 ms (+2.71) |

**PCC — TTNN vs torch (device 0).** The full-model e2e needs `PI0_UPSTREAM_MASKS=1`
(correct prefix-offset suffix RoPE positions for the base checkpoint; the default
`[0..seq)` positions corrupt the bidirectional suffix attention). `PI0_DENOISE_FP32=1`
tightens Euler-accumulation parity:

```bash
# full model e2e
TT_VISIBLE_DEVICES=0 PI0_DEVICE_ID=0 PI0_UPSTREAM_MASKS=1 PI0_DENOISE_FP32=1 PI0_NUM_CAMERAS=2 \
  python_env/bin/pytest -sq models/experimental/pi0_5/p150/tests/pcc/test_pcc_pi05_model_libero.py

# per-block components (siglip / prefix / suffix / paligemma vs torch)
TT_VISIBLE_DEVICES=0 python_env/bin/pytest -sq \
  models/experimental/pi0_5/p150/tests/pcc/test_pcc_siglip_vs_torch.py \
  models/experimental/pi0_5/p150/tests/pcc/test_pcc_prefix_vs_torch.py \
  models/experimental/pi0_5/p150/tests/pcc/test_pcc_suffix_vs_torch.py \
  models/experimental/pi0_5/p150/tests/pcc/test_pcc_paligemma_vs_torch.py
```

Component PCC clears 0.99 (siglip 0.9950, prefix 0.99998, suffix 0.99987, paligemma
0.9994). Full-model e2e is **0.9259** (10 steps, gated at 0.92). `PI0_WEIGHTS_BF16=1` lifts
it to ~0.978 (5 steps) at a ~60% latency cost.

The same tests with the upstream openpi `pi05_libero` checkpoint (horizon 10; set
`PI05_CHECKPOINT_DIR` to it, nothing else changes), measured on one chip of a BH Galaxy:

| Test | `pi05_base` (horizon 50, same host) | `pi05_libero` (horizon 10) |
|---|---|---|
| **Full model e2e** (10 steps, 2 cams) | 0.9263 | **0.9966** |
| SigLIP vision tower | 0.9942 | 0.9974 |
| Prefix language embedding | 0.99998 | 0.99998 |
| Suffix embed_actions / full embed_suffix | 0.99987 | 0.99980 |
| Suffix project_output | 0.9992 | 0.9967 |
| PaliGemma embed_image | 0.9993 | 0.9997 |
| PaliGemma VLM block 0 | 0.9976 | 0.9984 |

Why `pi05_base` e2e sits at ~0.93 when every component is ≥0.99 (from a diagnostic that runs
torch fp32, torch bf16 and TTNN from the same inputs and the same `x_0`):

- **The test compares a small residual.** On random images/tokens `pi05_base` predicts actions
  with std ≈ 0.07 out of `x_0` with std ≈ 1, so the output is a near-cancellation of the noise
  by the integrated velocity. The velocity itself matches torch to PCC ≥ 0.9997; the same
  absolute error is a few percent of the tiny residual. Component tests compare full-scale
  activations and never see this. The result depends on the inputs: the test's seed is the
  worst of five tried (other seeds 0.97–0.995).
- **It is not bf16 activations or bf8 weights, and it does not build up over the Euler loop.**
  torch with bf16 activations scores 0.9999; torch with weights round-tripped through
  `bfloat8_b` exactly as TTNN stores them scores 0.9995; 1 step scores lower (0.84) than 10
  steps (0.96).
- **The device-side contributor is bf16 accumulation in matmul.** The attention QKV/O-projection
  config (`compute_kernel_config_hifi2` in `tt/ttnn_gemma.py`) uses `fp32_dest_acc_en=False`;
  isolated, those matmuls show a consistent positive mean error (~2e-3) that adds up across
  layers instead of averaging out, and TTNN's action std shrinks (0.053 vs 0.072). Forcing
  `fp32_dest_acc_en=True` on every compute config improves all five seeds tested (mean 0.982 →
  0.992); HiFi4 adds nothing on top. Part of the gap on the test's seed is still unexplained.
  `PI0_EXPERT_MM_LOFI=1` scores higher (0.987) because LoFi's own bias partly cancels this one.

---

## LIBERO simulator rollout

End-to-end benchmark on the four LIBERO suites (`libero_spatial`, `libero_object`,
`libero_goal`, `libero_10`), 10 tasks each.

### One-time setup

```bash
export PI05_SIM=$HOME/pi05_sim        # any writable dir

# 1. PaliGemma tokenizer (~4 MB, public)
curl -L -o $PI05_SIM/paligemma_tokenizer.model \
  https://storage.googleapis.com/big_vision/paligemma_tokenizer.model

# 2. Checkpoint: lerobot pi05_libero_finetuned (default, PUBLIC — no HF login).
#    Downloads + verifies via the loader. This is the LIBERO-validated checkpoint
#    (single-chip 38/40 = 95%). See weights/README.md.
python_env/bin/python models/experimental/pi0_5/p150/weights/download_pi05_libero.py \
  --out $PI05_SIM/pi05_libero_finetuned

# 2b. Optional: upstream openpi pi05_libero (action_horizon 10). The HF mirror is gated
#     (`--variant upstream` above, needs login); the public GCS original converts with
#     openpi's exporter at the same commit as weights/download_pi05_base.sh (~12 GB
#     download, needs uv and ~44 GB RAM). The exporter writes config.json; copy assets/.
export PI05_CACHE=$HOME/pi05_cache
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

# 3. LIBERO from source (the PyPI package is broken)
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git $PI05_SIM/libero_repo

# 4. System packages for headless MuJoCo render
sudo apt install -y libosmesa6 libegl1-mesa xvfb ffmpeg

# 5. Python deps into python_env (uv-managed). robosuite 1.4.0 is REQUIRED
#    (1.5.x breaks libero 0.1.0's import path); do NOT pin numpy (<2 downgrades ttnn).
export VIRTUAL_ENV=$PWD/python_env
#    mujoco must be pinned: an unpinned install pulls 3.17+, which fails robosuite 1.4.0's
#    joint-type assert (AssertionError in get_joint_qpos_addr) when an env is built.
uv pip install "robosuite==1.4.0" "mujoco==3.2.3" bddl easydict cloudpickle gym imageio-ffmpeg
uv pip install --no-deps -e $PI05_SIM/libero_repo

# 6. LIBERO's first import asks "custom dataset path? (Y/N)" on stdin and hangs a
#    non-interactive run. Answer it once; it writes ~/.libero/config.yaml.
echo n | python_env/bin/python -c "import libero.libero"
```

### Run

```bash
export PI05_SIM=$HOME/pi05_sim
source models/experimental/pi0_5/p150/common/pi05_production.env   # perf flags
LIBERO_ENV="PI0_TOKENIZER_PATH=$PI05_SIM/paligemma_tokenizer.model LIBERO_REPO_PATH=$PI05_SIM/libero_repo \
  MUJOCO_GL=osmesa TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PI05_SIM/libero_repo TT_VISIBLE_DEVICES=0"
COMMON="--backend ttnn --steps-sweep 5 --replan-steps 5 \
  --suites libero_spatial libero_object libero_goal libero_10 --task-range 0 9 --num-episodes 1"
R=models/experimental/pi0_5/p150/libero_sim/libero_rollout.py

# lerobot pi05_libero_finetuned (horizon 50, state in prompt — the script's defaults)
env $LIBERO_ENV python_env/bin/python -u $R --checkpoint $PI05_SIM/pi05_libero_finetuned $COMMON

# upstream openpi pi05_libero (setup step 2b): horizon 10, no state in prompt
env $LIBERO_ENV python_env/bin/python -u $R --checkpoint $HOME/pi05_cache/pi05_libero_upstream \
  --action-horizon 10 --state-in-prompt false $COMMON
```

`--num-episodes 1` runs 40 episodes (1 init/task × 10 tasks × 4 suites); `--num-episodes 10`
runs 400. Add `--video-dir <dir>` for per-episode mp4s. `--checkpoint` is passed explicitly
here, so the env file's `PI05_CHECKPOINT_DIR` does not matter.

Machine-specific env vars (not in `pi05_production.env`): `PI0_TOKENIZER_PATH`,
`LIBERO_REPO_PATH`, `MUJOCO_GL=osmesa`, and `TT_METAL_CACHE` if `$HOME/.cache` is a
dangling symlink.

Key flags: `--backend {ttnn | pytorch}` · `--steps-sweep 5` (our path) ·
`--action-horizon 50` / `--state-in-prompt true` (finetuned defaults; pass `10` / `false`
for the upstream openpi checkpoint) · `--replan-steps 5` · `--num-episodes` · `--suites` ·
`--task-range` · `--max-steps` (per-suite defaults: spatial=220, object=280, goal=300, libero_10=520).

### LIBERO success rate (lerobot pi05_libero_finetuned, 1 episode/task × 40 tasks, N=5)

Measured on a single Blackhole chip (`--backend ttnn`, trace replay):

| suite | success |
|---|---|
| libero_spatial | 10/10 |
| libero_object | 10/10 |
| libero_goal | 9/10 |
| libero_10 | 9/10 |
| **GRAND TOTAL** | **38/40 (95.0%)** |

### LIBERO success rate, 400 episodes (10 inits/task × 40 tasks, N=5)

Single chip of a BH Galaxy, `--backend ttnn`, `--steps-sweep 5 --replan-steps 5 --num-episodes 10`
(2026-12-07). The upstream column uses `--action-horizon 10 --state-in-prompt false`:

| suite | lerobot `pi05_libero_finetuned` | upstream openpi `pi05_libero` |
|---|---|---|
| libero_spatial | 100/100 | 99/100 |
| libero_object | 95/100 | 98/100 |
| libero_goal | 98/100 | 99/100 |
| libero_10 | 95/100 | 93/100 |
| **GRAND TOTAL** | **388/400 (97.0%)** | **389/400 (97.25%)** |
| inference per chunk (median) | 50 ms | 45–50 ms |

Every failure is a step-cap timeout. `libero_10` task 8 ("put both moka pots on the stove") is
the hardest task for both checkpoints (3/10 and 7/10 lost). With the finetuned checkpoint about
25% of chunks take ~340 ms instead of 50 ms: the robot state in the prompt changes the prompt's
token count, and with `PI0_UPSTREAM_MASKS=1` that count is part of the trace key, so the trace
is captured again.


---

## Real-robot demo

Drive a real robot with the same TT policy — the LIBERO simulator swapped for live
cameras + a real arm. The policy (`Pi0_5LiberoAdapter.predict_chunk`) runs unchanged;
only the obs source + action sink change. See [`demo/README.md`](demo/README.md).

```bash
# No-hardware smoke on the 1×8 mesh (MockRobot, log-only)
export PI05_CHECKPOINT_DIR=$HOME/pi05_cache/pi05_libero_upstream      # LIBERO setup step 2b
export PI0_TOKENIZER_PATH=$HOME/pi05_sim/paligemma_tokenizer.model     # LIBERO setup step 1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
python_env/bin/python models/experimental/pi0_5/p150/demo/demo_realrobot.py \
  --checkpoint $PI05_CHECKPOINT_DIR --backend ttnn_1x8 --task "pick up the black bowl" --steps 40
```

- `demo/policy.py` — `build_policy()` (opens device/mesh, loads checkpoint) + headless
  `Pi0_5LiberoAdapter` re-export (no LIBERO/MuJoCo needed).
- `demo/robot_runtime.py` — `RobotInterface` (the hardware seam) + `run_realrobot` loop + `MockRobot`.
- `demo/demo_realrobot.py` — in-process CLI (log-only by default; `--enable-motion` to move the arm).
- `demo/policy_server.py` — remote policy server (HTTP/JSON) for a robot on a separate machine.

To run on hardware: implement `RobotInterface` for your cameras + arm and swap it for
`MockRobot` (see the Next steps in `demo/README.md`).

---

## Dtype mapping

Weights and matmul activations default to **`bfloat8_b`** across SigLIP, the VLM, and
the action expert (the validated perf policy — halves DRAM bandwidth). The Gemma
**o-proj and MLP** outputs are promoted to **`bfloat16`** (the bf8-output flips were
reverted after an 800-episode LIBERO sweep showed a 1–2 pp regression); the Gemma
**QKV-projection output** and all **SigLIP** layer outputs stay `bfloat8_b`. The
**KV cache tracks the QKV activation dtype → `bfloat8_b` by default** (it becomes
`bfloat16` only under `PI0_WEIGHTS_BF16=1`, the precision-parity mode, which also lifts
weights + all activations to bf16). Compute kernels are HiFi2 with `fp32_dest_acc_en=True`
for SigLIP/SDPA and `False` for the Gemma matmuls + sharded LN. Live code:
`tt/{ttnn_common,ttnn_siglip,ttnn_paligemma,ttnn_gemma,ttnn_suffix,ttnn_pi0_5_model}.py`.

| Stage | Weights / biases | Matmul output | Notes |
|---|---|---|---|
| Inputs | — | images/state/x_t `bf16`; lang tokens `uint32` | `adarms_cond` precomputed `bf16` |
| SigLIP · 27 layers | `bf8_b` | attn + MLP `bf8_b` | patch-conv weight `bf16`; `fp32_dest_acc_en=True` |
| VLM Gemma-2B · 18 | `bf8_b` | o-proj/MLP `bf16`; QKV `bf8_b` | biases `bf16`; KV cache `bf8_b` (tracks QKV); `fp32_dest_acc_en=False` |
| Expert Gemma-300M · 18 | `bf8_b` | o-proj/MLP `bf16`; QKV `bf8_b` | adaRMS modulation `bf16`; sharded RMSNorm |
| Suffix · 4 linears | `bf8_b` | `bf16` | sincos(t) `fp32`→`bf16` |
| Denoise loop | — | x_t `bf16` | intentionally `bf16` (opt-in fp32 via `PI0_DENOISE_FP32=1`) |

> More bf8 is not strictly better — always re-run a LIBERO sweep (not just PCC)

---

## License

SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
SPDX-License-Identifier: Apache-2.0
