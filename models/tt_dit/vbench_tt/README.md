# vbench_tt: VBench and CLIP scoring on Tenstorrent devices

tt-dit gates its video models (Wan2.2 today) on VBench quality metrics and a CLIP score. Upstream VBench
runs its models on the CPU, which costs about 76 s per 480p Wan2.2 T2V clip. `vbench_tt` produces the
same scores with the models running on a Tenstorrent mesh, in about 5.6 s per clip on a 2x2 Blackhole
QuietBox. Gates that render several clips can therefore score them on the device in about a minute.

## What it scores

| Metric | Model | Device port |
|---|---|---|
| subject_consistency | DINO ViT-B/16 | `tt/vit_models.py` |
| background_consistency | CLIP ViT-B/32 (VBench's) | `tt/vit_models.py` |
| clip_score | open_clip ViT-B/32, OpenAI weights (image and text) | `tt/vit_models.py` |
| motion_smoothness | AMT frame interpolation | `tt/amt.py` |
| dynamic_degree | RAFT optical flow | `tt/raft.py` |
| imaging_quality | MUSIQ | `tt/musiq.py` |
| temporal_flickering | none (frame differences) | runs on the host for both backends |
| aesthetic_quality | OpenAI CLIP ViT-L/14 image tower, LAION linear head | `tt/vit_models.py` (the head runs on the host) |
| overall_consistency | ViCLIP ViT-L/14 video tower (joint space-time attention over 8 frames), CLIP text tower | `tt/vit_models.py` (the text tower runs on the host, once per prompt) |

These are every VBench dimension that scores a custom prompt meaningfully. The Wan2.2 tests score the
first five and the CLIP score; the perf harness can ask for any of them
(`models/tt_dit/perf_specs/README.md`).

VBench's prompt-adherence dimensions check a clip against its VBench prompt's entry in
`VBench_full_info.json`, so they score only clips made from VBench's own prompts (the scorer's `info`
argument; `models/tt_dit/perf_specs/wan2_2/prompts/`). They run VBench's models on the CPU on both
backends; neither model is ported:

| Metric | Model | What counts |
|---|---|---|
| object_class | GRiT ViT-B object detector | share of 16 frames whose top detection names the object |
| multiple_objects | GRiT ViT-B object detector | share of frames whose top detection names both objects |
| color | GRiT ViT-B dense captioner | among frames captioning the object with a colour, the share with the prompt's colour |
| spatial_relationship | GRiT ViT-B object detector | VBench's position score for the best pair of the two objects, per frame |
| human_action | UMT ViT-L/16, Kinetics-400 | 1 if the action is among the top-5 classes at sigmoid >= 0.85 |

GRiT needs detectron2, and its weights come from VBench's Hugging Face mirror
(`OpenGVLab/VBench_Used_Models`): the Azure URL VBench 0.1.5 downloads from refuses public access.

`temporal_flickering` is VBench's mean frame-to-frame change. VBench means it for static scenes; on
moving video it mostly measures how much the video moves. The perf harness's `artifact.flicker`
(temporal second difference) separates jitter from motion.

## How it works

- **`scorer.py`** reimplements VBench 0.1.5's per-metric math: preprocessing, frame sampling, similarity
  and thresholds. Only the models' forward passes are swappable, behind a `Models` backend:
  - `TorchModels` (`backend="cpu"`) runs VBench's own torch models the way VBench does, so its scores
    match VBench exactly.
  - `TTModels` (`backend="tt"`, `tt/models.py`) builds device ports from the same loaded torch weights,
    so the two backends have one source of truth.

  `Scorer` loads each model once per process and decodes each video once. `score_clip` is the entry
  point that `vbench_bundle` manifests name.
- **Data parallel.** Each port replicates its weights on every chip and shards the batch (frames or
  frame pairs) across the mesh. Any mesh shape works; the batch is padded to a multiple of the chip
  count.
- **Precision.** Weights and activations are bf16, with HiFi4 math and fp32 accumulation. Where bf16
  biases a score, the ports stay in fp32:
  - The ViT encoders keep the residual stream, softmax and GELU in fp32.
  - RAFT's correlation lookup blends in fp32, and so does its final flow upsampling.
  - AMT's final full-resolution warps of the input frames run on the host in fp32. `ttnn.grid_sample`
    reads its input at bf16 precision, which put about one grey level of error into every interpolated
    frame of a bright clip and moved `motion_smoothness` out of tolerance.

  The module docstrings explain each choice.
- **Shared pieces:**
  - `tt/vit.py`: the ViT encoder used by DINO, both CLIPs and MUSIQ's transformer.
  - `tt/conv.py`: conv2d with a calibrated DRAM slicing per input shape.
  - `tt/corr.py`: RAFT and AMT's correlation pyramid and lookup, built on `ttnn.gather`.

## How it is checked against the reference

`SCORE_TOLERANCE` in `scorer.py` sets how far a device score may sit from the CPU reference on one clip.
The reference is VBench itself for the VBench metrics, and the `cpu` backend for the CLIP score.
`dynamic_degree` is a yes/no answer, so it must match exactly. Three checks enforce it:

1. **`tests/unit/test_vbench_tt_parity.py`** is the reference check. Model gates score on the device
   only, and rely on it. It runs in three tier-1 CI jobs named "TT-DiT VBench device port vs CPU
   reference unit tests", one per group of sizes, on a single-card `bh_p150`. That is the same
   Blackhole chip as `bh_quietbox_2`, whose runners are much busier; `bh_p150b_civ2` can't download
   the CLIP and RAFT weights through its proxy. The test runs only on Blackhole and skips elsewhere.
   It has two kinds of test:
   - `test_scores_match_cpu_vbench` scores committed Wan2.2 clips (`tests/unit/media/`) with VBench on
     the CPU and with the device. Every metric must agree within `SCORE_TOLERANCE`. It runs at every
     size a model gates on with the device scorer, because each size compiles its own kernels and
     slicing: 832x480 and 1280x720 (Wan2.2 T2V and the perf tests), and the Wan2.2 I2V pipeline test's
     768x512 and 1168x768. Gating at a new size on the device means adding a clip to `SCORE_CLIPS` first.
   - One test per model compares the port's output with the torch model's, by PCC and model-specific
     error bounds, so a regression points at a model.
2. **`cross_check.py`** scores a whole rendered bundle both ways. It fails on any per-clip disagreement,
   or if the device scores miss the bundle's gate. It is a manual tool, for renders the parity test does
   not cover yet, such as a new model or resolution.
3. **`utils/vbench_timing.py --backend cpu|tt`** times and scores bundles per metric. It is how the
   tolerances and speedups were measured.

## Checking a change locally

You need the VBench dependencies (`models/tt_dit/utils/vbench-requirements.txt`) and a Blackhole
machine. First-time model downloads go to `~/.cache/vbench`, or to `VBENCH_CACHE_DIR` if it is set.

```bash
source python_env/bin/activate && export PYTHONPATH=$PWD

# The CI check: end-to-end scores against VBench at every gated size, plus every port against its torch
# model (a few minutes with a warm kernel cache; about 15 on an empty one).
pytest models/tt_dit/tests/unit/test_vbench_tt_parity.py

# One model while iterating on its port.
pytest models/tt_dit/tests/unit/test_vbench_tt_parity.py -k raft

# Your own clip.
VBENCH_TT_TEST_VIDEO=clip.mp4 VBENCH_TT_TEST_PROMPT="..." pytest models/tt_dit/tests/unit/test_vbench_tt_parity.py

# A rendered bundle (see below), clip by clip against VBench, with the gate.
python -m models.tt_dit.vbench_tt.cross_check --bundle DIR

# Timings and scores per metric, to compare before and after a change.
python -m models.tt_dit.utils.vbench_timing --bundle DIR --backend tt --out tt.json
python -m models.tt_dit.utils.vbench_timing --bundle DIR --backend cpu --out cpu.json
```

Environment variables:

| Variable | Effect |
|---|---|
| `VBENCH_TT_MESH=RxC` | Score on an RxC mesh. The default is every local chip. |
| `VBENCH_TT_MODELS=raft,amt` | Run only these models on the device; the rest stay on the CPU. Useful to isolate one port. |

## Using it to gate a model's quality

A test renders its gate clips into a bundle (`models/tt_dit/utils/vbench_bundle.py`): several seeds of
each prompt, plus a manifest with each prompt's floors. The gate is each prompt's mean over its seeds.
The device scorer needs a mesh with L1_SMALL reserved, which a model test's mesh usually lacks, so it
scores only after the test has released its devices. There are three ways to run it:

```bash
# 1. Wan2.2 perf test, scored on the device once the test's mesh is closed (single host). The device is
#    the default; VBENCH_SCORER=cpu scores with VBench itself.
RUN_VBENCH=1 pytest models/tt_dit/tests/models/wan2_2/test_performance_wan.py -k "2x2_sp0tp1 and resolution_480p and t2v"

# 2. Export the bundle, then score it in a separate step. CI does this on QuietBox and on multihost
#    runs, where the step runs on the first host. The Wan2.2 test's manifest already names the device
#    scorer; --scorer sets it for any bundle.
RUN_VBENCH=1 VBENCH_EXPORT_DIR=/tmp/vbench pytest models/tt_dit/tests/models/wan2_2/test_performance_wan.py -k ...
python -m models.tt_dit.utils.vbench_bundle evaluate --bundle /tmp/vbench \
    --scorer models.tt_dit.vbench_tt.scorer:score_clip --scorer-kwargs '{"backend": "tt"}'

# 3. Instead of 2, also check every clip against VBench on the CPU (for renders the parity test does not cover).
python -m models.tt_dit.vbench_tt.cross_check --bundle /tmp/vbench
```

To gate another model, render a bundle from its test with `vbench_bundle.create_bundle`, `clip_path`
and `write_manifest`, then score it with any of the commands above. From Python:

```python
from models.tt_dit.vbench_tt.scorer import close_scorer, score_clip

scores = score_clip("clip.mp4", prompt="...", dimensions=["subject_consistency", "dynamic_degree"], backend="tt")
close_scorer("tt")  # release the mesh
```

The first clip in a process pays for model loading and kernel compilation, roughly 1-2 minutes on a cold
kernel cache. Later clips cost only the per-clip time.
