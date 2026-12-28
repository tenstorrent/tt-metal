# Swin v1

## Platforms:
    Wormhole (N150, N300), Blackhole (P100)

## Introduction
This directory runs the Swin Transformer (v1) image classifiers on device, at batch size 1 and a
224x224 input, the resolution the Hugging Face classifiers were trained at: the patch embedding,
four stages of Swin blocks with patch merging between them, the final LayerNorm and the
classification head. One implementation serves every variant; the widths, block counts and head
counts come from the Hugging Face model's config. Without `SWIN_VARIANT`, every test and the demo
run Swin-S.

Swin is a hierarchical vision transformer that computes self-attention within non-overlapping
7x7 windows, shifting the windows in every second block so that neighbouring windows exchange
information; patch merging halves the resolution and doubles the channels between stages.
https://arxiv.org/abs/2103.14030

## Variants

`SWIN_VARIANT` picks the variant for the tests, the demo and the reference; the default is `small`.

| `SWIN_VARIANT` | Hugging Face model | C | Blocks per stage | Heads per stage | Parameters |
|---|---|---|---|---|---|
| `tiny` | `microsoft/swin-tiny-patch4-window7-224` | 96 | 2, 2, 6, 2 | 3, 6, 12, 24 | 28.3M |
| `small` (default) | `microsoft/swin-small-patch4-window7-224` | 96 | 2, 2, 18, 2 | 3, 6, 12, 24 | 49.6M |
| `base` | `microsoft/swin-base-patch4-window7-224` | 128 | 2, 2, 18, 2 | 4, 8, 16, 32 | 87.8M |
| `large` | `microsoft/swin-large-patch4-window7-224` | 192 | 2, 2, 18, 2 | 6, 12, 24, 48 | 196.5M |

```sh
SWIN_VARIANT=base pytest --disable-warnings models/experimental/swin_v1/tests/pcc/
```

Every matmul and the patch embedding's convolution run at HiFi2 math fidelity, for every variant
(`SWIN_MATH_FIDELITY` in `common.py`); with LoFi the pretrained classifiers' PCC falls below 0.98.

## Prerequisites

- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal) for source code
- Installed: [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)

## Demo

From the repository root, classify images with trace and two command queues (Swin-S unless
`SWIN_VARIANT` names another variant):

```sh
pytest models/experimental/swin_v1/demo/demo.py::test_swin_demo
```

By default the demo runs 100 random 224x224 images, which only shows that the model runs end to end.

To see the predictions, set `SWIN_IMAGE_DIR` to a labelled image folder: one subfolder per class,
named by the classifier's class index (`0` to `999`), holding that class's images. The demo then
classifies the first 100 images, taking one class after another, logs the expected and the predicted
label of each, and the top-1 accuracy over them:

```sh
SWIN_IMAGE_DIR=<folder> pytest models/experimental/swin_v1/demo/demo.py::test_swin_demo
```

The images are prepared as the Hugging Face model's image processor prepares its inputs: the whole
image resized to 224x224 with bicubic interpolation, then normalized.

`test_swin_demo_dp` runs the same demo on every device of a mesh, one image per device.

## Performance

Batch 1 per device, 224x224 input, full grid, HiFi2 math fidelity, Release build:

| Variant | Card | End-to-end, trace + 2CQ | Device kernel |
|---|---|---|---|
| Tiny | Blackhole P100 (11x10) | 147 FPS | 158.35 samples/s |
| Tiny | Wormhole N300, one chip (8x8) | 78 FPS | 83.51 samples/s |
| Small | Blackhole P100 (11x10) | 83 FPS | 86.93 samples/s |
| Small | Wormhole N300, one chip (8x8) | 42 FPS | 45.06 samples/s |
| Base | Blackhole P100 (11x10) | 64 FPS | 67.20 samples/s |
| Base | Wormhole N300, one chip (8x8) | 33 FPS | 34.39 samples/s |
| Large | Blackhole P100 (11x10) | 43 FPS | 44.46 samples/s |
| Large | Wormhole N300, one chip (8x8) | 22 FPS | 22.55 samples/s |

On both chips of an N300 (`test_e2e_performant_dp`), Swin-S's end-to-end throughput is 84 FPS.

- Trace + 2CQ end-to-end throughput at batch 1, on one device and on every device of a mesh:

```sh
pytest models/experimental/swin_v1/tests/perf/test_e2e_performant.py::test_e2e_performant
pytest models/experimental/swin_v1/tests/perf/test_e2e_performant.py::test_e2e_performant_dp
```
- Device kernel throughput; its targets are Swin-S's, on Blackhole and on Wormhole, so for another
  variant it reports the throughput outside the expected range without failing:

```sh
pytest models/experimental/swin_v1/tests/perf/test_perf.py::test_perf_device_bare_metal_swin_v1
```

### Minimum requirements

| | Value |
|---|---|
| Chips | 1 (Blackhole P100) |
| Tensix cores | 2 worker cores (2x1, `TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0`), dispatch cores not counted, every variant |
| Layers | full depth: the 2 cores run the whole model, `SWIN_NUM_LAYERS` is not needed |

Peak DRAM on 2x1, one 1x3x224x224 image (resident after the first inference + the peak above it):

| Variant | Peak DRAM |
|---|---|
| Tiny | 76.2 MiB (66.4 + 9.7) |
| Small | 122.3 MiB (112.5 + 9.7) |
| Base | 201.3 MiB (190.0 + 11.3) |
| Large | 420.6 MiB (404.4 + 16.2) |

## Testing

The tests run Swin-S unless `SWIN_VARIANT` names another variant.

- `test_ttnn_swin_transformer.py` runs the whole model on a random 224x224 input, with random and
  with pretrained weights, and checks its logits against the PyTorch reference:

```sh
pytest --disable-warnings models/experimental/swin_v1/tests/pcc/test_ttnn_swin_transformer.py
```
- The other tests in `tests/pcc/` check one module each (MLP, patch merging, shifted window
  attention, Swin block) of every stage against the matching module of the reference:

```sh
pytest --disable-warnings models/experimental/swin_v1/tests/pcc/
```
- `tests/unit/` is not run in CI. Its test checks the window attention on non-square stage-1 maps
  (128x64 and 64x128), whose height and width get different window padding; run it on changes
  to the attention's padding or window partition:

```sh
pytest --disable-warnings models/experimental/swin_v1/tests/unit/
```

### PCC per variant

`test_ttnn_swin_transformer.py`, random / pretrained weights (threshold 0.99 / 0.98). Every variant
passes the 25 PCC tests and the `tests/unit/` test on each device below, and on Blackhole also on 2x1.

| Variant | Blackhole P100 (11x10) | Blackhole P100 (2x1) | Wormhole N300, one chip (8x8) |
|---|---|---|---|
| Tiny | 0.99914 / 0.99416 | 0.99914 / 0.99416 | 0.99914 / 0.99413 |
| Small | 0.99903 / 0.99278 | 0.99903 / 0.99278 | 0.99902 / 0.99330 |
| Base | 0.99870 / 0.99439 | 0.99870 / 0.99439 | 0.99869 / 0.99546 |
| Large | 0.99696 / 0.98810 | 0.99696 / 0.98810 | 0.99701 / 0.98960 |

### Reduced grid

The model derives its plan from the device's grid: matmuls and the input are height-sharded over
the largest number of cores that divides their tile rows. Where the largest activation, the
stage-1 MLP's hidden layer, does not fit in the cores' L1, every activation goes to DRAM and the
patch embedding's convolution slices its DRAM input. The tests and the demo pass on two worker
cores:

```sh
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 pytest models/experimental/swin_v1/tests/pcc/
```

The override is the inclusive end coordinate of the worker grid, so `1,0` is a 2x1 grid.

### Reduced layer count

`SWIN_NUM_LAYERS=N` caps every stage at `N` blocks, so Swin-S's `[2, 2, 18, 2]` becomes
`[1, 1, 1, 1]` at `N=1` and `[2, 2, 2, 2]` at `N=2`. Every stage and patch merging still runs,
and `N=2` is the smallest count that runs the shifted windows. The reference is reduced the same
way. The end-to-end test, the performance tests and the demo read it; the module tests always use
the full model:

```sh
SWIN_NUM_LAYERS=1 pytest models/experimental/swin_v1/tests/pcc/test_ttnn_swin_transformer.py
```

## Project Structure

```
models/experimental/swin_v1/
├── common.py              # Reference model and image preprocessing from Hugging Face, math fidelity, SWIN_VARIANT, SWIN_NUM_LAYERS
├── demo/demo.py           # Image classification demo, trace + 2CQ
├── runner/
│   ├── performant_runner.py        # Trace + 2CQ capture and execution
│   └── performant_runner_infra.py  # Model setup, input placement, PCC check
├── tests/
│   ├── pcc/
│   │   ├── test_ttnn_swin_transformer.py           # E2E PCC; parameter preprocessing
│   │   ├── test_ttnn_swin_transformer_block.py     # Swin block PCC
│   │   ├── test_ttnn_shifted_window_attention.py   # Shifted window attention PCC
│   │   ├── test_ttnn_mlp.py                        # MLP PCC
│   │   └── test_ttnn_patchmerging.py               # Patch merging PCC
│   ├── unit/
│   │   └── test_nonsquare_attention.py             # Window attention on non-square maps, not in CI
│   └── perf/
│       ├── test_e2e_performant.py  # End-to-end throughput
│       └── test_perf.py            # Device kernel throughput
└── tt/
    ├── common.py                        # Conv, linear, attention masks, grid and L1/DRAM helpers
    ├── tt_swin_transformer.py           # TTNN implementation of the whole model
    ├── tt_swin_transformer_block.py     # Swin block
    ├── tt_shifted_window_attention.py   # Window attention, shifted or not
    ├── tt_mlp.py                        # Block MLP
    └── tt_patchmerging.py               # Patch merging
```

## Model Structure

`SwinForImageClassification` from Hugging Face `transformers`, shown for Swin-S
(`microsoft/swin-small-patch4-window7-224`), the repeated blocks folded and the dropouts, which do
nothing at inference, left out. The other variants differ only in C, the blocks per stage and the
heads per stage (see [Variants](#variants)):

```
SwinForImageClassification(
  (swin): SwinModel(
    (embeddings): SwinEmbeddings(
      (patch_embeddings): SwinPatchEmbeddings(
        (projection): Conv2d(3, 96, kernel_size=(4, 4), stride=(4, 4))
      )
      (norm): LayerNorm((96,), eps=1e-05, elementwise_affine=True)
    )
    (encoder): SwinEncoder(
      (layers): 4 x SwinStage(                C = 96, 192, 384, 768 channels; 3, 6, 12, 24 heads
        (blocks): 2, 2, 18, 2 x SwinLayer(    regular windows, then shifted by 3 in every second block
          (attention): SwinAttention(
            (q_proj): Linear(in_features=C, out_features=C, bias=True)
            (k_proj): Linear(in_features=C, out_features=C, bias=True)
            (v_proj): Linear(in_features=C, out_features=C, bias=True)
            (o_proj): Linear(in_features=C, out_features=C, bias=True)
            (relative_position_bias): SwinRelativePositionBias()
          )
          (layernorm_before): LayerNorm((C,), eps=1e-05, elementwise_affine=True)
          (layernorm_after): LayerNorm((C,), eps=1e-05, elementwise_affine=True)
          (mlp): SwinMLP(
            (activation_fn): GELUActivation()
            (fc1): Linear(in_features=C, out_features=4C, bias=True)
            (fc2): Linear(in_features=4C, out_features=C, bias=True)
          )
        )
        (downsample): SwinPatchMerging(       stages 1-3 only
          (reduction): Linear(in_features=4C, out_features=2C, bias=False)
          (norm): LayerNorm((4C,), eps=1e-05, elementwise_affine=True)
        )
      )
    )
    (layernorm): LayerNorm((768,), eps=1e-05, elementwise_affine=True)
    (pooler): AdaptiveAvgPool1d(output_size=1)
  )
  (classifier): Linear(in_features=768, out_features=1000, bias=True)
)
```

Each block applies `layernorm_before`, the attention, `layernorm_after` and the MLP, with a residual
connection around the attention and around the MLP; patch merging concatenates each 2x2 group of
patches into 4C channels before its LayerNorm and reduction.

Indented under each file are the modules from the tree it implements, with the class or function
in parentheses.

```
tt/tt_swin_transformer.py
    SwinForImageClassification (TtSwinTransformer)
    embeddings, encoder.layers, layernorm, pooler, classifier

tt/tt_swin_transformer_block.py
    SwinLayer (TtSwinTransformerBlock)

tt/tt_shifted_window_attention.py
    SwinAttention with the window partition, shift and attention mask (TtShiftedWindowAttention)

tt/tt_mlp.py
    SwinMLP (TtMLP)

tt/tt_patchmerging.py
    SwinPatchMerging (TtPatchMerging)

tt/common.py
    patch_embeddings.projection (Conv)
    the MLP and patch-merging Linear layers, height-sharded where they fit (linear)
```

## Details
- Entry point is `TtSwinTransformer` in `tt/tt_swin_transformer.py`; it derives its grids from the
  device. `create_custom_mesh_preprocessor` in `tests/pcc/test_ttnn_swin_transformer.py` prepares its
  parameters from the Hugging Face model, and `preprocess_attn_mask` in `tt/common.py` its
  shifted-window attention masks.
- Batch size: 1 per device
- Input: 3x224x224, bfloat16; output: 1000 class logits.
- Math fidelity: HiFi2 for the matmuls and the convolution, every variant.
- Parameters: 28.3M (Tiny), 49.6M (Small), 87.8M (Base), 196.5M (Large); Swin-S's weights are
  99 MB in bfloat16. The patch embedding's LayerNorm and the classifier are bfloat8_b.

### Owner: [HariniMohan0102](https://github.com/HariniMohan0102)
