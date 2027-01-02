# SegFormer

## Platforms:
    Wormhole (N300), Blackhole (P100)

## Introduction
This directory runs SegFormer-B0 to B5 at batch size 1: semantic segmentation over 150 classes and image
classification over 1000 classes, which share the four-stage encoder.

SegFormer pairs a hierarchical Transformer encoder, whose attention reduces the keys and values in sequence
length, with a lightweight all-MLP decode head that fuses the features of every stage.
https://arxiv.org/abs/2105.15203

## Variants

`SEGFORMER_VARIANT` selects the variant, `b0` when it is unset; the tests, demos, evaluation and performance
tests all honor it. The variants differ in their channels C and blocks per stage and in the decode head's
width; every stage keeps 1, 2, 5 and 8 heads and the reduction ratios 8, 4, 2 and 1. Each variant runs at the
resolution its segmentation model was fine-tuned on, which its image processor resizes to; the classification
models take 512x512.

| Variant | Segmentation model | Classification model | C per stage | Blocks per stage | Decoder | Input | Parameters (seg / cls) |
|---|---|---|---|---|---|---|---|
| `b0` | `nvidia/segformer-b0-finetuned-ade-512-512` | `nvidia/mit-b0` | 32, 64, 160, 256 | 2, 2, 2, 2 | 256 | 512 | 3.75M / 3.58M |
| `b1` | `nvidia/segformer-b1-finetuned-ade-512-512` | `nvidia/mit-b1` | 64, 128, 320, 512 | 2, 2, 2, 2 | 256 | 512 | 13.72M / 13.66M |
| `b2` | `nvidia/segformer-b2-finetuned-ade-512-512` | `nvidia/mit-b2` | 64, 128, 320, 512 | 3, 4, 6, 3 | 768 | 512 | 27.46M / 24.71M |
| `b3` | `nvidia/segformer-b3-finetuned-ade-512-512` | `nvidia/mit-b3` | 64, 128, 320, 512 | 3, 4, 18, 3 | 768 | 512 | 47.34M / 44.59M |
| `b4` | `nvidia/segformer-b4-finetuned-ade-512-512` | `nvidia/mit-b4` | 64, 128, 320, 512 | 3, 8, 27, 3 | 768 | 512 | 64.11M / 61.36M |
| `b5` | `nvidia/segformer-b5-finetuned-ade-640-640` | `nvidia/mit-b5` | 64, 128, 320, 512 | 3, 6, 40, 3 | 768 | 640 | 84.71M / 81.96M |

```sh
SEGFORMER_VARIANT=b2 pytest --disable-warnings models/demos/vision/segmentation/segformer/tests/pcc/
```

## Prerequisites
- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal) for source code
- Installed: [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)

## Demo

From the repository root, segment 30 [ADE20K](https://www.kaggle.com/datasets/awsaf49/ade20k-dataset)
validation images with trace and two command queues; the demo reports the mean IoU of the reference and of
the TTNN model:

```sh
SEGFORMER_VARIANT=b0 pytest --disable-warnings models/demos/vision/segmentation/segformer/demo/demo_for_semantic_segmentation.py::test_demo_semantic_segmentation
```

With one block per stage the reduced model is not the trained one, so its mean IoU is low, but the TTNN model
follows the reference: 0.101 and 0.098 for B0.

```sh
SEGFORMER_NUM_LAYERS=1 pytest --disable-warnings models/demos/vision/segmentation/segformer/demo/demo_for_semantic_segmentation.py::test_demo_semantic_segmentation
```

The images and annotations are downloaded into `demo/validation_data_ade20k/` (`images/` and `annotations/`);
other images can be put there with their annotation masks, in the same file order.

Classify 100 labelled validation images and report the top-1 accuracy of the reference and of the TTNN model:

```sh
SEGFORMER_VARIANT=b0 pytest --disable-warnings models/demos/vision/segmentation/segformer/demo/demo_for_image_classification.py::test_segformer_classification_demo
```

Results on Blackhole P100, full grid, reference / TTNN; the pixel accuracy is that of the segmentation evaluation
(see [Testing](#testing)):

| Variant | Mean IoU, 30 images | Pixel accuracy | Top-1, 100 images |
|---|---|---|---|
| B0 | 0.225 / 0.228 | 70.02% / 69.98% | 68% / 70% |
| B1 | 0.239 / 0.234 | 70.27% / 70.69% | 67% / 73% |
| B2 | 0.307 / 0.309 | 75.37% / 75.20% | 78% / 77% |
| B3 | 0.263 / 0.263 | 71.32% / 71.73% | 76% / 77% |
| B4 | 0.308 / 0.284 | 74.50% / 73.93% | 81% / 78% |
| B5 | 0.294 / 0.285 | 75.12% / 75.12% | 80% / 80% |

`test_demo_semantic_segmentation_dp` and `test_segformer_classification_demo_dp` run the demos on every device
of a mesh, one image per device.

## Performance

Semantic segmentation, batch 1 per device, at each variant's input size, full grid, Release build;
end-to-end with trace and two command queues, and device kernel throughput:

| Variant | P100 (11x10), end-to-end | P100, device kernel | N300 one chip (8x8), end-to-end | N300 one chip, device kernel |
|---|---|---|---|---|
| B0 | 274 FPS | 407.5 samples/s | 123 FPS | 214.5 samples/s |
| B1 | 140 FPS | 167.5 samples/s | 67 FPS | 77.1 samples/s |
| B2 | 76 FPS | 85.0 samples/s | 35 FPS | 39.5 samples/s |
| B3 | 51 FPS | 55.9 samples/s | 23 FPS | 26.7 samples/s |
| B4 | 38 FPS | 41.4 samples/s | 17 FPS | 20.0 samples/s |
| B5 | 17 FPS | 17.3 samples/s | 8 FPS | 8.5 samples/s |

On both chips of an N300 (`test_segformer_e2e_dp`), B0's end-to-end throughput is 239 FPS.

- Trace + 2CQ end-to-end throughput at batch 1, on one device and on every device of a mesh:

```sh
pytest models/demos/vision/segmentation/segformer/tests/perf/test_e2e_performant.py::test_segformer_e2e
pytest models/demos/vision/segmentation/segformer/tests/perf/test_e2e_performant.py::test_segformer_e2e_dp
```
- Device kernel throughput, against a target for each variant and architecture:

```sh
pytest models/demos/vision/segmentation/segformer/tests/perf/test_perf_device_segformer.py
```

### Minimum requirements

Every variant runs on:

| | Value |
|---|---|
| Chips | 1 (Blackhole P100) |
| Tensix cores | 2 worker cores (2x1, `TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0`), dispatch cores not counted |
| Layers | full depth: the 2 cores run the whole model, `SEGFORMER_NUM_LAYERS` is not needed |

Peak DRAM of semantic segmentation of one image on Blackhole P100, the parameters and inputs resident on the
device plus the most the forward pass allocates on top of them:

| Variant | 2x1 grid | Full grid (11x10) |
|---|---|---|
| B0 | 85.6 MiB | 82.2 MiB |
| B1 | 110.7 MiB | 109.1 MiB |
| B2 | 375.5 MiB | 277.2 MiB |
| B3 | 440.0 MiB | 341.7 MiB |
| B4 | 496.8 MiB | 398.4 MiB |
| B5 | 730.4 MiB | 577.5 MiB |

## Testing

- Use the following command to run every PCC test:

```sh
pytest --disable-warnings models/demos/vision/segmentation/segformer/tests/pcc/
```
- `test_segformer_for_semantic_segmentation.py` and `test_segformer_for_image_classification.py` check the
  whole model against Hugging Face; the other tests check one module each (patch embeddings, attention,
  Mix-FFN, block, encoder, decode head and their parts) for every stage and block.
- The whole-model tests run on an image; the PCC of the segmentation logits on Blackhole P100, full grid, is
  0.9923, 0.9813, 0.9882, 0.9920, 0.9917 and 0.9828 for B0 to B5, against a threshold of 0.979.
- The segmentation evaluation runs the TTNN model with trace and two command queues, and the reference, on the
  ADE20K validation images and reports their IoU, Dice score and pixel accuracy:

```sh
pytest --disable-warnings models/demos/vision/segmentation/segmentation_evaluation/test_segmentation_eval.py::test_segformer_eval
```

### Reduced grid

The model derives its grids from the device, capped at 8x8. Its sharded L1 plan is sized for B0's channels:
on fewer than 64 cores, or for a variant wider than B0, the activations stay in DRAM: the convolutions slice
their DRAM input, and the depthwise convolutions and the decode head's upsample run on slices of their
channels. The tests, demos and evaluation of every variant pass on two worker cores:

```sh
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 pytest models/demos/vision/segmentation/segformer/tests/pcc/
```

The override is the inclusive end coordinate of the worker grid, so `1,0` is a 2x1 grid.

### Reduced layer count

`SEGFORMER_NUM_LAYERS=N` caps each of the four encoder stages at `N` blocks; every stage still runs, as the
decode head takes all of them. The reference is reduced the same way, but the reduced model is not the trained
one. The whole-model tests, demos, evaluation and performance tests support it; the tests of a single block
always use the full model:

```sh
SEGFORMER_NUM_LAYERS=1 pytest models/demos/vision/segmentation/segformer/tests/pcc/test_segformer_for_semantic_segmentation.py
```

## Project Structure

```
models/demos/vision/segmentation/segformer/
├── common.py   # Loads the Hugging Face models and configs, honors SEGFORMER_VARIANT and SEGFORMER_NUM_LAYERS
├── demo/       # Segmentation and classification demos, dataset download
├── runner/     # Trace with two command queues, model setup and PCC check
├── tests/
│   ├── pcc/    # PCC tests of the whole models and of every module, with their parameter preprocessing
│   └── perf/   # End-to-end and device performance
└── tt/         # TTNN implementation, one file per module
```

## Model Structure

SegFormer-B0 (`SegformerForSemanticSegmentation`, `nvidia/segformer-b0-finetuned-ade-512-512`), with the four
stages and their two blocks folded into one; C, the heads and the reduction ratio R of each stage are noted
at the right. The other variants have the same modules, with the C, blocks per stage and decoder width of the
[Variants](#variants) table in place of B0's 32-256, 2 and 256.

```
SegformerForSemanticSegmentation(
  (segformer): SegformerModel(
    (stages): ModuleList(
      (0-3): 4 x SegformerStage(                                C = 32, 64, 160, 256; heads 1, 2, 5, 8; R = 8, 4, 2, 1
        (patch_embeddings): SegformerOverlapPatchEmbeddings(
          (proj): Conv2d(3, 32, kernel_size=(7, 7), stride=(4, 4), padding=(3, 3))    stages 1-3: C_prev -> C, 3x3, stride 2
          (layer_norm): LayerNorm((C,), eps=1e-05, elementwise_affine=True)
        )
        (blocks): ModuleList(
          (0-1): 2 x SegformerLayer(
            (layernorm_before): LayerNorm((C,), eps=1e-05, elementwise_affine=True)
            (attention): SegformerAttention(
              (q_proj): Linear(in_features=C, out_features=C, bias=True)
              (k_proj): Linear(in_features=C, out_features=C, bias=True)
              (v_proj): Linear(in_features=C, out_features=C, bias=True)
              (o_proj): Linear(in_features=C, out_features=C, bias=True)
              (sequence_reduction): SegformerSequenceReduction(                   R > 1 only
                (sequence_reduction): Conv2d(C, C, kernel_size=(R, R), stride=(R, R))
                (layer_norm): LayerNorm((C,), eps=1e-05, elementwise_affine=True)
              )
            )
            (drop_path): Identity()
            (layernorm_after): LayerNorm((C,), eps=1e-05, elementwise_affine=True)
            (mlp): SegformerMixMLP(
              (fc1): Linear(in_features=C, out_features=4C, bias=True)
              (dwconv): SegformerDepthWiseConv(
                (dwconv): Conv2d(4C, 4C, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=4C)
              )
              (activation_fn): GELUActivation()
              (fc2): Linear(in_features=4C, out_features=C, bias=True)
              (dropout): Dropout(p=0.0, inplace=False)
            )
            (hidden_dropout): Dropout(p=0.0, inplace=False)
          )
        )
        (layer_norm): LayerNorm((C,), eps=1e-05, elementwise_affine=True)
      )
    )
  )
  (decode_head): SegformerDecodeHead(
    (linear_projections): ModuleList(
      (0-3): 4 x SegformerMLP(
        (proj): Linear(in_features=C, out_features=256, bias=True)
      )
    )
    (linear_fuse): Conv2d(1024, 256, kernel_size=(1, 1), stride=(1, 1), bias=False)
    (batch_norm): BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (activation): ReLU()
    (dropout): Dropout(p=0.1, inplace=False)
    (classifier): Conv2d(256, 150, kernel_size=(1, 1), stride=(1, 1))
  )
)
```

At 512x512 the stages run at 128x128, 64x64, 32x32 and 16x16 tokens, and the sequence reduction leaves 256
key and value tokens in each; at B5's 640x640 they run at 160x160 to 20x20, with 400 key and value tokens. The decode head upsamples the four projections to 128x128 before `linear_fuse`.
`SegformerForImageClassification` (`nvidia/mit-b0`) has the same encoder and a `Linear(256, 1000)` classifier
(`Linear(512, 1000)` in B1-B5) on the mean of the last stage's tokens instead of the decode head.

Indented under each file are the modules from the tree it implements, with the class in parentheses.

```
tt/ttnn_segformer_for_semantic_segmentation.py
    SegformerForSemanticSegmentation (TtSegformerForSemanticSegmentation)

tt/ttnn_segformer_for_image_classification.py
    SegformerForImageClassification (TtSegformerForImageClassification)

tt/ttnn_segformer_model.py
    SegformerModel (TtSegformerModel)

tt/ttnn_segformer_encoder.py
    stages, with each stage's layer_norm (TtSegformerEncoder)

tt/ttnn_segformer_overlap_patch_embeddings.py
    SegformerOverlapPatchEmbeddings (TtSegformerOverlapPatchEmbeddings)

tt/ttnn_segformer_layer.py
    SegformerLayer (TtSegformerLayer)

tt/ttnn_segformer_attention.py
    SegformerAttention (TtSegformerAttention)

tt/ttnn_segformer_efficient_selfattention.py
    SegformerAttention up to o_proj, with the sequence reduction (TtSegformerEfficientSelfAttention)

tt/ttnn_segformer_selfoutput.py
    o_proj (TtSegformerSelfOutput)

tt/ttnn_segformer_mix_ffn.py
    SegformerMixMLP (TtSegformerMixFFN)

tt/ttnn_segformer_dwconv.py
    SegformerDepthWiseConv (TtSegformerDWConv)

tt/ttnn_segformer_decode_head.py
    SegformerDecodeHead, with batch_norm folded into linear_fuse (TtSegformerDecodeHead)

tt/ttnn_segformer_mlp.py
    SegformerMLP (TtSegformerMLP)

tt/common.py
    the convolutions (Conv), grid and L1/DRAM helpers
```

## Details
- Entry points are `TtSegformerForSemanticSegmentation` and `TtSegformerForImageClassification`; they derive
  their grids from the device, and `create_custom_mesh_preprocessor` in the matching test in `tests/pcc/`
  prepares their parameters from the Hugging Face model.
- Batch size: 1 per device
- Input: 3x512x512 (3x640x640 for B5's segmentation); output: 150 class logits per pixel at a quarter of the
  input side, or 1000 class logits.
- Parameters: see the [Variants](#variants) table.
