# SegFormer

## Platforms:
    Wormhole (N300), Blackhole (P100)

## Introduction
This directory runs SegFormer-B0 at batch size 1 and 512x512 input: semantic segmentation over 150 classes
(`nvidia/segformer-b0-finetuned-ade-512-512`) and image classification over 1000 classes (`nvidia/mit-b0`),
which share the four-stage encoder.

SegFormer pairs a hierarchical Transformer encoder, whose attention reduces the keys and values in sequence
length, with a lightweight all-MLP decode head that fuses the features of every stage.
https://arxiv.org/abs/2105.15203

## Prerequisites
- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal) for source code
- Installed: [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)

## Demo

From the repository root, segment 30 [ADE20K](https://www.kaggle.com/datasets/awsaf49/ade20k-dataset)
validation images with trace and two command queues; the demo reports the mean IoU of the reference and of
the TTNN model:

```sh
pytest --disable-warnings models/demos/vision/segmentation/segformer/demo/demo_for_semantic_segmentation.py::test_demo_semantic_segmentation
```

On Blackhole P100 the mean IoU over the 30 images is 0.225 for the reference and 0.228 for the TTNN model.
With one block per stage the reduced model is not the trained one, so its mean IoU is low, but the TTNN model
follows the reference: 0.101 and 0.098.

```sh
SEGFORMER_NUM_LAYERS=1 pytest --disable-warnings models/demos/vision/segmentation/segformer/demo/demo_for_semantic_segmentation.py::test_demo_semantic_segmentation
```

The images and annotations are downloaded into `demo/validation_data_ade20k/` (`images/` and `annotations/`);
other images can be put there with their annotation masks, in the same file order.

Classify 100 labelled validation images and report the top-1 accuracy of the reference and of the TTNN model,
68% and 70% on Blackhole P100:

```sh
pytest --disable-warnings models/demos/vision/segmentation/segformer/demo/demo_for_image_classification.py::test_segformer_classification_demo
```

`test_demo_semantic_segmentation_dp` and `test_segformer_classification_demo_dp` run the demos on every device
of a mesh, one image per device.

## Performance

Semantic segmentation, batch 1 per device, 512x512 input, full grid, Release build:

| Card | End-to-end, trace + 2CQ | Device kernel | Commit |
|---|---|---|---|
| Blackhole P100 (11x10) | 274 FPS | 409.5 samples/s | 3c60c3f07c3 |
| Wormhole N300, one chip (8x8) | 125 FPS | 218.15 samples/s | 3c60c3f07c3 |

On both chips of an N300 (`test_segformer_e2e_dp`), the end-to-end throughput is 239 FPS.

- Trace + 2CQ end-to-end throughput at batch 1, on one device and on every device of a mesh:

```sh
pytest models/demos/vision/segmentation/segformer/tests/perf/test_e2e_performant.py::test_segformer_e2e
pytest models/demos/vision/segmentation/segformer/tests/perf/test_e2e_performant.py::test_segformer_e2e_dp
```
- Device kernel throughput, against a target for each architecture:

```sh
pytest models/demos/vision/segmentation/segformer/tests/perf/test_perf_device_segformer.py
```

### Minimum requirements

| | Value |
|---|---|
| Chips | 1 (Blackhole P100) |
| Tensix cores | 2 worker cores (2x1, `TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0`), dispatch cores not counted |
| Peak DRAM | 92.3 MiB, one 1x3x512x512 image (82.2 MiB on the full grid) |
| Layers | full depth: the 2 cores run the whole model, `SEGFORMER_NUM_LAYERS` is not needed |

## Testing

- Use the following command to run every PCC test:

```sh
pytest --disable-warnings models/demos/vision/segmentation/segformer/tests/pcc/
```
- `test_segformer_for_semantic_segmentation.py` and `test_segformer_for_image_classification.py` check the
  whole model against Hugging Face; the other tests check one module each (patch embeddings, attention,
  Mix-FFN, block, encoder, decode head and their parts) for every stage and block.
- The segmentation evaluation runs the TTNN model with trace and two command queues, and the reference, on the
  ADE20K validation images and reports their IoU, Dice score and pixel accuracy:

```sh
pytest --disable-warnings models/demos/vision/segmentation/segmentation_evaluation/test_segmentation_eval.py::test_segformer_eval
```

### Reduced grid

The model derives its grids from the device, capped at 8x8. On fewer than 64 cores the activations stay in
DRAM: the convolutions slice their DRAM input, and the depthwise convolutions and the decode head's upsample
run on slices of their channels. The tests, demos and evaluation pass on two worker cores:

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
├── common.py   # Loads the Hugging Face models and configs, honors SEGFORMER_NUM_LAYERS
├── configs/    # Hugging Face configs of the two models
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
at the right.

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

The stages run at 128x128, 64x64, 32x32 and 16x16 tokens, and the sequence reduction leaves 256 key and value
tokens in each. The decode head upsamples the four projections to 128x128 before `linear_fuse`.
`SegformerForImageClassification` (`nvidia/mit-b0`) has the same encoder and a `Linear(256, 1000)` classifier
on the mean of the last stage's tokens instead of the decode head.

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
- Input: 3x512x512; output: 150 class logits per pixel at 128x128, or 1000 class logits.
- Parameters: 3.75M (segmentation), 3.58M (classification).
