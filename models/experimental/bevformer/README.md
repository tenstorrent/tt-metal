# BEVFormer

## Platforms:
    Blackhole (P100, P150)

## Introduction
This directory runs BEVFormer end to end on device, base by default and tiny or small through the
bundled configs in `config/`: six camera images through the ResNet backbone (ResNet101-DCN
for base and small, ResNet50 for tiny) and FPN, the perception transformer around the BEVFormer
encoder, the detection decoder and the head with its NMS-free box coder, ending in 3D boxes.

BEVFormer learns a Bird's-Eye-View representation from multi-camera images with spatiotemporal
transformers: a spatial cross-attention into the cameras and a temporal self-attention into the
previous frame's BEV.
https://arxiv.org/abs/2203.17270

## Prerequisites

- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal) for source code
- Installed: [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)

## Demo

The sequence demo accepts the model variant/config, checkpoint, and dataset independently. It runs
one preparation frame followed by 10 output frames by default. From the repository root, a
synthetic smoke run is:

```sh
python -m models.experimental.bevformer.demo.demo \
  --config models/experimental/bevformer/config/bevformer_tiny.json \
  --checkpoint random \
  --dataset-format synthetic \
  --num-frames 10
```

For a real sequence, pass the three independent inputs explicitly:

```sh
python -m models.experimental.bevformer.demo.demo \
  --config /path/to/model.json \
  --checkpoint /path/to/checkpoint.pth \
  --checkpoint-format mmdet3d \
  --dataset-format manifest \
  --dataset /path/to/sequence.json \
  --dataset-root /path/to/dataset \
  --num-frames 10
```

See [`demo/README.md`](demo/README.md) for the config and manifest schemas, metadata conversion,
scene selection, score filtering, and output format.

## Performance

- For the detector's device ops, one frame with a previous BEV between Tracy's `start` and `stop`
  signposts by default, live (`[live]`) or replayed from the demo's traces (`[trace]`). Set
  `BEVFORMER_PERF_FRAMES=2` for two consecutive measured frames; the harness accepts only `1` or
  `2`, and either run has one preparation frame outside the signposts. Profile one variant per
  run, and add `--tracing-mode` to `tt-perf-report` for `[trace]`:

```sh
# Live: one measured frame, or two with BEVFORMER_PERF_FRAMES=2
python -m tracy -p -r -v -m "pytest models/experimental/bevformer/tests/perf/test_bevformer_perf.py::test_bevformer_perf[live]"
BEVFORMER_PERF_FRAMES=2 python -m tracy -p -r -v -m "pytest models/experimental/bevformer/tests/perf/test_bevformer_perf.py::test_bevformer_perf[live]"
tt-perf-report <ops_perf_results.csv> --start-signpost start --end-signpost stop

# Replayed from traces
python -m tracy -p -r -v -m "pytest models/experimental/bevformer/tests/perf/test_bevformer_perf.py::test_bevformer_perf[trace]"
tt-perf-report <ops_perf_results.csv> --start-signpost start --end-signpost stop --tracing-mode
```
- See the demo's [recorded smoke results](demo/README.md#recorded-smoke-results) for ten-frame
  end-to-end measurements of the bundled tiny, small and base configs. These wall-clock results
  are separate from the Tracy harness above.
- The per-stage harnesses in `tests/perf/` (`test_backbone_fpn_perf.py`, `test_decoder_perf.py`,
  `test_head_perf.py`) capture a trace and replay it once; add `--tracing-mode` to `tt-perf-report`.
  `test_encoder_perf.py`, `test_encoder_layer_perf.py` and `test_fused_msda_perf.py` run live.

### Minimum requirements

| | Value |
|---|---|
| Chips | 1 (Blackhole P100) |
| Tensix cores | 2 worker cores (2x1, `TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0`), dispatch cores not counted, for tiny, small and base |
| Peak DRAM | 158.1 / 431.0 / 828.5 MiB (tiny / small / base), one frame of six camera images at the variant's size with a previous BEV |
| Layers | full depth: the 2 cores run the whole model, `BEVFORMER_NUM_LAYERS` is not needed |

## Testing

- Use the following command to run every PCC test:

```sh
pytest --disable-warnings models/experimental/bevformer/tests/pcc/
```
- `BEVFORMER_VARIANT=tiny|small|base` (default `base`) selects upstream's configuration, read once
  from `config/bevformer_<variant>.json` when `model_config.py` is first imported. A normalized
  local config can instead be selected with `BEVFORMER_CONFIG=/path/to/config.json`. The backbone
  and FPN tests (`test_resnet.py`,
  `test_fpn.py`, `test_backbone_fpn.py`), `test_perception_transformer.py`, `test_bevformer.py` and
  the backbone and detector harnesses in `tests/perf/` run the selected variant;
  `test_perception_transformer.py` keeps fixed BEV grids, and the other tests' `*_base` and `*_tiny`
  presets are fixed sizes.
- `test_resnet.py`: the backbone's bottlenecks and layers against the reference.
- `test_fpn.py`: the FPN neck on random backbone outputs in the dtypes the backbone emits.
- `test_backbone_fpn.py`: camera images through the backbone and the FPN end to end.
- `test_ms_deformable_attention.py`, `test_fused_msda.py`: the deformable attention module, with each
  of its attention-weight softmaxes, and the fused MSDA op.
- `test_point_sampling_3d_2d.py`: the BEV pillars' projection into the cameras and the visibility mask.
- `test_temporal_self_attention.py`: the temporal self-attention, batch-first and sequence-first;
  a previous BEV with per-sample ego shifts (bs 1 and 2, up to highway speed), with the
  intermediates around the fused op in L1 or DRAM; the grouped softmax the deformable attention
  modules share.
- `test_spatial_cross_attention.py`: the spatial cross-attention with its per-camera rebatch, with
  the intermediates around the fused op in L1 or DRAM, and the device-built rebatch plan against
  a host build and its capacity over frame sequences.
- `test_encoder.py`: the encoder on several presets and layer counts.
- `test_perception_transformer.py`: the encoder's glue over consecutive frames with ego motion.
- `test_decoder.py`: the six-layer detection decoder and its reference-point refinement.
- `test_head.py`: the detection head, and the coder on its outputs.
- `test_nms_free_coder.py`: the box coder's exact top-k, decoding and filters.
- `test_bevformer.py`: the detector end to end over two frames against the reference. Run it
  independently with:

```sh
pytest --disable-warnings models/experimental/bevformer/tests/pcc/test_bevformer.py
```
- `tests/e2e/test_bevformer_trace.py`: the demo's pipelined path, two command queues with host
  inputs prepared ahead, against the same detector run live, frame by frame: replays at changing
  counts, a frame no camera sees, and the plan grown both within a frame and between frames, each
  followed by a recapture. It runs the selected variant and is not part of `tests/pcc/`:

```sh
pytest models/experimental/bevformer/tests/e2e/test_bevformer_trace.py
```

### Reduced grid

Every grid, shard and program config is derived from the device. The backbone's and FPN's L1 plan in
`model_config.py` is sized for P100's 11x10 grid; on a grid with fewer cores (`tt_common.reduced_grid`)
the detector switches to a DRAM plan instead: the backbone runs one camera at a time with its
activations in DRAM, its convs and pools in the slice counts conv2d and max_pool2d choose for the
grid's L1, the stem pool's config tensors in DRAM, and the decoder, head and coder keep their activations
in DRAM (`tt_common.activation_memory_config`). The DCN op runs a core's blocks in waves of as many as
its L1 holds, and the fused MSDA takes its query counts from a device tensor, so that a core's runtime
args name only its index instead of every tile it computes. The full grid keeps its L1 plan and the DCN
op its single-pass program.
On a reduced grid the attention linears also take a program config whose K blocks depend on their
inputs alone (`tt_common.grid_linear`): ttnn's default sizes them to the L1 free at the call, which there
changes with the buffers around it, and so would the rounding.

The E2E test passes on every grid down to two worker cores, lowest output PCC on a Blackhole P100:

| Grid | Override | tiny | small | base |
|---|---|---|---|---|
| 11x10 (full) | | 0.9955 | 0.9917 | 0.9932 |
| 8x8 | `7,7` | 0.9941 | 0.9917 | 0.9928 |
| 4x4 | `3,3` | 0.9939 | 0.9917 | 0.9928 |
| 2x2 | `1,1` | 0.9942 | 0.9917 | 0.9928 |
| 2x1 | `1,0` | 0.9942 | 0.9917 | 0.9928 |

```sh
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 pytest models/experimental/bevformer/tests/pcc/test_bevformer.py
```

The override is the inclusive end coordinate of the worker grid, so `1,0` is a 2x1 grid. Every grid
below the full one takes the same DRAM plan, so small and base give the same outputs on all four.

What blocked the smaller grids, each now resolved as described above:

| Blocker | Where | Fix |
|---|---|---|
| A camera batch's activations do not fit L1 | backbone, FPN | One camera at a time, activations in DRAM |
| Width slices of a few pixels break conv2d's reader-index estimate | backbone convs | Height slices |
| The stem pool's config tensors overflow L1_SMALL on a few banks | stem | Config tensors in DRAM |
| Every block's accumulators stay in L1 at once | DCN op | Blocks in waves that fit L1 |
| A core's tile list outgrows the runtime-arg limit | fused MSDA | Per-sample counts in a device tensor, filled on the device |
| Matmul blocks sized by a core's whole share overrun L1 | decoder, head | Blocks of at most 8 tile rows |
| The decoder's stacked layer outputs do not fit L1 | decoder | Stacked in DRAM |
| Batched linears count rows without their tile padding | decoder | Rows counted padded |
| K blocks follow the L1 free at the call, so a traced frame drifts from its live run | attention linears | K blocks from the inputs (`grid_linear`) |

### Footprint

On the full grid (11x10, P100), one frame with a previous BEV:

| | tiny | small | base |
|---|---|---|---|
| Ops per frame | 1279 | 1778 | 1942 |
| Most Tensix cores of one op | 110 | 110 | 110 |
| Device time on all 110 cores | 41 % | 70 % | 88 % |
| DRAM resident before the frame (weights, caches) | 74.6 MiB | 236.9 MiB | 306.2 MiB |
| Peak DRAM during the frame | 83.5 MiB | 194.1 MiB | 522.3 MiB |

The core counts are from Tracy (`tests/perf/test_bevformer_perf.py[live]`), the DRAM peak from a graph
capture of the frame's buffer allocations on top of what was allocated before it. The two DRAM rows
add up to the peak DRAM under [Minimum requirements](#minimum-requirements).

The grid-specific choices are the full grid's L1 plan in `model_config.py` (`FP32_ACC_STAGES`,
`DRAM_ACTIVATION_STAGES` and `DRAM_ACTIVATION_LEVELS`, `DRAM_CONV_SLICES`, `CAMERA_GROUPS`,
`BLOCK_SHARDED_STAGES`, `FPN_OUTPUT_CONV_DRAM_CONV_SLICES`, `DCN_SHARDED_INPUT_STAGES` and the
`*_ACT_BLOCK_H` overrides), the 110-core threshold below which the DRAM plan replaces it
(`tt_common.FULL_GRID_CORES`), and the L1 budgets (`tt_common.L1_INTERMEDIATE_SHARE`,
`TTConv2D.L1_OUTPUT_MAX_SHARD_BYTES`). Every program config takes its grid from the device.

### Reduced layer count

`BEVFORMER_NUM_LAYERS=N` keeps the first `N` encoder and decoder layers and, in each ResNet layer, the
first block, which alone strides and projects the shortcut, and `N` repeats of the block after it.
The reference is reduced the same way, so the PCC thresholds still apply, but the reduced model is
not the trained detector and no checkpoint loads into it:

```sh
BEVFORMER_NUM_LAYERS=1 pytest models/experimental/bevformer/tests/pcc/test_bevformer.py
```

## Project Structure

```
models/experimental/bevformer/
├── config/             # Validated tiny, small and base inference configs and their loader
├── demo/               # Sequence CLI, checkpoint and dataset adapters
├── model_config.py     # Compatibility facade plus the port's precision and memory choices
├── reference/          # PyTorch reference implementation
├── tests/
│   ├── common.py       # Test helpers: dataset presets, dummy weights and random inputs
│   ├── e2e/            # The detector replayed from traces against the live detector
│   ├── fixtures/       # Deterministic synthetic camera geometry used only by tests
│   ├── pcc/            # Unit tests for individual components
│   └── perf/           # Device-perf harnesses, one per stage and one for the detector
└── tt/                 # TTNN implementation; model_preprocessing.py prepares every part's parameters
```

## Model Structure

BEVFormer-base's PyTorch reference (`reference/bevformer.py`, `build_bevformer()` by default), the
repeated bottlenecks folded.

```
BEVFormer(
  (img_backbone): ResNet(
    (conv1): Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    (bn1): BatchNorm2d(64)
    (relu): ReLU(inplace=True)
    (maxpool): MaxPool2d(kernel_size=3, stride=2, padding=1)
    (layer1): ResLayer(
      (0-2): 3 x Bottleneck(
        (conv1): Conv2d(256, 64, kernel_size=(1, 1), bias=False)  (64 in block 0)
        (conv2): Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1), bias=False)
        (conv3): Conv2d(64, 256, kernel_size=(1, 1), bias=False)
        (bn1-3): BatchNorm2d
        (downsample): Conv2d(64, 256, kernel_size=(1, 1)) + BatchNorm2d  (block 0)
      )
    )
    (layer2): ResLayer(
      (0-3): 4 x Bottleneck(
        (conv1): Conv2d(512, 128, kernel_size=(1, 1), bias=False)  (256 in, stride 2 in block 0)
        (conv2): Conv2d(128, 128, kernel_size=(3, 3), padding=(1, 1), bias=False)
        (conv3): Conv2d(128, 512, kernel_size=(1, 1), bias=False)
        (downsample): Conv2d(256, 512, kernel_size=(1, 1), stride=(2, 2)) + BatchNorm2d  (block 0)
      )
    )
    (layer3): ResLayer(
      (0-22): 23 x Bottleneck(
        (conv1): Conv2d(1024, 256, kernel_size=(1, 1), bias=False)  (512 in, stride 2 in block 0)
        (conv2): ModulatedDeformConv2dPack(
          (conv_offset): Conv2d(256, 27, kernel_size=(3, 3), padding=(1, 1))
        )
        (conv3): Conv2d(256, 1024, kernel_size=(1, 1), bias=False)
        (downsample): Conv2d(512, 1024, kernel_size=(1, 1), stride=(2, 2)) + BatchNorm2d  (block 0)
      )
    )
    (layer4): ResLayer(
      (0-2): 3 x Bottleneck(
        (conv1): Conv2d(2048, 512, kernel_size=(1, 1), bias=False)  (1024 in, stride 2 in block 0)
        (conv2): ModulatedDeformConv2dPack(
          (conv_offset): Conv2d(512, 27, kernel_size=(3, 3), padding=(1, 1))
        )
        (conv3): Conv2d(512, 2048, kernel_size=(1, 1), bias=False)
        (downsample): Conv2d(1024, 2048, kernel_size=(1, 1), stride=(2, 2)) + BatchNorm2d  (block 0)
      )
    )
  )
  (img_neck): FPN(
    (lateral_convs): ModuleList(
      (0): ConvModule((conv): Conv2d(512, 256, kernel_size=(1, 1)))
      (1): ConvModule((conv): Conv2d(1024, 256, kernel_size=(1, 1)))
      (2): ConvModule((conv): Conv2d(2048, 256, kernel_size=(1, 1)))
    )
    (fpn_convs): ModuleList(
      (0-2): 3 x ConvModule((conv): Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1)))
      (3): ConvModule((conv): Conv2d(256, 256, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)))
    )
  )
  (transformer): PerceptionTransformer(
    (encoder): BEVFormerEncoder(
      (layers): ModuleList(
        (0-5): 6 x BEVFormerLayer(
          (attentions): ModuleList(
            (0): TemporalSelfAttention(
              (sampling_offsets): Linear(in_features=512, out_features=128, bias=True)
              (attention_weights): Linear(in_features=512, out_features=64, bias=True)
              (value_proj): Linear(in_features=256, out_features=256, bias=True)
              (output_proj): Linear(in_features=256, out_features=256, bias=True)
            )
            (1): SpatialCrossAttention(
              (deformable_attention): MSDeformableAttention3D(
                (sampling_offsets): Linear(in_features=256, out_features=512, bias=True)
                (attention_weights): Linear(in_features=256, out_features=256, bias=True)
                (value_proj): Linear(in_features=256, out_features=256, bias=True)
              )
              (output_proj): Linear(in_features=256, out_features=256, bias=True)
            )
          )
          (ffns): ModuleList(
            (0): FFN(
              (layers): Sequential(
                (0): Sequential(
                  (0): Linear(in_features=256, out_features=512, bias=True)
                  (1): ReLU(inplace=True)
                )
                (1): Linear(in_features=512, out_features=256, bias=True)
              )
            )
          )
          (norms): ModuleList(
            (0-2): 3 x LayerNorm((256,), eps=1e-05)
          )
        )
      )
    )
    (can_bus_mlp): Sequential(
      (0): Linear(in_features=18, out_features=128, bias=True)
      (1): ReLU(inplace=True)
      (2): Linear(in_features=128, out_features=256, bias=True)
      (3): ReLU(inplace=True)
      (norm): LayerNorm((256,), eps=1e-05)
    )
  )
  (head): BEVFormerHead(
    (query_embedding): Embedding(900, 512)
    (reference_points): Linear(in_features=256, out_features=3, bias=True)
    (decoder): DetectionTransformerDecoder(
      (layers): ModuleList(
        (0-5): 6 x DetrTransformerDecoderLayer(
          (attentions): ModuleList(
            (0): MultiheadAttention(
              (attn): MultiheadAttention(
                (out_proj): Linear(in_features=256, out_features=256, bias=True)
              )
            )
            (1): MSDeformableAttention(
              embed_dims=256, num_heads=8, num_levels=1, num_points=4
              (value_proj): Linear(in_features=256, out_features=256, bias=True)
              (sampling_offsets): Linear(in_features=256, out_features=64, bias=True)
              (attention_weights): Linear(in_features=256, out_features=32, bias=True)
              (output_proj): Linear(in_features=256, out_features=256, bias=True)
            )
          )
          (ffns): ModuleList(
            (0): FFN(...)
          )
          (norms): ModuleList(
            (0-2): 3 x LayerNorm((256,), eps=1e-05)
          )
        )
      )
    )
    (cls_branches): ModuleList(
      (0-5): 6 x Sequential(
        (0): Linear(in_features=256, out_features=256, bias=True)
        (1): LayerNorm((256,), eps=1e-05)
        (2): ReLU(inplace=True)
        (3): Linear(in_features=256, out_features=256, bias=True)
        (4): LayerNorm((256,), eps=1e-05)
        (5): ReLU(inplace=True)
        (6): Linear(in_features=256, out_features=10, bias=True)
      )
    )
    (reg_branches): ModuleList(
      (0-5): 6 x Sequential(
        (0): Linear(in_features=256, out_features=256, bias=True)
        (1): ReLU()
        (2): Linear(in_features=256, out_features=256, bias=True)
        (3): ReLU()
        (4): Linear(in_features=256, out_features=10, bias=True)
      )
    )
  )  (box coder)
  (bev_embedding): Embedding(40000, 256)
  (positional_encoding): LearnedPositionalEncoding(
    (row_embed): Embedding(200, 128)
    (col_embed): Embedding(200, 128)
  )
)
```

Indented under each file are the modules from the tree it implements, with the class in parentheses.

```
tt/tt_bevformer.py
    BEVFormer (TTBEVFormer)

tt/tt_resnet.py
    img_backbone (TTResNet)
    img_backbone.layer1-4 (TTResLayer)
    img_backbone.layer1-4 Bottleneck, on the whole batch (TTBottleneck)
    img_backbone.layer1-3 Bottleneck, per camera group (TTCameraBottleneck)
    img_backbone.layer3-4.conv2 (TTModulatedDeformConv2dPack)

tt/tt_modulated_deform_conv.py
    img_backbone.layer3-4.conv2 (TTModulatedDeformConv2dDevice)

tt/tt_fpn.py
    img_neck (TTFPN)
    img_neck.lateral_convs (TTConvModule)
    img_neck.fpn_convs (TTConvModule)

tt/tt_perception_transformer.py
    transformer (TTPerceptionTransformer)
    transformer.can_bus_mlp (TTPerceptionTransformer)

tt/tt_encoder.py
    transformer.encoder (TTBEVFormerEncoder)
    transformer.encoder layers (TTBEVFormerLayer)
    encoder FFN (TTBEVFormerLayer)

tt/tt_temporal_self_attention.py
    TemporalSelfAttention (TTTemporalSelfAttention)

tt/tt_spatial_cross_attention.py
    SpatialCrossAttention (TTSpatialCrossAttention)

tt/tt_ms_deformable_attention.py
    encoder MSDeformableAttention3D (TTMSDeformableAttention)
    decoder MSDeformableAttention (TTMSDeformableAttention)

tt/tt_common.py
    decoder FFN (TTFFN)
    encoder norms (layer_norm)
    decoder norms (layer_norm)

tt/tt_head.py
    head (TTBEVFormerHead)
    head.cls_branches (TTBEVFormerHead)

tt/tt_decoder.py
    head.decoder (TTDetectionTransformerDecoder)
    head.decoder layers (TTDetrTransformerDecoderLayer)
    MultiheadAttention (TTMultiheadAttention)
    head.reg_branches (_reg_branch)

tt/tt_nms_free_coder.py
    box coder (TTNMSFreeCoder)

tt/model_preprocessing.py
    img_backbone.bn1, folded into conv1
    Bottleneck bn1-3, folded into conv1-3
    head.query_embedding, uploaded once
    bev_embedding, uploaded once
    head.reference_points, computed once
    positional_encoding, computed once
```

## Details
- Entry point for the model is `TTBEVFormer` in `models/experimental/bevformer/tt/tt_bevformer.py`;
  `tt/model_preprocessing.py` prepares its parameters from the reference.
- Batch size: 1
- Input (base): 6 cameras at 1600x900, padded to 1600x928; small and tiny scale them by 0.8 and 0.5
  (`VARIANTS` in `model_config.py`)
- BEV grid (base): 200x200, small 150x150, tiny 50x50; 900 object queries; up to 300 boxes per frame
- Preparing a frame projects the cameras on device and reads back only their visible counts, which
  size the spatial cross-attention's rebatch plan; the plan's shapes follow a capacity that only
  grows. `tt/tt_bevformer_trace.py` replays the detector from three traces around that readback,
  capturing them again when the capacity grows (the demo's `--trace`).
