# YOLOv8m-seg

## Platforms
Blackhole (p150). 640x640 only.

## Introduction
YOLOv8m-seg (Ultralytics instance segmentation) on TT-NN with trace + 2 CQ. The backbone, neck and Detect head are the
YOLOv8m detection implementation (`models/demos/yolov8m`) with all of its Blackhole optimizations; this directory adds the
Segment-specific parts in `tt/ttnn_yolov8m_seg.py`:

- `cv4`: per-level mask-coefficient branch (Conv3x3 → Conv3x3 → Conv1x1, 32 coefficients), reusing `TtDetectCv2`.
- Mask coefficients are placed into output columns 84..115 inside the fused Detect decode (no `[84 | 32]` concat).
- `proto`: Conv3x3 → ConvTranspose2d(2, 2) → Conv3x3 → Conv1x1 → 32 prototypes at 160x160. Runs in bf16 with HiFi2
  (the mask path is more precision-sensitive than boxes), with `act_block_h=32` on the 160x160 convs to fit L1.

The perf runner is the YOLOv8m runner with the model swapped (`runner/performant_runner.py`).

Outputs follow Ultralytics `Segment` (eval): `output[0]` = `[1, 116, 8400]` (4 box + 80 class + 32 mask coefficients),
`output[1][2]` = prototypes as NHWC-flat `[1, 1, 25600, 32]` (`proto_to_nchw()` converts on the host).

Weights: `yolov8m-seg.pt` (~55 MB) is downloaded by Ultralytics on first use.

## How to verify
```bash
# PCC vs Torch
pytest --disable-warnings models/demos/yolov8m_seg/tests/pcc/test_yolov8m_seg.py
# Trace + 2 CQ throughput
pytest --disable-warnings models/demos/yolov8m_seg/tests/perf/test_e2e_performant.py
# Image demo: TT vs Torch, masks + boxes, per-image matched detections and mask IoU
pytest --disable-warnings models/demos/yolov8m_seg/demo/demo.py::test_demo
```
The demo writes `demo/runs/{tt_model,torch_model,side_by_side}/<image>.jpg`.

## Results on Blackhole P150 (single device, batch 1, 640x640)

| Metric | Value |
|---|---|
| End-to-end FPS (trace + 2 CQ) | **259** (169 before the YOLOv8m 640 optimizations) |
| PCC box + class (output[0][:84]) | 0.9999 |
| PCC mask coefficients, real images | 0.997 – 0.998 |
| PCC prototypes, real images | 0.994 – 0.997 |
| PCC prototypes, `torch.rand` input | 0.984 – 0.990 (borderline against the 0.99 test threshold) |
| Demo mask IoU vs Torch (matched detections) | 0.95 – 0.96 (38/39 Torch detections matched) |
