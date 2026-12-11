# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""YOLOv8m-seg 640x640 image demo.

Runs every image in ``demo/images`` through both the TT-NN model (trace + 2CQ runner) and the
Ultralytics Torch reference, post-processes both the same way Ultralytics' SegmentationPredictor
does, and writes to ``demo/runs/``:

* ``tt_model/<image>.jpg`` and ``torch_model/<image>.jpg`` — masks + boxes + labels
* ``side_by_side/<image>.jpg`` — Torch (left) vs TT (right)

It also logs, per image, how many Torch detections the TT model reproduces (same class, box IoU > 0.5)
and the mean mask IoU over those matches.
"""

import os

import cv2
import numpy as np
import pytest
import torch
from loguru import logger
from ultralytics.utils import metrics, ops

import ttnn
from models.demos.utils.common_demo_utils import LoadImages, get_mesh_mappers, load_coco_class_names, preprocess
from models.demos.yolov8m_seg.common import (
    YOLOV8M_SEG_L1_SMALL_SIZE,
    YOLOV8M_SEG_TRACE_REGION_SIZE_E2E,
    load_torch_model,
)
from models.demos.yolov8m_seg.runner.performant_runner import YOLOv8mSegPerformantRunner
from models.demos.yolov8m_seg.tt.ttnn_yolov8m_seg import proto_to_nchw

SAVE_DIR = "models/demos/yolov8m_seg/demo/runs"
CONF, IOU, MAX_DET = 0.25, 0.7, 300


def seg_postprocess(pred, proto, img_shape, orig_shape):
    """Ultralytics SegmentationPredictor post-processing for one image.

    Returns (det [N, 6] = xyxy, conf, cls in original-image coords, masks [N, H, W] bool).
    """
    det = ops.non_max_suppression(pred, CONF, IOU, max_det=MAX_DET, nc=80)[0]
    if not len(det):
        return det[:, :6], torch.zeros((0, *orig_shape[:2]), dtype=torch.bool)
    det[:, :4] = ops.scale_boxes(img_shape, det[:, :4], orig_shape)
    masks = ops.process_mask_native(proto, det[:, 6:], det[:, :4], orig_shape[:2])
    return det[:, :6], masks.bool()


def _color(i):
    palette = [
        (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29), (207, 210, 49), (72, 249, 10),
        (146, 204, 23), (61, 219, 134), (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
        (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255), (82, 0, 133), (203, 56, 255),
        (255, 149, 200), (255, 55, 199),
    ]  # fmt: skip
    return palette[i % len(palette)]


def draw(image_bgr, det, masks, names, title):
    out = image_bgr.copy()
    for i, (box, m) in enumerate(zip(det, masks)):
        color = _color(int(box[5]))[::-1]
        m = m.cpu().numpy()
        out[m] = (0.5 * out[m] + 0.5 * np.array(color)).astype(np.uint8)
    for box in det:
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        color = _color(int(box[5]))[::-1]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{names[int(box[5])]} {float(box[4]):.2f}"
        cv2.putText(out, label, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(out, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    return out


def compare(det_ref, masks_ref, det_tt, masks_tt):
    """Greedy match TT detections to reference ones (same class, box IoU > 0.5); mean mask IoU of matches."""
    if not len(det_ref) or not len(det_tt):
        return 0, float("nan")
    box_iou = metrics.box_iou(det_ref[:, :4], det_tt[:, :4])
    used, ious = set(), []
    for r in range(len(det_ref)):
        cands = [
            (box_iou[r, t].item(), t)
            for t in range(len(det_tt))
            if t not in used and det_tt[t, 5] == det_ref[r, 5] and box_iou[r, t] > 0.5
        ]
        if not cands:
            continue
        _, t = max(cands)
        used.add(t)
        inter = (masks_ref[r] & masks_tt[t]).sum().item()
        union = (masks_ref[r] | masks_tt[t]).sum().item()
        ious.append(inter / union if union else 1.0)
    return len(ious), (sum(ious) / len(ious)) if ious else float("nan")


def run_yolov8m_seg_demo(device, input_loc, model_location_generator=None):
    res = (640, 640)
    inputs_mesh_mapper, _, output_mesh_composer = get_mesh_mappers(device)
    torch_model = load_torch_model(model_location_generator)
    runner = YOLOv8mSegPerformantRunner(
        device,
        1,
        mesh_mapper=inputs_mesh_mapper,
        mesh_composer=output_mesh_composer,
        model_location_generator=model_location_generator,
    )
    names = load_coco_class_names()
    for sub in ("tt_model", "torch_model", "side_by_side"):
        os.makedirs(os.path.join(SAVE_DIR, sub), exist_ok=True)

    summary = []
    for paths, im0s, _ in LoadImages(path=os.path.abspath(input_loc), batch=1):
        path, im0 = paths[0], im0s[0]
        im = preprocess([im0], res=res)

        out = runner.run(im)
        tt_pred = ttnn.to_torch(out[0], dtype=torch.float32, mesh_composer=output_mesh_composer)
        tt_proto = proto_to_nchw(
            ttnn.to_torch(out[1][2], dtype=torch.float32, mesh_composer=output_mesh_composer), 1, res
        )
        with torch.inference_mode():
            ref_out = torch_model(im)
        ref_pred, ref_proto = ref_out[0].float().clone(), ref_out[1][2].float().clone()

        det_tt, masks_tt = seg_postprocess(tt_pred, tt_proto[0], im.shape[2:], im0.shape)
        det_ref, masks_ref = seg_postprocess(ref_pred, ref_proto[0], im.shape[2:], im0.shape)
        n_match, miou = compare(det_ref, masks_ref, det_tt, masks_tt)
        stem = os.path.splitext(os.path.basename(path))[0]
        logger.info(
            f"{stem}: torch dets={len(det_ref)}, tt dets={len(det_tt)}, matched={n_match}, mean mask IoU={miou:.4f}"
        )
        summary.append((stem, len(det_ref), len(det_tt), n_match, miou))

        img_tt = draw(im0, det_tt, masks_tt, names, "TT-NN")
        img_ref = draw(im0, det_ref, masks_ref, names, "Torch")
        cv2.imwrite(os.path.join(SAVE_DIR, "tt_model", f"{stem}.jpg"), img_tt)
        cv2.imwrite(os.path.join(SAVE_DIR, "torch_model", f"{stem}.jpg"), img_ref)
        cv2.imwrite(os.path.join(SAVE_DIR, "side_by_side", f"{stem}.jpg"), np.hstack([img_ref, img_tt]))

    runner.release()
    logger.info(f"Results written to {SAVE_DIR}/{{tt_model,torch_model,side_by_side}}")
    return summary


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "l1_small_size": YOLOV8M_SEG_L1_SMALL_SIZE,
            "trace_region_size": YOLOV8M_SEG_TRACE_REGION_SIZE_E2E,
            "num_command_queues": 2,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("input_loc", ["models/demos/yolov8m_seg/demo/images"])
def test_demo(device, input_loc, model_location_generator):
    summary = run_yolov8m_seg_demo(device, input_loc, model_location_generator)
    for stem, n_ref, n_tt, n_match, miou in summary:
        # Sanity bounds. The bf8/LoFi pipeline (shared with YOLOv8l) shifts boxes by a few px at 640,
        # so low-confidence detections near the 0.25 threshold / NMS IoU can differ from Torch.
        assert n_match >= 0.5 * n_ref, f"{stem}: only {n_match}/{n_ref} torch detections matched"
        assert n_ref == 0 or miou > 0.75, f"{stem}: mean mask IoU {miou:.3f}"
