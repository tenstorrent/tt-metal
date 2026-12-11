# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import os

import torch
from ultralytics import YOLO

from models.demos.yolov8m.common import yolov8m_l1_small_size_for_res, yolov8m_trace_region_size_e2e_for_res

# 640x640 only.
YOLOV8M_SEG_INPUT_H = 640
YOLOV8M_SEG_INPUT_W = 640
YOLOV8M_SEG_L1_SMALL_SIZE = yolov8m_l1_small_size_for_res(YOLOV8M_SEG_INPUT_H, YOLOV8M_SEG_INPUT_W)
# Detect trace region plus headroom for the Proto + cv4 ops.
YOLOV8M_SEG_TRACE_REGION_SIZE_E2E = 2 * yolov8m_trace_region_size_e2e_for_res(YOLOV8M_SEG_INPUT_H, YOLOV8M_SEG_INPUT_W)


def load_torch_model(model_location_generator=None):
    if model_location_generator == None or "TT_GH_CI_INFRA" not in os.environ:
        return YOLO("yolov8m-seg.pt").eval().model
    weights_path = (
        model_location_generator("vision-models/yolov8m_seg", model_subdir="", download_if_ci_v2=True)
        / "yolov8m-seg.pth"
    )
    state_dict = torch.load(weights_path)
    torch_model = YOLO("yolov8m-seg.yaml")
    if "model.model" in list(state_dict.keys())[0]:
        torch_model.load_state_dict(state_dict)
        torch_model.eval()
        return torch_model.model
    torch_model = torch_model.model
    torch_model.load_state_dict(state_dict)
    torch_model.eval()
    return torch_model
