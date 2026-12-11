# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.demos.yolov8m.runner.performant_runner_infra import yolov8m_dram_sharded_input_from_torch
from models.demos.yolov8m_seg.common import YOLOV8M_SEG_L1_SMALL_SIZE, load_torch_model
from models.demos.yolov8m_seg.tt.tt_yolov8m_seg_utils import custom_preprocessor
from models.demos.yolov8m_seg.tt.ttnn_yolov8m_seg import TtYolov8mSegModel, proto_to_nchw
from tests.ttnn.utils_for_testing import assert_with_pcc


@pytest.mark.parametrize("device_params", [{"l1_small_size": YOLOV8M_SEG_L1_SMALL_SIZE}], indirect=True)
def test_yolov8m_seg_640(device, model_location_generator):
    res = (640, 640)
    input_tensor = torch.rand((1, 3, *res))
    torch_model = load_torch_model(model_location_generator)

    parameters = custom_preprocessor(device, torch_model.state_dict(), inp_h=res[0], inp_w=res[1])
    ttnn_model = TtYolov8mSegModel(device=device, parameters=parameters, res=res)

    ttnn_input = yolov8m_dram_sharded_input_from_torch(device, F.pad(input_tensor, (0, 0, 0, 0, 0, 13)))
    with torch.inference_mode():
        tt_out = ttnn_model(ttnn_input)
        tt_y = ttnn.to_torch(tt_out[0])
        tt_proto = proto_to_nchw(ttnn.to_torch(tt_out[1][2]), batch_size=1, res=res)
        torch_out = torch_model(input_tensor)
    torch_y, torch_proto = torch_out[0], torch_out[1][2]

    _, pcc_box_cls = assert_with_pcc(torch_y[:, :84], tt_y[:, :84], 0.0)
    _, pcc_mc = assert_with_pcc(torch_y[:, 84:], tt_y[:, 84:], 0.0)
    logger.info(f"PCC box+cls={pcc_box_cls}, mask coefficients={pcc_mc}")

    passing_y, pcc_y = assert_with_pcc(torch_y, tt_y, 0.99)
    passing_p, pcc_p = assert_with_pcc(torch_proto, tt_proto, 0.99)
    logger.info(f"Passing: {passing_y and passing_p}, PCC output0={pcc_y}, PCC proto={pcc_p}")
