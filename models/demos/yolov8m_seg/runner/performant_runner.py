# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""YOLOv8m-seg trace + 2CQ runner.

Reuses the YOLOv8m performant runner unchanged (DRAM-sharded 3-channel input resharded onto the
120-core BH grid, trace + 2 command queues, in-trace untilize_with_unpadding of output[0], staging
ring for pipelined D2H); only the model, weights and preprocessor are swapped via ``infra_cls``.
``output_tensor[0]`` is [B, 116, 8400] (box + cls + 32 mask coefficients) and
``output_tensor[1][2]`` is the proto tensor [B, 1, 160*160, 32] (NHWC-flat).
"""

from models.demos.yolov8m.runner.performant_runner import YOLOv8mPerformantRunner
from models.demos.yolov8m.runner.performant_runner_infra import YOLOv8mPerformanceRunnerInfra
from models.demos.yolov8m_seg.common import YOLOV8M_SEG_INPUT_H, YOLOV8M_SEG_INPUT_W, load_torch_model
from models.demos.yolov8m_seg.tt.tt_yolov8m_seg_utils import create_custom_mesh_preprocessor
from models.demos.yolov8m_seg.tt.ttnn_yolov8m_seg import TtYolov8mSegModel


class YOLOv8mSegPerformanceRunnerInfra(YOLOv8mPerformanceRunnerInfra):
    model_name = "Yolov8m-seg"
    load_torch_model = staticmethod(load_torch_model)
    create_custom_mesh_preprocessor = staticmethod(create_custom_mesh_preprocessor)
    tt_model_cls = TtYolov8mSegModel


class YOLOv8mSegPerformantRunner(YOLOv8mPerformantRunner):
    def __init__(self, device, device_batch_size, **kwargs):
        kwargs.setdefault("inp_h", YOLOV8M_SEG_INPUT_H)
        kwargs.setdefault("inp_w", YOLOV8M_SEG_INPUT_W)
        super().__init__(device, device_batch_size, infra_cls=YOLOv8mSegPerformanceRunnerInfra, **kwargs)
