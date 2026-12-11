# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import time

import pytest
from loguru import logger

import ttnn
from models.demos.utils.common_demo_utils import get_mesh_mappers
from models.demos.yolov8m_seg.common import YOLOV8M_SEG_L1_SMALL_SIZE, YOLOV8M_SEG_TRACE_REGION_SIZE_E2E
from models.demos.yolov8m_seg.runner.performant_runner import YOLOv8mSegPerformantRunner

try:
    from tracy import signpost

    use_signpost = True
except ModuleNotFoundError:
    use_signpost = False


def run_yolov8m_seg(device, batch_size_per_device, model_location_generator):
    batch_size = batch_size_per_device * device.get_num_devices()
    inputs_mesh_mapper, weights_mesh_mapper, output_mesh_composer = get_mesh_mappers(device)

    performant_runner = YOLOv8mSegPerformantRunner(
        device,
        batch_size,
        mesh_mapper=inputs_mesh_mapper,
        mesh_composer=output_mesh_composer,
        weights_mesh_mapper=weights_mesh_mapper,
        model_location_generator=model_location_generator,
    )

    for _ in range(10):
        _ = performant_runner.run()
    ttnn.synchronize_device(device)

    if use_signpost:
        signpost(header="start")
    t0 = time.time()
    for _ in range(100):
        _ = performant_runner.run()
    ttnn.synchronize_device(device)
    t1 = time.time()
    if use_signpost:
        signpost(header="stop")

    performant_runner.release()
    inference_time_avg = round((t1 - t0) / 100, 6)
    logger.info(
        f"Model: ttnn_yolov8m_seg - batch_size: {batch_size}. One inference iteration time (sec): {inference_time_avg}, FPS: {round(batch_size / inference_time_avg)}"
    )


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
@pytest.mark.parametrize("batch_size_per_device", [1])
def test_run_yolov8m_seg_trace_2cqs_inference(device, batch_size_per_device, model_location_generator):
    run_yolov8m_seg(device, batch_size_per_device, model_location_generator)
