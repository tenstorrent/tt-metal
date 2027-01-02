# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.vision.segmentation.segformer.common import TRACE_REGION_SIZE, input_size
from models.demos.vision.segmentation.segformer.runner.performant_runner import SegformerTrace2CQ


def run_segformer_trace_2cqs_inference(
    device, device_batch_size, model_location_generator, channels=3, resolution=None
):
    resolution = (input_size(), input_size()) if resolution is None else resolution
    segformer_trace_2cq = SegformerTrace2CQ()
    segformer_trace_2cq.initialize_segformer_trace_2cqs_inference(device, model_location_generator, device_batch_size)
    batch_size = device_batch_size * device.get_num_devices()
    input_shape = (batch_size, channels, resolution[0], resolution[1])
    torch_input_tensor = torch.randn(input_shape, dtype=torch.float32)
    inference_iter_count = 10
    t0 = time.time()
    for iter in range(0, inference_iter_count):
        _ = segformer_trace_2cq.run(torch_input_tensor)
    ttnn.synchronize_device(device)
    t1 = time.time()

    segformer_trace_2cq.release_segformer_trace_2cqs_inference()
    inference_time_avg = round((t1 - t0) / inference_iter_count, 6)
    logger.info(
        f"ttnn_segformer_{resolution[0]}x{resolution[1]}_batch_size_{batch_size}. One inference iteration time (sec): {inference_time_avg}, FPS: {round(batch_size/inference_time_avg)}"
    )


@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": 79104, "trace_region_size": TRACE_REGION_SIZE, "num_command_queues": 2}],
    indirect=True,
)
@pytest.mark.parametrize(
    "batch_size",
    ((1),),
)
def test_segformer_e2e(device, batch_size, model_location_generator):
    run_segformer_trace_2cqs_inference(device, batch_size, model_location_generator)


@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": 79104, "trace_region_size": TRACE_REGION_SIZE, "num_command_queues": 2}],
    indirect=True,
)
@pytest.mark.parametrize(
    "device_batch_size",
    ((1),),
)
@pytest.mark.models_performance_bare_metal
@pytest.mark.models_performance_virtual_machine
def test_segformer_e2e_dp(mesh_device, device_batch_size, model_location_generator):
    run_segformer_trace_2cqs_inference(mesh_device, device_batch_size, model_location_generator)
