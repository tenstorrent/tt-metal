# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.yolov8m.common import YOLOV8M_L1_SMALL_SIZE, YOLOV8M_TRACE_REGION_SIZE_1CQ
from models.demos.yolov8m.runner.yolov8m_performant import (
    run_yolov8m_inference,
    run_yolov8m_trace_2cqs_inference,
    run_yolov8m_trace_inference,
)


@pytest.mark.parametrize("device_params", [{"l1_small_size": YOLOV8M_L1_SMALL_SIZE}], indirect=True)
@pytest.mark.parametrize("device_batch_size", [(1)])
def test_run_yolov8m_inference(
    device,
    device_batch_size,
):
    run_yolov8m_inference(
        device,
        device_batch_size,
    )


@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": YOLOV8M_L1_SMALL_SIZE, "trace_region_size": YOLOV8M_TRACE_REGION_SIZE_1CQ}],
    indirect=True,
)
@pytest.mark.parametrize("device_batch_size", [(1)])
def test_run_yolov8m_trace_inference(
    device,
    device_batch_size,
):
    run_yolov8m_trace_inference(
        device,
        device_batch_size,
    )


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "l1_small_size": YOLOV8M_L1_SMALL_SIZE,
            "trace_region_size": YOLOV8M_TRACE_REGION_SIZE_1CQ,
            "num_command_queues": 2,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("device_batch_size", [(1)])
def test_run_yolov8m_trace_2cq_inference(
    device,
    device_batch_size,
):
    run_yolov8m_trace_2cqs_inference(
        device=device,
        device_batch_size=device_batch_size,
    )
