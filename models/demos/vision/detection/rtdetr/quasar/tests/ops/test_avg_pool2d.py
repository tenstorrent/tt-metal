# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``avg_pool2d`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_avg_pool2d.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:533 x1
    pytest.param(
        ["backbone.py:533"],
        (),
        {
            "input_tensor": T(
                (1, 1, 25600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=5.5,
                mean=0.1754,
                std=0.259,
            ),
            "batch_size": 1,
            "input_h": 160,
            "input_w": 160,
            "channels": 256,
            "kernel_size": [2, 2],
            "stride": [2, 2],
            "padding": [0, 0],
            "ceil_mode": False,
            "count_include_pad": True,
            "divisor_override": None,
            "deallocate_input": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "output_layout": ttnn.Layout.TILE,
            "config_tensor_in_dram": True,
        },
        None,
        id="backbone_533",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:533 x1
    pytest.param(
        ["backbone.py:533"],
        (),
        {
            "input_tensor": T(
                (1, 1, 6400, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.5625,
                mean=0.125,
                std=0.2027,
            ),
            "batch_size": 1,
            "input_h": 80,
            "input_w": 80,
            "channels": 512,
            "kernel_size": [2, 2],
            "stride": [2, 2],
            "padding": [0, 0],
            "ceil_mode": False,
            "count_include_pad": True,
            "divisor_override": None,
            "deallocate_input": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "output_layout": ttnn.Layout.TILE,
            "config_tensor_in_dram": True,
        },
        None,
        id="backbone_533_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:533 x1
    pytest.param(
        ["backbone.py:533"],
        (),
        {
            "input_tensor": T(
                (1, 1, 1600, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.40625,
                mean=0.09238,
                std=0.1624,
            ),
            "batch_size": 1,
            "input_h": 40,
            "input_w": 40,
            "channels": 1024,
            "kernel_size": [2, 2],
            "stride": [2, 2],
            "padding": [0, 0],
            "ceil_mode": False,
            "count_include_pad": True,
            "divisor_override": None,
            "deallocate_input": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "output_layout": ttnn.Layout.TILE,
            "config_tensor_in_dram": True,
        },
        None,
        id="backbone_533_3",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_avg_pool2d(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "avg_pool2d" in HOST_OPS or all(f"avg_pool2d@{site}" in HOST_OPS for site in sites):
        pytest.skip("avg_pool2d or all its call sites are in RTDETR_HOST_OPS")
    check_call("avg_pool2d", device, args, kwargs, device_error)
