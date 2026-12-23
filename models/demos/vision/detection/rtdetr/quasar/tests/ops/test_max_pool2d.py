# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``max_pool2d`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_max_pool2d.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:229 x1
    pytest.param(
        ["backbone.py:229"],
        (),
        {
            "input_tensor": T(
                (1, 1, 102400, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=7.46875,
                mean=0.2868,
                std=0.3961,
            ),
            "batch_size": 1,
            "input_h": 320,
            "input_w": 320,
            "channels": 64,
            "kernel_size": [3, 3],
            "stride": [2, 2],
            "padding": [1, 1],
            "dilation": [1, 1],
            "ceil_mode": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "output_layout": ttnn.Layout.ROW_MAJOR,
            "dtype": ttnn.DataType.BFLOAT16,
            "config_tensor_in_dram": True,
        },
        None,
        id="backbone_229",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_max_pool2d(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "max_pool2d" in HOST_OPS or all(f"max_pool2d@{site}" in HOST_OPS for site in sites):
        pytest.skip("max_pool2d or all its call sites are in RTDETR_HOST_OPS")
    check_call("max_pool2d", device, args, kwargs, device_error)
