# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``grid_sample`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_grid_sample.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:273 x1
    pytest.param(
        ["decoder.py:273"],
        (
            T(
                (8, 80, 80, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.078125,
                mean=-0.0186,
                std=0.377,
            ),
            T(
                (8, 1200, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1892814636230469,
                high=1.1426277160644531,
                mean=-0.02101,
                std=0.5977,
            ),
        ),
        {"mode": "bilinear", "padding_mode": "zeros", "align_corners": False, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_273",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:273 x1
    pytest.param(
        ["decoder.py:273"],
        (
            T(
                (8, 40, 40, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3828125,
                high=1.40625,
                mean=-0.02464,
                std=0.3618,
            ),
            T(
                (8, 1200, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.122286319732666,
                high=1.101059913635254,
                mean=-0.01994,
                std=0.593,
            ),
        ),
        {"mode": "bilinear", "padding_mode": "zeros", "align_corners": False, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_273_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:273 x1
    pytest.param(
        ["decoder.py:273"],
        (
            T(
                (8, 20, 20, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.734375,
                high=1.8203125,
                mean=0.06615,
                std=0.455,
            ),
            T(
                (8, 1200, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1556172370910645,
                high=1.1151647567749023,
                mean=-0.02387,
                std=0.5907,
            ),
        ),
        {"mode": "bilinear", "padding_mode": "zeros", "align_corners": False, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_273_3",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_grid_sample(device, sites, args, kwargs, device_error):
    if "grid_sample" in HOST_OPS or any(f"grid_sample@{site}" in HOST_OPS for site in sites):
        pytest.skip("grid_sample or its call site is in RTDETR_HOST_OPS")
    check_call("grid_sample", device, args, kwargs, device_error)
