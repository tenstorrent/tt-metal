# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``max_pool2d`` call of Vanilla UNet (1x3x480x640, 4 levels, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/segmentation/vanilla_unet/quasar/tests/ops/test_max_pool2d.py
"""

import pytest

import ttnn
from models.demos.vision.segmentation.vanilla_unet.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.segmentation.vanilla_unet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:136 x1
    pytest.param(
        ["model.py:136"],
        (),
        {
            "input_tensor": T(
                (1, 1, 307200, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=8.375,
                mean=0.2096,
                std=0.4253,
            ),
            "batch_size": 1,
            "input_h": 480,
            "input_w": 640,
            "channels": 32,
            "kernel_size": [2, 2],
            "stride": [2, 2],
            "padding": [0, 0],
            "dilation": [1, 1],
            "ceil_mode": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "config_tensor_in_dram": True,
        },
        None,
        id="model_136",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:136 x1
    pytest.param(
        ["model.py:136"],
        (),
        {
            "input_tensor": T(
                (1, 1, 76800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=7.1875,
                mean=0.2191,
                std=0.4817,
            ),
            "batch_size": 1,
            "input_h": 240,
            "input_w": 320,
            "channels": 64,
            "kernel_size": [2, 2],
            "stride": [2, 2],
            "padding": [0, 0],
            "dilation": [1, 1],
            "ceil_mode": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "config_tensor_in_dram": True,
        },
        None,
        id="model_136_2",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:136 x1
    pytest.param(
        ["model.py:136"],
        (),
        {
            "input_tensor": T(
                (1, 1, 19200, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.78125,
                mean=0.2794,
                std=0.4387,
            ),
            "batch_size": 1,
            "input_h": 120,
            "input_w": 160,
            "channels": 128,
            "kernel_size": [2, 2],
            "stride": [2, 2],
            "padding": [0, 0],
            "dilation": [1, 1],
            "ceil_mode": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "config_tensor_in_dram": True,
        },
        None,
        id="model_136_3",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:136 x1
    pytest.param(
        ["model.py:136"],
        (),
        {
            "input_tensor": T(
                (1, 1, 4800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.8125,
                mean=0.2133,
                std=0.5026,
            ),
            "batch_size": 1,
            "input_h": 60,
            "input_w": 80,
            "channels": 256,
            "kernel_size": [2, 2],
            "stride": [2, 2],
            "padding": [0, 0],
            "dilation": [1, 1],
            "ceil_mode": False,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dram_slice_config": ttnn.Op2DSliceConfig(
                num_slices=0,
                slice_type=ttnn._ttnn.operations.sliding_window.Op2DSliceConfig.SliceTypeEnum.DRAMSliceHeight,
            ),
            "config_tensor_in_dram": True,
        },
        None,
        id="model_136_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 12 * 8192}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_max_pool2d(device, sites, args, kwargs, device_error):
    # A call with a site not in VANILLA_UNET_HOST_OPS still runs on the device in the model.
    if "max_pool2d" in HOST_OPS or all(f"max_pool2d@{site}" in HOST_OPS for site in sites):
        pytest.skip("max_pool2d or all its call sites are in VANILLA_UNET_HOST_OPS")
    check_call("max_pool2d", device, args, kwargs, device_error)
