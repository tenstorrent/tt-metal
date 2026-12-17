# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``concat`` call of Vanilla UNet (1x3x480x640, 4 levels, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/segmentation/vanilla_unet/quasar/tests/ops/test_concat.py
"""

import pytest

import ttnn
from models.demos.vision.segmentation.vanilla_unet.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.segmentation.vanilla_unet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:27 x1
    pytest.param(
        ["model.py:27"],
        (
            [
                T(
                    (1, 1, 4800, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-1.4921875,
                    high=1.359375,
                    mean=0.002062,
                    std=0.3577,
                ),
                T(
                    (1, 1, 4800, 256),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.0,
                    high=3.8125,
                    mean=0.2133,
                    std=0.5026,
                ),
            ],
        ),
        {"dim": 3, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_27",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:27 x1
    pytest.param(
        ["model.py:27"],
        (
            [
                T(
                    (1, 1, 19200, 128),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.69921875,
                    high=0.7734375,
                    mean=0.005053,
                    std=0.1275,
                ),
                T(
                    (1, 1, 19200, 128),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.0,
                    high=4.78125,
                    mean=0.2794,
                    std=0.4387,
                ),
            ],
        ),
        {"dim": 3, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_27_2",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:27 x1
    pytest.param(
        ["model.py:27"],
        (
            [
                T(
                    (1, 1, 76800, 64),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.7890625,
                    high=0.70703125,
                    mean=-0.02522,
                    std=0.1591,
                ),
                T(
                    (1, 1, 76800, 64),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.0,
                    high=7.1875,
                    mean=0.2191,
                    std=0.4817,
                ),
            ],
        ),
        {"dim": 3, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_27_3",
    ),
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:27 x1
    pytest.param(
        ["model.py:27"],
        (
            [
                T(
                    (1, 1, 307200, 32),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-1.34375,
                    high=1.1171875,
                    mean=0.008919,
                    std=0.2045,
                ),
                T(
                    (1, 1, 307200, 32),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.0,
                    high=8.375,
                    mean=0.2096,
                    std=0.4253,
                ),
            ],
        ),
        {"dim": 3, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_27_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 12 * 8192}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_concat(device, sites, args, kwargs, device_error):
    # A call with a site not in VANILLA_UNET_HOST_OPS still runs on the device in the model.
    if "concat" in HOST_OPS or all(f"concat@{site}" in HOST_OPS for site in sites):
        pytest.skip("concat or all its call sites are in VANILLA_UNET_HOST_OPS")
    check_call("concat", device, args, kwargs, device_error)
