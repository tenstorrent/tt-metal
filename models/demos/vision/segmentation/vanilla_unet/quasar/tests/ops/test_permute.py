# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``permute`` call of Vanilla UNet (1x3x480x640, 4 levels, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/segmentation/vanilla_unet/quasar/tests/ops/test_permute.py
"""

import pytest

import ttnn
from models.demos.vision.segmentation.vanilla_unet.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.segmentation.vanilla_unet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:230 x1
    pytest.param(
        ["model.py:230"],
        (
            T(
                (1, 1, 3, 307200),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.75,
                high=4.78125,
                mean=0.0003477,
                std=1.0,
            ),
            (
                0,
                1,
                3,
                2,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_230",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 12 * 8192}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_permute(device, sites, args, kwargs, device_error):
    # A call with a site not in VANILLA_UNET_HOST_OPS still runs on the device in the model.
    if "permute" in HOST_OPS or all(f"permute@{site}" in HOST_OPS for site in sites):
        pytest.skip("permute or all its call sites are in VANILLA_UNET_HOST_OPS")
    check_call("permute", device, args, kwargs, device_error)
