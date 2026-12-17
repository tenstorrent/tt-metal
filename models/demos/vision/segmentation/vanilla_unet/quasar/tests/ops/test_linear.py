# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``linear`` call of Vanilla UNet (1x3x480x640, 4 levels, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/segmentation/vanilla_unet/quasar/tests/ops/test_linear.py
"""

import pytest

import ttnn
from models.demos.vision.segmentation.vanilla_unet.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.segmentation.vanilla_unet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/segmentation/vanilla_unet/quasar/tt/model.py:278 x1
    pytest.param(
        ["model.py:278"],
        (
            T(
                (1, 1, 307200, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.515625,
                mean=0.4839,
                std=0.5581,
            ),
            T(
                (32, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.78125,
                high=0.396484375,
                mean=-0.1799,
                std=0.5292,
            ),
        ),
        {
            "bias": T((1, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[-0.3984375]),
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="model_278",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 12 * 8192}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_linear(device, sites, args, kwargs, device_error):
    # A call with a site not in VANILLA_UNET_HOST_OPS still runs on the device in the model.
    if "linear" in HOST_OPS or all(f"linear@{site}" in HOST_OPS for site in sites):
        pytest.skip("linear or all its call sites are in VANILLA_UNET_HOST_OPS")
    check_call("linear", device, args, kwargs, device_error)
