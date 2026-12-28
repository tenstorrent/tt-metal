# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``modulated_deform_conv2d`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_modulated_deform_conv2d.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_modulated_deform_conv.py:82 x24
    pytest.param(
        ["tt_modulated_deform_conv.py:82"],
        (
            T(
                (1, 58, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.140625,
                mean=0.25,
                std=0.4062,
            ),
            T(
                (1, 58, 100, 27),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.671875,
                high=4.9375,
                mean=0.8579,
                std=1.386,
            ),
            T(
                (2304, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.228515625,
                high=0.2451171875,
                mean=2.881e-05,
                std=0.03279,
            ),
            T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.41015625,
                high=0.421875,
                mean=0.01503,
                std=0.1575,
            ),
        ),
        {
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "dilation": (
                1,
                1,
            ),
            "relu": True,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_modulated_deform_conv_82",
    ),
    # models/experimental/bevformer/quasar/tt/tt_modulated_deform_conv.py:82 x24
    pytest.param(
        ["tt_modulated_deform_conv.py:82"],
        (
            T(
                (1, 29, 50, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.109375,
                mean=0.2581,
                std=0.3906,
            ),
            T(
                (1, 29, 50, 27),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.125,
                high=5.78125,
                mean=0.7324,
                std=1.802,
            ),
            T(
                (4608, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1826171875,
                high=0.16015625,
                mean=8.923e-06,
                std=0.02278,
            ),
            T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.51171875,
                high=0.3359375,
                mean=0.007327,
                std=0.1344,
            ),
        ),
        {
            "kernel_size": (
                3,
                3,
            ),
            "stride": (
                1,
                1,
            ),
            "padding": (
                1,
                1,
            ),
            "dilation": (
                1,
                1,
            ),
            "relu": True,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_modulated_deform_conv_82_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_modulated_deform_conv2d(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "modulated_deform_conv2d" in HOST_OPS or all(f"modulated_deform_conv2d@{site}" in HOST_OPS for site in sites):
        pytest.skip("modulated_deform_conv2d or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("modulated_deform_conv2d", device, args, kwargs, device_error)
