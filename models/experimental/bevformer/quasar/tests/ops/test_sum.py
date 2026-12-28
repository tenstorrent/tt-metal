# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``sum`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_sum.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:236 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:236"],
        (T((6, 1, 40000, 4), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),),
        {"dim": -1, "keepdim": True},
        None,
        id="tt_spatial_cross_attention_236",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:242 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:242"],
        (T((1, 1, 6, 40000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),),
        {"dim": -1, "keepdim": True},
        None,
        id="tt_spatial_cross_attention_242",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:243 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:243"],
        (T((1, 1, 6, 40000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),),
        {"dim": -2, "keepdim": True},
        None,
        id="tt_spatial_cross_attention_243",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:360 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:360"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-60095.0,
                high=47245.0,
                mean=-1138.0,
                std=10020.0,
                integral=True,
            ),
        ),
        {"dim": -2, "keepdim": True},
        None,
        id="tt_spatial_cross_attention_360",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:370 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:370"],
        (T((6, 1, 40000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),),
        {"dim": 0, "keepdim": True},
        None,
        id="tt_spatial_cross_attention_370",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:208 x10
    pytest.param(
        ["tt_nms_free_coder.py:208"],
        (T((1, 32, 288, 32), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),),
        {
            "dim": [-2, -1],
            "keepdim": True,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="tt_nms_free_coder_208",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:218 x10
    pytest.param(
        ["tt_nms_free_coder.py:218"],
        (T((1, 1, 1, 32), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),),
        {
            "dim": -1,
            "keepdim": True,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="tt_nms_free_coder_218",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:233 x2
    pytest.param(
        ["tt_nms_free_coder.py:233"],
        (T((1, 1, 320, 320), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),),
        {
            "dim": -1,
            "keepdim": True,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="tt_nms_free_coder_233",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_sum(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "sum" in HOST_OPS or all(f"sum@{site}" in HOST_OPS for site in sites):
        pytest.skip("sum or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("sum", device, args, kwargs, device_error)
