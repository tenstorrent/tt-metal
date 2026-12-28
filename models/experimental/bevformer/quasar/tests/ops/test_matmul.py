# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``matmul`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_matmul.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:240 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:240"],
        (
            T((1, 6, 1250, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T((256, 128), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_240",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:91 x6
    pytest.param(
        ["tt_nms_free_coder.py:91"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.5,
                high=50.0,
                mean=0.03579,
                std=6.68,
            ),
            T((32, 64), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {
            "dtype": ttnn.DataType.FLOAT32,
            "memory_config": ttnn.L1_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="tt_nms_free_coder_91",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_matmul(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "matmul" in HOST_OPS or all(f"matmul@{site}" in HOST_OPS for site in sites):
        pytest.skip("matmul or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("matmul", device, args, kwargs, device_error)
