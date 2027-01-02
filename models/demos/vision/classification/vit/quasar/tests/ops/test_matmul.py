# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``matmul`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_matmul.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:376 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:376"],
        (
            T(
                (10, 12, 197, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-12.9375,
                high=14.1875,
                mean=-0.01409,
                std=1.327,
            ),
            T(
                (10, 12, 64, 197),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.5,
                high=12.0625,
                mean=-0.003254,
                std=1.196,
            ),
        ),
        {
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "program_config": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_376",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:398 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:398"],
        (
            T(
                (10, 12, 197, 197),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.0,
                mean=0.005076,
                std=0.0417,
            ),
            T(
                (10, 12, 197, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.53125,
                high=4.1875,
                mean=0.001016,
                std=0.3938,
            ),
        ),
        {
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "program_config": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_398",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_matmul(device, sites, args, kwargs, device_error):
    if "matmul" in HOST_OPS or any(f"matmul@{site}" in HOST_OPS for site in sites):
        pytest.skip("matmul or its call site is in VIT_HOST_OPS")
    check_call("matmul", device, args, kwargs, device_error)
