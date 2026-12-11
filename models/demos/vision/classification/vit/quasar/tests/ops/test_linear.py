# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``linear`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_linear.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:285 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:285"],
        (
            T(
                (1, 1, 1960, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=1.0,
                mean=0.03354,
                std=0.4528,
            ),
            T(
                (1024, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.400390625,
                high=0.388671875,
                mean=1.109e-05,
                std=0.0444,
            ),
        ),
        {
            "bias": T(
                (1, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.21875,
                high=1.359375,
                mean=0.006981,
                std=0.1933,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "core_grid": ttnn.CoreGrid(x=2, y=1),
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_285",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:349 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:349"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.9609375,
                high=1.171875,
                mean=0.01332,
                std=0.1173,
            ),
            T(
                (768, 2304),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.859375,
                high=1.7890625,
                mean=-2.485e-05,
                std=0.1082,
            ),
        ),
        {
            "bias": T(
                (1, 2304),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.62890625,
                high=0.6796875,
                mean=-0.001858,
                std=0.1475,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "program_config": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_349",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:414 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:414"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5,
                high=4.0,
                mean=0.004895,
                std=0.2701,
            ),
            T(
                (768, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.546875,
                high=1.2890625,
                mean=-1.436e-05,
                std=0.05144,
            ),
        ),
        {
            "bias": T(
                (1, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.40625,
                high=0.341796875,
                mean=-0.002458,
                std=0.0732,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "program_config": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_414",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:436 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:436"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.578125,
                high=5.375,
                mean=0.02316,
                std=0.2061,
            ),
            T(
                (768, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.5703125,
                high=1.375,
                mean=-0.004436,
                std=0.0767,
            ),
        ),
        {
            "bias": T(
                (1, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2177734375,
                high=0.0810546875,
                mean=-0.0725,
                std=0.05218,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "program_config": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_436",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:449 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:449"],
        (
            T(
                (10, 197, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.169921875,
                high=7.3125,
                mean=-0.03993,
                std=0.2041,
            ),
            T(
                (3072, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3125,
                high=2.609375,
                mean=-1.619e-05,
                std=0.05044,
            ),
        ),
        {
            "bias": T(
                (1, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.263671875,
                high=0.203125,
                mean=0.0009611,
                std=0.05008,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "program_config": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_449",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:577 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:577"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.625,
                high=14.75,
                mean=-0.02228,
                std=0.9091,
            ),
            T(
                (768, 1152),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1591796875,
                high=0.162109375,
                mean=-1.093e-06,
                std=0.02749,
            ),
        ),
        {
            "bias": T(
                (1, 1152),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0390625,
                high=0.099609375,
                mean=1.516e-06,
                std=0.01611,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "program_config": None,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi2, packer_l1_acc=True
            ),
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_577",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_linear(device, sites, args, kwargs, device_error):
    if "linear" in HOST_OPS or any(f"linear@{site}" in HOST_OPS for site in sites):
        pytest.skip("linear or its call site is in VIT_HOST_OPS")
    check_call("linear", device, args, kwargs, device_error)
