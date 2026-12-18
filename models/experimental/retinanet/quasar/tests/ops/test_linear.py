# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``linear`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_linear.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 16384, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=134.0,
                mean=16.3,
                std=12.54,
            ),
            T(
                (64, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.8671875,
                high=0.75,
                mean=-0.009055,
                std=0.09179,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-19.375,
                high=19.375,
                mean=2.563,
                std=6.042,
            ),
            "activation": "relu",
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x6
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 16384, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=24.375,
                mean=2.829,
                std=3.294,
            ),
            T(
                (64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.4375,
                high=1.6953125,
                mean=-0.004174,
                std=0.1257,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-14.75,
                high=12.0625,
                mean=0.3524,
                std=4.18,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 16384, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=64.5,
                mean=1.597,
                std=4.357,
            ),
            T(
                (256, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.4921875,
                high=4.15625,
                mean=-0.005262,
                std=0.1258,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.8125,
                high=21.375,
                mean=0.2417,
                std=3.821,
            ),
            "activation": "relu",
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 16384, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=75.0,
                mean=2.221,
                std=4.845,
            ),
            T(
                (256, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1015625,
                high=1.09375,
                mean=-0.009914,
                std=0.1046,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.9375,
                high=5.8125,
                mean=0.4742,
                std=2.474,
            ),
            "activation": "relu",
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_4",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x4
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 4096, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=16.125,
                mean=1.607,
                std=2.112,
            ),
            T(
                (128, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1015625,
                high=1.6640625,
                mean=-0.002986,
                std=0.09908,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-16.0,
                high=11.5,
                mean=0.3335,
                std=2.551,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_5",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 4096, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=66.5,
                mean=2.218,
                std=4.835,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.828125,
                high=1.234375,
                mean=-0.002872,
                std=0.05126,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.28125,
                high=11.5,
                mean=0.746,
                std=1.725,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_6",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 4096, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=39.75,
                mean=1.233,
                std=2.593,
            ),
            T(
                (512, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.408203125,
                high=0.7890625,
                mean=-0.001271,
                std=0.02759,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.75,
                high=4.34375,
                mean=-0.01657,
                std=1.873,
            ),
            "activation": "relu",
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_7",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 4096, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=33.0,
                mean=1.026,
                std=2.134,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.890625,
                high=0.8828125,
                mean=-0.003487,
                std=0.06511,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.84375,
                high=3.296875,
                mean=-0.5822,
                std=1.468,
            ),
            "activation": "relu",
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_8",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x4
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=12.4375,
                mean=1.534,
                std=1.679,
            ),
            T(
                (256, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1171875,
                high=1.0859375,
                mean=-0.002934,
                std=0.07662,
            ),
        ),
        {
            "bias": T(
                (1, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.25,
                high=11.5625,
                mean=0.3115,
                std=2.098,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_9",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 1024, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=32.0,
                mean=1.022,
                std=2.129,
            ),
            T(
                (512, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.046875,
                high=0.72265625,
                mean=-0.00154,
                std=0.02653,
            ),
        ),
        {
            "bias": T(
                (1, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.46875,
                high=6.21875,
                mean=0.2817,
                std=0.9385,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_10",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 1024, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=25.125,
                mean=0.7358,
                std=1.653,
            ),
            T(
                (1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2470703125,
                high=0.306640625,
                mean=-0.0009076,
                std=0.0182,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.3125,
                high=4.46875,
                mean=-0.4038,
                std=1.211,
            ),
            "activation": "relu",
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_11",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 1024, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=20.875,
                mean=0.6526,
                std=1.457,
            ),
            T(
                (1024, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.5703125,
                high=0.6015625,
                mean=-0.004241,
                std=0.05966,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=2.71875,
                mean=-0.5211,
                std=1.035,
            ),
            "activation": "relu",
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_12",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x4
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=10.125,
                mean=0.8306,
                std=1.411,
            ),
            T(
                (512, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.265625,
                high=1.078125,
                mean=-0.0167,
                std=0.1166,
            ),
        ),
        {
            "bias": T(
                (1, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.25,
                high=10.8125,
                mean=0.7479,
                std=2.588,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_13",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 256, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=19.375,
                mean=0.652,
                std=1.454,
            ),
            T(
                (1024, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.9921875,
                high=0.97265625,
                mean=-0.005358,
                std=0.06498,
            ),
        ),
        {
            "bias": T(
                (1, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.3125,
                high=5.09375,
                mean=-0.8758,
                std=1.693,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_14",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 256, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=24.375,
                mean=0.2509,
                std=1.226,
            ),
            T(
                (2048, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.255859375,
                high=0.2890625,
                mean=-0.002518,
                std=0.02234,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=2.953125,
                mean=0.2472,
                std=0.5791,
            ),
            "activation": "relu",
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_15",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 4096, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=33.0,
                mean=1.026,
                std=2.134,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2119140625,
                high=0.228515625,
                mean=-4.066e-05,
                std=0.03407,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.00982666015625,
                high=0.01202392578125,
                mean=0.0003599,
                std=0.003878,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_16",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 1024, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=20.875,
                mean=0.6526,
                std=1.457,
            ),
            T(
                (1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1787109375,
                high=0.1943359375,
                mean=-1.323e-05,
                std=0.02944,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0146484375,
                high=0.0147705078125,
                mean=5.361e-05,
                std=0.005135,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_17",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:274 x2
    pytest.param(
        ["utils.py:274"],
        (
            T(
                (1, 1, 256, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=28.0,
                mean=0.1967,
                std=1.068,
            ),
            T(
                (2048, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1396484375,
                high=0.130859375,
                mean=-3.893e-05,
                std=0.02955,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.08837890625,
                high=0.0927734375,
                mean=0.003974,
                std=0.03233,
            ),
            "activation": None,
            "dtype": ttnn.DataType.BFLOAT16,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "compute_kernel_config": ttnn.WormholeComputeKernelConfig(
                fp32_dest_acc_en=True, math_approx_mode=False, math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        },
        None,
        id="utils_274_18",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_linear(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "linear" in HOST_OPS or all(f"linear@{site}" in HOST_OPS for site in sites):
        pytest.skip("linear or all its call sites are in RETINANET_HOST_OPS")
    check_call("linear", device, args, kwargs, device_error)
