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
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:277 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:277"],
        (
            T(
                (1, 1, 1960, 1024),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=1.0,
                mean=0.03355,
                std=0.4534,
            ),
            T(
                (1024, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.40234375,
                high=0.390625,
                mean=1.108e-05,
                std=0.0444,
            ),
        ),
        {
            "bias": T(
                (1, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.21875,
                high=1.359375,
                mean=0.006939,
                std=0.1931,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.BFLOAT16,
            "core_grid": ttnn.CoreGrid(x=2, y=1),
        },
        "MX bias tensors are not supported, got DataType::MXINT8",
        id="ttnn_optimized_sharded_vit_quasar_277",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:340 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:340"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.953125,
                high=1.15625,
                mean=0.01334,
                std=0.1179,
            ),
            T(
                (768, 2304),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.859375,
                high=1.796875,
                mean=-2.458e-05,
                std=0.1082,
            ),
        ),
        {
            "bias": T(
                (1, 2304),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6328125,
                high=0.6796875,
                mean=-0.001884,
                std=0.1475,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.MXINT8,
            "program_config": None,
        },
        "MX bias tensors are not supported, got DataType::MXINT8",
        id="ttnn_optimized_sharded_vit_quasar_340",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:401 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:401"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.4375,
                high=4.0625,
                mean=0.005025,
                std=0.2725,
            ),
            T(
                (768, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.5625,
                high=1.28125,
                mean=-1.442e-05,
                std=0.05144,
            ),
        ),
        {
            "bias": T(
                (1, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.40625,
                high=0.34375,
                mean=-0.002472,
                std=0.07318,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.MXINT8,
            "program_config": None,
        },
        "MX bias tensors are not supported, got DataType::MXINT8",
        id="ttnn_optimized_sharded_vit_quasar_401",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:422 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:422"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.53125,
                high=5.375,
                mean=0.02315,
                std=0.207,
            ),
            T(
                (768, 3072),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.5625,
                high=1.375,
                mean=-0.004436,
                std=0.0767,
            ),
        ),
        {
            "bias": T(
                (1, 3072),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.21875,
                high=0.080078125,
                mean=-0.07249,
                std=0.05218,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.MXINT8,
            "program_config": None,
            "activation": "gelu",
        },
        "MX bias tensors are not supported, got DataType::MXINT8",
        id="ttnn_optimized_sharded_vit_quasar_422",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:434 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:434"],
        (
            T(
                (10, 197, 3072),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1875,
                high=7.4375,
                mean=-0.03938,
                std=0.2048,
            ),
            T(
                (3072, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3125,
                high=2.625,
                mean=-1.652e-05,
                std=0.05044,
            ),
        ),
        {
            "bias": T(
                (1, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.26171875,
                high=0.203125,
                mean=0.0009721,
                std=0.05006,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.MXINT8,
            "program_config": None,
        },
        "MX bias tensors are not supported, got DataType::MXINT8",
        id="ttnn_optimized_sharded_vit_quasar_434",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:561 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:561"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.5625,
                high=14.875,
                mean=-0.0223,
                std=0.9088,
            ),
            T(
                (768, 1152),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.16015625,
                high=0.162109375,
                mean=-1.355e-06,
                std=0.0275,
            ),
        ),
        {
            "bias": T(
                (1, 1152),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0390625,
                high=0.099609375,
                mean=2.967e-06,
                std=0.0161,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": ttnn.DataType.MXINT8,
            "program_config": None,
        },
        "MX bias tensors are not supported, got DataType::MXINT8",
        id="ttnn_optimized_sharded_vit_quasar_561",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_linear(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "linear" in HOST_OPS or all(f"linear@{site}" in HOST_OPS for site in sites):
        pytest.skip("linear or all its call sites are in VIT_HOST_OPS")
    check_call("linear", device, args, kwargs, device_error)
