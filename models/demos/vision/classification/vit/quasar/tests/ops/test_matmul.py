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
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:366 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:366"],
        (
            T(
                (10, 12, 197, 64),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.125,
                high=14.375,
                mean=-0.01456,
                std=1.334,
            ),
            T(
                (10, 12, 64, 197),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.5,
                high=12.25,
                mean=-0.003521,
                std=1.202,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG, "dtype": ttnn.DataType.MXINT8, "program_config": None},
        None,
        id="ttnn_optimized_sharded_vit_quasar_366",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:386 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:386"],
        (
            T(
                (10, 12, 197, 197),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.0,
                mean=0.005053,
                std=0.04192,
            ),
            T(
                (10, 12, 197, 64),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5,
                high=4.25,
                mean=0.0009431,
                std=0.3962,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG, "dtype": ttnn.DataType.MXINT8, "program_config": None},
        "MX matmul needs K to be a tile multiple (the MX tile layout cannot be zero-padded in L1), got K = 197",
        id="ttnn_optimized_sharded_vit_quasar_386",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_matmul(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "matmul" in HOST_OPS or all(f"matmul@{site}" in HOST_OPS for site in sites):
        pytest.skip("matmul or all its call sites are in VIT_HOST_OPS")
    check_call("matmul", device, args, kwargs, device_error)
