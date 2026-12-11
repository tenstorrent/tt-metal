# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``add`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_add.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:316 x1, models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:471 x12, models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:496 x12
    pytest.param(
        [
            "ttnn_optimized_sharded_vit_quasar.py:316",
            "ttnn_optimized_sharded_vit_quasar.py:471",
            "ttnn_optimized_sharded_vit_quasar.py:496",
        ],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.0,
                high=9.125,
                mean=0.009332,
                std=0.9185,
            ),
            T(
                (10, 197, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0546875,
                high=1.078125,
                mean=0.0005451,
                std=0.1436,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG, "dtype": ttnn.DataType.BFLOAT16},
        None,
        id="ttnn_optimized_sharded_vit_quasar_316",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_add(device, sites, args, kwargs, device_error):
    if "add" in HOST_OPS or any(f"add@{site}" in HOST_OPS for site in sites):
        pytest.skip("add or its call site is in VIT_HOST_OPS")
    check_call("add", device, args, kwargs, device_error)
