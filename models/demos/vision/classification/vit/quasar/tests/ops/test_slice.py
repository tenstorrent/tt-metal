# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``slice`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_slice.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:333 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:333"],
        (
            T(
                (10, 12, 197, 192),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.5,
                high=14.1875,
                mean=-0.005443,
                std=1.056,
            ),
            (
                0,
                0,
                0,
                0,
            ),
            (
                10,
                12,
                197,
                64,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_333",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:334 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:334"],
        (
            T(
                (10, 12, 197, 192),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.5,
                high=14.1875,
                mean=-0.005443,
                std=1.056,
            ),
            (
                0,
                0,
                0,
                64,
            ),
            (
                10,
                12,
                197,
                128,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_334",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:335 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:335"],
        (
            T(
                (10, 12, 197, 192),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.5,
                high=14.1875,
                mean=-0.005443,
                std=1.056,
            ),
            (
                0,
                0,
                0,
                128,
            ),
            (
                10,
                12,
                197,
                192,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_335",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice(device, sites, args, kwargs, device_error):
    if "slice" in HOST_OPS or any(f"slice@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice or its call site is in VIT_HOST_OPS")
    check_call("slice", device, args, kwargs, device_error)
