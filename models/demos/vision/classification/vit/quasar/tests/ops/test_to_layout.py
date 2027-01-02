# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_layout`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_to_layout.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:280 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:280"],
        (
            T(
                (1, 1, 1960, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=1.0,
                mean=0.03354,
                std=0.4528,
            ),
        ),
        {"layout": ttnn.Layout.TILE, "dtype": ttnn.DataType.BFLOAT16},
        None,
        id="ttnn_optimized_sharded_vit_quasar_280",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:295 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:295"],
        (
            T(
                (1, 1, 1960, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.0,
                high=9.125,
                mean=0.009371,
                std=0.9208,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="ttnn_optimized_sharded_vit_quasar_295",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:315 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:315"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.0,
                high=9.125,
                mean=0.009332,
                std=0.9185,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="ttnn_optimized_sharded_vit_quasar_315",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_layout(device, sites, args, kwargs, device_error):
    if "to_layout" in HOST_OPS or any(f"to_layout@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_layout or its call site is in VIT_HOST_OPS")
    check_call("to_layout", device, args, kwargs, device_error)
