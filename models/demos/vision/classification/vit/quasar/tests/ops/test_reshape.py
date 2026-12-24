# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``reshape`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_reshape.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:269 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:269"],
        (
            T(
                (10, 14, 14, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=1.0,
                mean=0.03354,
                std=0.4528,
            ),
            (
                1,
                1,
                1960,
                1024,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_269",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:287 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:287"],
        (
            T(
                (1, 1, 1960, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.0,
                high=9.125,
                mean=0.008426,
                std=0.9207,
            ),
            (
                10,
                196,
                768,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_287",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:322 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:322"],
        (
            T(
                (10, 197, 2304),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.5,
                high=14.375,
                mean=-0.005713,
                std=1.062,
            ),
            (
                10,
                197,
                12,
                192,
            ),
        ),
        {},
        "Quasar reshape of MX tensors (DataType::MXINT8) supports only metadata-only views (unchanged last dim and a tile-aligned or unchanged second-to-last dim); reshapes that change the tile structure copy sub-tile face rows and need an MX-aware kernel",
        id="ttnn_optimized_sharded_vit_quasar_322",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reshape(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "reshape" in HOST_OPS or all(f"reshape@{site}" in HOST_OPS for site in sites):
        pytest.skip("reshape or all its call sites are in VIT_HOST_OPS")
    check_call("reshape", device, args, kwargs, device_error)
