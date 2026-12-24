# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``permute`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_permute.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:323 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:323"],
        (
            T(
                (10, 197, 12, 192),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.5,
                high=14.375,
                mean=-0.005712,
                std=1.062,
            ),
            (
                0,
                2,
                1,
                3,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_323",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:328 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:328"],
        (
            T(
                (10, 12, 197, 64),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.5,
                high=12.25,
                mean=-0.003516,
                std=1.202,
            ),
            (
                0,
                1,
                3,
                2,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_328",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_permute(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "permute" in HOST_OPS or all(f"permute@{site}" in HOST_OPS for site in sites):
        pytest.skip("permute or all its call sites are in VIT_HOST_OPS")
    check_call("permute", device, args, kwargs, device_error)
