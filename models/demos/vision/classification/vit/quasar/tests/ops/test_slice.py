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
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:324 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:324"],
        (
            T(
                (10, 12, 197, 192),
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
        id="ttnn_optimized_sharded_vit_quasar_324",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:325 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:325"],
        (
            T(
                (10, 12, 197, 192),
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
        id="ttnn_optimized_sharded_vit_quasar_325",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:326 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:326"],
        (
            T(
                (10, 12, 197, 192),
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
        id="ttnn_optimized_sharded_vit_quasar_326",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "slice" in HOST_OPS or all(f"slice@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice or all its call sites are in VIT_HOST_OPS")
    check_call("slice", device, args, kwargs, device_error)
