# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``reallocate`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_reallocate.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:364 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:364"],
        (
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
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_364",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:411 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:411"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.MXINT8,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.8125,
                high=12.375,
                mean=-0.007196,
                std=0.4136,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_411",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reallocate(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "reallocate" in HOST_OPS or all(f"reallocate@{site}" in HOST_OPS for site in sites):
        pytest.skip("reallocate or all its call sites are in VIT_HOST_OPS")
    check_call("reallocate", device, args, kwargs, device_error)
