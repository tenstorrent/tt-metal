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
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:374 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:374"],
        (
            T(
                (10, 12, 197, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.53125,
                high=4.1875,
                mean=0.001016,
                std=0.3938,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_374",
    ),
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:425 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:425"],
        (
            T(
                (10, 197, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.84375,
                high=12.1875,
                mean=-0.006928,
                std=0.4078,
            ),
        ),
        {},
        None,
        id="ttnn_optimized_sharded_vit_quasar_425",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reallocate(device, sites, args, kwargs, device_error):
    if "reallocate" in HOST_OPS or any(f"reallocate@{site}" in HOST_OPS for site in sites):
        pytest.skip("reallocate or its call site is in VIT_HOST_OPS")
    check_call("reallocate", device, args, kwargs, device_error)
