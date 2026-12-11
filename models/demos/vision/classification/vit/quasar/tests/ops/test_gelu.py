# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``gelu`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_gelu.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:447 x12
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:447"],
        (
            T(
                (10, 197, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.75,
                high=7.3125,
                mean=-1.272,
                std=1.179,
            ),
        ),
        {
            "output_tensor": T(
                (10, 197, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.75,
                high=7.3125,
                mean=-1.272,
                std=1.179,
            )
        },
        None,
        id="ttnn_optimized_sharded_vit_quasar_447",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_gelu(device, sites, args, kwargs, device_error):
    if "gelu" in HOST_OPS or any(f"gelu@{site}" in HOST_OPS for site in sites):
        pytest.skip("gelu or its call site is in VIT_HOST_OPS")
    check_call("gelu", device, args, kwargs, device_error)
