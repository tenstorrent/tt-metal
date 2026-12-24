# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``concat`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_concat.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:303 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:303"],
        (
            [
                T(
                    (10, 1, 768),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-0.55078125,
                    high=0.9140625,
                    mean=0.001687,
                    std=0.09338,
                ),
                T(
                    (10, 196, 768),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.ROW_MAJOR,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-9.0,
                    high=9.125,
                    mean=0.008426,
                    std=0.9207,
                ),
            ],
            -2,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="ttnn_optimized_sharded_vit_quasar_303",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_concat(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "concat" in HOST_OPS or all(f"concat@{site}" in HOST_OPS for site in sites):
        pytest.skip("concat or all its call sites are in VIT_HOST_OPS")
    check_call("concat", device, args, kwargs, device_error)
