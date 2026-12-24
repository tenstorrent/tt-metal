# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_memory_config`` call of ViT (vit-base-patch16-224, batch 10, 12 layers, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/classification/vit/quasar/tests/ops/test_to_memory_config.py
"""

import pytest

import ttnn
from models.demos.vision.classification.vit.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.classification.vit.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/classification/vit/quasar/tt/ttnn_optimized_sharded_vit_quasar.py:270 x1
    pytest.param(
        ["ttnn_optimized_sharded_vit_quasar.py:270"],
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
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="ttnn_optimized_sharded_vit_quasar_270",
    ),
]


@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_memory_config(device, sites, args, kwargs, device_error):
    # A call with a site not in VIT_HOST_OPS still runs on the device in the model.
    if "to_memory_config" in HOST_OPS or all(f"to_memory_config@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_memory_config or all its call sites are in VIT_HOST_OPS")
    check_call("to_memory_config", device, args, kwargs, device_error)
