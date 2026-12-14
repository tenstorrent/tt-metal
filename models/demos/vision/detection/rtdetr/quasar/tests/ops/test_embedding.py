# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``embedding`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_embedding.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:367 x1
    pytest.param(
        ["model.py:367"],
        (
            T(
                (1, 300),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=81,
                high=8362,
                unique=True,
            ),
            T(
                (1, 8400, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.9375,
                high=20.875,
                mean=-1.359,
                std=1.982,
                specials=[3.3895313892515355e38],
                special_share=0.04702,
            ),
        ),
        {"layout": ttnn.Layout.TILE, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_367",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:374 x1
    pytest.param(
        ["model.py:374"],
        (
            T(
                (1, 300),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=81,
                high=8362,
                unique=True,
            ),
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.28125,
                high=4.40625,
                mean=-0.003701,
                std=0.828,
            ),
        ),
        {"layout": ttnn.Layout.TILE, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_374",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_embedding(device, sites, args, kwargs, device_error):
    if "embedding" in HOST_OPS or any(f"embedding@{site}" in HOST_OPS for site in sites):
        pytest.skip("embedding or its call site is in RTDETR_HOST_OPS")
    check_call("embedding", device, args, kwargs, device_error)
