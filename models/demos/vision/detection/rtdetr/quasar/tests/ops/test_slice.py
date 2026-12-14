# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``slice`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_slice.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:363 x1
    pytest.param(
        ["model.py:363"],
        (
            T(
                (1, 304),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=81,
                high=8362,
                unique=True,
            ),
            (
                0,
                0,
            ),
            (
                1,
                300,
            ),
        ),
        {},
        None,
        id="model_363",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:373 x1
    pytest.param(
        ["decoder.py:373"],
        (
            T(
                (1, 300, 1, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.98046875,
                mean=0.3056,
                std=0.2828,
            ),
            [0, 0, 0, 0],
            [1, 300, 1, 2],
        ),
        {},
        None,
        id="decoder_373",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:374 x1
    pytest.param(
        ["decoder.py:374"],
        (
            T(
                (1, 300, 1, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.98046875,
                mean=0.3056,
                std=0.2828,
            ),
            [0, 0, 0, 2],
            [1, 300, 1, 4],
        ),
        {},
        None,
        id="decoder_374",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:33 x1
    pytest.param(
        ["model.py:33"],
        (
            T(
                (1, 1, 300, 80),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.625,
                high=-4.8125,
                mean=-7.721,
                std=0.8464,
            ),
            [0, 0, 0, 0],
            [1, 1, 300, 80],
        ),
        {},
        None,
        id="model_33",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:33 x1
    pytest.param(
        ["model.py:33"],
        (
            T(
                (1, 1, 300, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.012451171875,
                high=0.984375,
                mean=0.3105,
                std=0.2792,
            ),
            [0, 0, 0, 0],
            [1, 1, 300, 4],
        ),
        {},
        None,
        id="model_33_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice(device, sites, args, kwargs, device_error):
    if "slice" in HOST_OPS or any(f"slice@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice or its call site is in RTDETR_HOST_OPS")
    check_call("slice", device, args, kwargs, device_error)
