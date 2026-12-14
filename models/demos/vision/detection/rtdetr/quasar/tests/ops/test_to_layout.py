# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_layout`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_to_layout.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:548 x1
    pytest.param(
        ["encoder.py:548"],
        (
            T(
                (1, 1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.171875,
                high=1.9375,
                mean=-0.1093,
                std=0.4491,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="encoder_548",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:173 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:265 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:267 x1
    pytest.param(
        ["encoder.py:173", "encoder.py:265", "encoder.py:267"],
        (
            T(
                (1, 1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.5,
                mean=0.309,
                std=0.6619,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="encoder_173",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:229 x1
    pytest.param(
        ["encoder.py:229"],
        (
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.5,
                mean=0.309,
                std=0.6619,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="encoder_229",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:173 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:231 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:265 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:267 x1
    pytest.param(
        ["encoder.py:173", "encoder.py:231", "encoder.py:265", "encoder.py:267"],
        (
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.0,
                high=6.40625,
                mean=0.08876,
                std=1.238,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="encoder_173_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:229 x1
    pytest.param(
        ["encoder.py:229"],
        (
            T(
                (1, 1, 6400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.84375,
                mean=0.254,
                std=0.5993,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="encoder_229_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:231 x1
    pytest.param(
        ["encoder.py:231"],
        (
            T(
                (1, 1, 6400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.3125,
                high=6.09375,
                mean=-0.02518,
                std=0.8277,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="encoder_231",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:308 x1
    pytest.param(
        ["model.py:308"],
        (
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7734375,
                high=2.015625,
                mean=-0.01043,
                std=0.2352,
            ),
        ),
        {"layout": ttnn.Layout.TILE, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_308",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:356 x1
    pytest.param(
        ["model.py:356"],
        (
            T(
                (1, 8400),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.3125,
                high=-3.78125,
                mean=-6.241,
                std=0.7909,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="model_356",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:211 x1
    pytest.param(
        ["decoder.py:211"],
        (
            T(
                (8, 8400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.078125,
                mean=-0.01572,
                std=0.3787,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"dtype": ttnn.DataType.BFLOAT16, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_211",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:230 x1
    pytest.param(
        ["decoder.py:230"],
        (
            T(
                (8, 300, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1892814636230469,
                high=1.1426277160644531,
                mean=-0.02161,
                std=0.5938,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"dtype": ttnn.DataType.FLOAT32, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_230",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:247 x1
    pytest.param(
        ["decoder.py:247"],
        (
            T(
                (8, 300, 3, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07032,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"dtype": ttnn.DataType.BFLOAT16, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="decoder_247",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:304 x1
    pytest.param(
        ["decoder.py:304"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.265625,
                high=1.25,
                mean=-0.003696,
                std=0.247,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        None,
        id="decoder_304",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_layout(device, sites, args, kwargs, device_error):
    if "to_layout" in HOST_OPS or any(f"to_layout@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_layout or its call site is in RTDETR_HOST_OPS")
    check_call("to_layout", device, args, kwargs, device_error)
