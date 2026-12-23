# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``permute`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_permute.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/backbone.py:220 x1
    pytest.param(
        ["backbone.py:220"],
        (
            T(
                (1, 3, 640, 640),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.0,
                mean=0.5195,
                std=0.2767,
            ),
            (
                0,
                2,
                3,
                1,
            ),
        ),
        {},
        None,
        id="backbone_220",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:708 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:711 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:714 x1
    pytest.param(
        ["encoder.py:708", "encoder.py:711", "encoder.py:714"],
        (
            T(
                (1, 400, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=4.65625,
                mean=0.07742,
                std=1.005,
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
        id="encoder_708",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:720 x1
    pytest.param(
        ["encoder.py:720"],
        (
            T(
                (1, 8, 400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.71875,
                high=1.4375,
                mean=-0.00792,
                std=0.4501,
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
        id="encoder_720",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:708 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:711 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:714 x1
    pytest.param(
        ["encoder.py:708", "encoder.py:711", "encoder.py:714"],
        (
            T(
                (1, 300, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.90625,
                high=6.625,
                mean=0.07799,
                std=1.662,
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
        id="encoder_708_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:720 x1
    pytest.param(
        ["encoder.py:720"],
        (
            T(
                (1, 8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.125,
                high=3.859375,
                mean=-0.05646,
                std=1.012,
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
        id="encoder_720_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:210 x1
    pytest.param(
        ["decoder.py:210"],
        (
            T(
                (1, 8400, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.0625,
                mean=-0.01572,
                std=0.3787,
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
        id="decoder_210",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:226 x1
    pytest.param(
        ["decoder.py:226"],
        (
            T(
                (1, 300, 8, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.188201904296875,
                high=1.1422958374023438,
                mean=-0.02411,
                std=0.5976,
            ),
            (
                0,
                2,
                1,
                3,
                4,
                5,
            ),
        ),
        {},
        None,
        id="decoder_226",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:243 x1
    pytest.param(
        ["decoder.py:243"],
        (
            T(
                (1, 300, 8, 3, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07035,
            ),
            (
                0,
                2,
                1,
                3,
                4,
            ),
        ),
        {},
        None,
        id="decoder_243",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:305 x1
    pytest.param(
        ["decoder.py:305"],
        (
            T(
                (1, 8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.265625,
                high=1.25,
                mean=-0.003598,
                std=0.2471,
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
        id="decoder_305",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_permute(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "permute" in HOST_OPS or all(f"permute@{site}" in HOST_OPS for site in sites):
        pytest.skip("permute or all its call sites are in RTDETR_HOST_OPS")
    check_call("permute", device, args, kwargs, device_error)
