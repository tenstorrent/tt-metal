# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``reshape`` call of RT-DETR (r50vd, RTDETR_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_reshape.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:552 x1, models/demos/vision/detection/rtdetr/quasar/tt/model.py:305 x1
    pytest.param(
        ["encoder.py:552", "model.py:305"],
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
            (
                1,
                400,
                256,
            ),
        ),
        {},
        None,
        id="encoder_552",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:707 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:710 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:713 x1
    pytest.param(
        ["encoder.py:707", "encoder.py:710", "encoder.py:713"],
        (
            T(
                (1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=4.65625,
                mean=0.07742,
                std=1.006,
            ),
            (
                1,
                400,
                8,
                32,
            ),
        ),
        {},
        None,
        id="encoder_707",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:721 x1
    pytest.param(
        ["encoder.py:721"],
        (
            T(
                (1, 400, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7109375,
                high=1.4375,
                mean=-0.007925,
                std=0.4501,
            ),
            (
                1,
                400,
                256,
            ),
        ),
        {},
        None,
        id="encoder_721",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:560 x1
    pytest.param(
        ["encoder.py:560"],
        (
            T(
                (1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=4.3125,
                mean=0.001911,
                std=1.013,
            ),
            (
                1,
                1,
                400,
                256,
            ),
        ),
        {},
        None,
        id="encoder_560",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:176 x1
    pytest.param(
        ["encoder.py:176"],
        (
            T(
                (1, 1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.5,
                mean=0.309,
                std=0.6619,
            ),
            (
                1,
                20,
                20,
                256,
            ),
        ),
        {},
        None,
        id="encoder_176",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:188 x1
    pytest.param(
        ["encoder.py:188"],
        (
            T(
                (1, 40, 40, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.5,
                mean=0.309,
                std=0.6619,
            ),
            (
                1,
                1,
                1600,
                256,
            ),
        ),
        {},
        None,
        id="encoder_188",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:176 x1
    pytest.param(
        ["encoder.py:176"],
        (
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.84375,
                mean=0.254,
                std=0.5993,
            ),
            (
                1,
                40,
                40,
                256,
            ),
        ),
        {},
        None,
        id="encoder_176_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:188 x1
    pytest.param(
        ["encoder.py:188"],
        (
            T(
                (1, 80, 80, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.279296875,
                high=4.84375,
                mean=0.254,
                std=0.5993,
            ),
            (
                1,
                1,
                6400,
                256,
            ),
        ),
        {},
        None,
        id="encoder_188_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:305 x1
    pytest.param(
        ["model.py:305"],
        (
            T(
                (1, 1, 6400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7734375,
                high=2.015625,
                mean=-0.01093,
                std=0.2467,
            ),
            (
                1,
                6400,
                256,
            ),
        ),
        {},
        None,
        id="model_305",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:305 x1
    pytest.param(
        ["model.py:305"],
        (
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.83203125,
                high=0.8046875,
                mean=-0.01013,
                std=0.1841,
            ),
            (
                1,
                1600,
                256,
            ),
        ),
        {},
        None,
        id="model_305_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:707 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:710 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:713 x1
    pytest.param(
        ["encoder.py:707", "encoder.py:710", "encoder.py:713"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.84375,
                high=6.625,
                mean=0.07781,
                std=1.662,
            ),
            (
                1,
                300,
                8,
                32,
            ),
        ),
        {},
        None,
        id="encoder_707_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:721 x1
    pytest.param(
        ["encoder.py:721"],
        (
            T(
                (1, 300, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.125,
                high=3.859375,
                mean=-0.05678,
                std=1.011,
            ),
            (
                1,
                300,
                256,
            ),
        ),
        {},
        None,
        id="encoder_721_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:332 x1
    pytest.param(
        ["decoder.py:332"],
        (
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.078125,
                mean=-0.01572,
                std=0.3787,
            ),
            (
                1,
                8400,
                8,
                32,
            ),
        ),
        {},
        None,
        id="decoder_332",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:350 x1
    pytest.param(
        ["decoder.py:350"],
        (
            T(
                (1, 300, 192),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.328125,
                high=7.31640625,
                mean=-0.001731,
                std=2.314,
            ),
            (
                1,
                300,
                8,
                3,
                4,
                2,
            ),
        ),
        {},
        None,
        id="decoder_350",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:360 x1
    pytest.param(
        ["decoder.py:360"],
        (
            T(
                (1, 300, 96),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.71875,
                high=4.25,
                mean=0.3847,
                std=1.151,
            ),
            (
                1,
                300,
                8,
                12,
            ),
        ),
        {},
        None,
        id="decoder_360",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:365 x1
    pytest.param(
        ["decoder.py:365"],
        (
            T(
                (1, 300, 8, 12),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07032,
            ),
            (
                1,
                300,
                8,
                3,
                4,
            ),
        ),
        {},
        None,
        id="decoder_365",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:375 x1, models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:379 x1
    pytest.param(
        ["decoder.py:375", "decoder.py:379"],
        (
            T(
                (1, 300, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0179443359375,
                high=0.98046875,
                mean=0.4895,
                std=0.2945,
            ),
            (
                1,
                300,
                1,
                1,
                1,
                2,
            ),
        ),
        {},
        None,
        id="decoder_375",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:210 x1
    pytest.param(
        ["decoder.py:210"],
        (
            T(
                (1, 8, 8400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.078125,
                mean=-0.01572,
                std=0.3787,
            ),
            (
                8,
                8400,
                32,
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
                (1, 8, 300, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1892814636230469,
                high=1.1426277160644531,
                mean=-0.02161,
                std=0.5938,
            ),
            (
                8,
                300,
                3,
                4,
                2,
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
                (1, 8, 300, 3, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07032,
            ),
            (
                8,
                300,
                3,
                4,
            ),
        ),
        {},
        None,
        id="decoder_243",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:257 x1
    pytest.param(
        ["decoder.py:257"],
        (
            T(
                (8, 6400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.078125,
                mean=-0.0186,
                std=0.377,
            ),
            (
                8,
                80,
                80,
                32,
            ),
        ),
        {},
        None,
        id="decoder_257",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:262 x3
    pytest.param(
        ["decoder.py:262"],
        (
            T(
                (8, 300, 1, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1892814636230469,
                high=1.1426277160644531,
                mean=-0.02101,
                std=0.5977,
            ),
            (
                8,
                1200,
                1,
                2,
            ),
        ),
        {},
        None,
        id="decoder_262",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:268 x3
    pytest.param(
        ["decoder.py:268"],
        (
            T(
                (8, 300, 1, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00848388671875,
                high=0.45703125,
                mean=0.1337,
                std=0.0774,
            ),
            (
                8,
                300,
                4,
                1,
            ),
        ),
        {},
        None,
        id="decoder_268",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:283 x3
    pytest.param(
        ["decoder.py:283"],
        (
            T(
                (8, 1200, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.671875,
                high=1.5,
                mean=-0.01947,
                std=0.3584,
            ),
            (
                8,
                300,
                4,
                32,
            ),
        ),
        {},
        None,
        id="decoder_283",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:290 x3
    pytest.param(
        ["decoder.py:290"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.2578125,
                high=1.2421875,
                mean=-0.01231,
                std=0.1984,
            ),
            (
                8,
                300,
                32,
            ),
        ),
        {},
        None,
        id="decoder_290",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:257 x1
    pytest.param(
        ["decoder.py:257"],
        (
            T(
                (8, 1600, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3828125,
                high=1.40625,
                mean=-0.02464,
                std=0.3618,
            ),
            (
                8,
                40,
                40,
                32,
            ),
        ),
        {},
        None,
        id="decoder_257_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:257 x1
    pytest.param(
        ["decoder.py:257"],
        (
            T(
                (8, 400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.734375,
                high=1.8203125,
                mean=0.06615,
                std=0.455,
            ),
            (
                8,
                20,
                20,
                32,
            ),
        ),
        {},
        None,
        id="decoder_257_3",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:301 x1
    pytest.param(
        ["decoder.py:301"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.265625,
                high=1.25,
                mean=-0.003696,
                std=0.247,
            ),
            (
                1,
                8,
                300,
                32,
            ),
        ),
        {},
        None,
        id="decoder_301",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:303 x1
    pytest.param(
        ["decoder.py:303"],
        (
            T(
                (1, 300, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.265625,
                high=1.25,
                mean=-0.003696,
                std=0.247,
            ),
            (
                1,
                300,
                256,
            ),
        ),
        {},
        None,
        id="decoder_303",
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
            [1, 300, 80],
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
            [1, 300, 4],
        ),
        {},
        None,
        id="model_33_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reshape(device, sites, args, kwargs, device_error):
    if "reshape" in HOST_OPS or any(f"reshape@{site}" in HOST_OPS for site in sites):
        pytest.skip("reshape or its call site is in RTDETR_HOST_OPS")
    check_call("reshape", device, args, kwargs, device_error)
