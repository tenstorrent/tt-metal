# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``reshape`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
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
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:552 x1, models/demos/vision/detection/rtdetr/quasar/tt/model.py:297 x1
    pytest.param(
        ["encoder.py:552", "model.py:297"],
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
                std=1.005,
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
                low=-1.71875,
                high=1.4375,
                mean=-0.00792,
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
                low=-4.1875,
                high=4.3125,
                mean=0.001906,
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
                mean=0.3088,
                std=0.6618,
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
                mean=0.3088,
                std=0.6617,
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
                std=0.5992,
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
                std=0.5992,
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
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:297 x1
    pytest.param(
        ["model.py:297"],
        (
            T(
                (1, 1, 6400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7734375,
                high=2.015625,
                mean=-0.01094,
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
        id="model_297",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:297 x1
    pytest.param(
        ["model.py:297"],
        (
            T(
                (1, 1, 1600, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.83203125,
                high=0.8046875,
                mean=-0.01012,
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
        id="model_297_2",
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
                low=-6.90625,
                high=6.625,
                mean=0.07799,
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
                mean=-0.05646,
                std=1.012,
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
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:335 x1
    pytest.param(
        ["decoder.py:335"],
        (
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.0625,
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
        id="decoder_335",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:353 x1
    pytest.param(
        ["decoder.py:353"],
        (
            T(
                (1, 300, 192),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.359375,
                high=7.3359375,
                mean=-0.001773,
                std=2.315,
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
        id="decoder_353",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:363 x1
    pytest.param(
        ["decoder.py:363"],
        (
            T(
                (1, 300, 96),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.75,
                high=4.25,
                mean=0.3845,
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
        id="decoder_363",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:368 x1
    pytest.param(
        ["decoder.py:368"],
        (
            T(
                (1, 300, 8, 12),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07035,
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
        id="decoder_368",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:377 x1, models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:381 x1
    pytest.param(
        ["decoder.py:377", "decoder.py:381"],
        (
            T(
                (1, 300, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0174560546875,
                high=0.98046875,
                mean=0.4882,
                std=0.2963,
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
        id="decoder_377",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:211 x1
    pytest.param(
        ["decoder.py:211"],
        (
            T(
                (1, 8, 8400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.0625,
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
        id="decoder_211",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:227 x1
    pytest.param(
        ["decoder.py:227"],
        (
            T(
                (1, 8, 300, 3, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.188201904296875,
                high=1.1422958374023438,
                mean=-0.02411,
                std=0.5976,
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
        id="decoder_227",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:244 x1
    pytest.param(
        ["decoder.py:244"],
        (
            T(
                (1, 8, 300, 3, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5.435943603515625e-05,
                high=0.45703125,
                mean=0.08333,
                std=0.07035,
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
        id="decoder_244",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:258 x1
    pytest.param(
        ["decoder.py:258"],
        (
            T(
                (8, 6400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.515625,
                high=2.0625,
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
        id="decoder_258",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:263 x3
    pytest.param(
        ["decoder.py:263"],
        (
            T(
                (8, 300, 1, 4, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.188201904296875,
                high=1.1422958374023438,
                mean=-0.02352,
                std=0.6015,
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
        id="decoder_263",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:269 x3
    pytest.param(
        ["decoder.py:269"],
        (
            T(
                (8, 300, 1, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00848388671875,
                high=0.45703125,
                mean=0.1337,
                std=0.07748,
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
        id="decoder_269",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:286 x3
    pytest.param(
        ["decoder.py:286"],
        (
            T(
                (8, 1200, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.65625,
                high=1.5,
                mean=-0.01931,
                std=0.358,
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
        id="decoder_286",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:293 x3
    pytest.param(
        ["decoder.py:293"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.2578125,
                high=1.2421875,
                mean=-0.01223,
                std=0.1983,
            ),
            (
                8,
                300,
                32,
            ),
        ),
        {},
        None,
        id="decoder_293",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:258 x1
    pytest.param(
        ["decoder.py:258"],
        (
            T(
                (8, 1600, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3828125,
                high=1.4296875,
                mean=-0.02463,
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
        id="decoder_258_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:258 x1
    pytest.param(
        ["decoder.py:258"],
        (
            T(
                (8, 400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7265625,
                high=1.8125,
                mean=0.06613,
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
        id="decoder_258_3",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:304 x1
    pytest.param(
        ["decoder.py:304"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.265625,
                high=1.25,
                mean=-0.003598,
                std=0.2471,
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
        id="decoder_304",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:306 x1
    pytest.param(
        ["decoder.py:306"],
        (
            T(
                (1, 300, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.265625,
                high=1.25,
                mean=-0.003598,
                std=0.2471,
            ),
            (
                1,
                300,
                256,
            ),
        ),
        {},
        None,
        id="decoder_306",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reshape(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "reshape" in HOST_OPS or all(f"reshape@{site}" in HOST_OPS for site in sites):
        pytest.skip("reshape or all its call sites are in RTDETR_HOST_OPS")
    check_call("reshape", device, args, kwargs, device_error)
