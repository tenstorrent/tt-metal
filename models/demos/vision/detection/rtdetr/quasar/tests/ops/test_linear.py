# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``linear`` call of RT-DETR (r50vd, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/demos/vision/detection/rtdetr/quasar/tests/ops/test_linear.py
"""

import pytest

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tests.ops.op_check import T, check_call
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:703 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:704 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:705 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:723 x1
    pytest.param(
        ["encoder.py:703", "encoder.py:704", "encoder.py:705", "encoder.py:723"],
        (
            T(
                (1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.5625,
                high=2.9375,
                mean=0.3325,
                std=0.6722,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.326171875,
                high=0.310546875,
                mean=0.0002813,
                std=0.07094,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.032470703125,
                high=0.05419921875,
                mean=0.001477,
                std=0.01304,
            )
        },
        None,
        id="encoder_703",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:757 x1
    pytest.param(
        ["encoder.py:757"],
        (
            T(
                (1, 400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.90625,
                high=4.28125,
                mean=0.002078,
                std=1.0,
            ),
            T(
                (256, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.318359375,
                high=0.322265625,
                mean=-8.064e-05,
                std=0.07106,
            ),
        ),
        {
            "bias": T(
                (1024,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1865234375,
                high=0.212890625,
                mean=-0.08227,
                std=0.0467,
            ),
            "activation": "gelu",
        },
        None,
        id="encoder_757",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:764 x1
    pytest.param(
        ["encoder.py:764"],
        (
            T(
                (1, 400, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.169921875,
                high=3.328125,
                mean=-0.02394,
                std=0.2327,
            ),
            T(
                (1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.287109375,
                high=0.30078125,
                mean=-7.332e-05,
                std=0.06275,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.62890625,
                high=0.498046875,
                mean=0.001618,
                std=0.2296,
            )
        },
        None,
        id="encoder_764",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:330 x1, models/demos/vision/detection/rtdetr/quasar/tt/model.py:307 x1
    pytest.param(
        ["decoder.py:330", "model.py:307"],
        (
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.1015625,
                high=0.92578125,
                mean=-0.009959,
                std=0.2296,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.4921875,
                high=0.5234375,
                mean=0.0003799,
                std=0.09478,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6328125,
                high=0.51953125,
                mean=0.001518,
                std=0.172,
            )
        },
        None,
        id="decoder_330",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:322 x1
    pytest.param(
        ["model.py:322"],
        (
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.28125,
                high=4.40625,
                mean=-0.0037,
                std=0.828,
            ),
            T(
                (256, 80),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.333984375,
                high=0.345703125,
                mean=0.0002808,
                std=0.07866,
            ),
        ),
        {
            "bias": T(
                (80,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.9375,
                high=-4.53125,
                mean=-4.738,
                std=0.07961,
            )
        },
        None,
        id="model_322",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:325 x1, models/demos/vision/detection/rtdetr/quasar/tt/model.py:332 x1
    pytest.param(
        ["model.py:325", "model.py:332"],
        (
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.28125,
                high=4.40625,
                mean=-0.0037,
                std=0.828,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.39453125,
                high=0.359375,
                mean=-0.0006012,
                std=0.06509,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.236328125,
                high=0.2275390625,
                mean=-0.05655,
                std=0.1061,
            ),
            "activation": "relu",
        },
        None,
        id="model_325",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/model.py:339 x1
    pytest.param(
        ["model.py:339"],
        (
            T(
                (1, 8400, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=7.03125,
                mean=0.09786,
                std=0.3232,
            ),
            T(
                (256, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.26953125,
                high=1.890625,
                mean=0.02083,
                std=0.1205,
            ),
        ),
        {
            "bias": T(
                (4,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-0.05615234375, -0.005889892578125, -0.0008544921875, 0.050537109375],
            )
        },
        None,
        id="model_339",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:56 x1
    pytest.param(
        ["decoder.py:56"],
        (
            T(
                (1, 300, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.98046875,
                mean=0.3051,
                std=0.2834,
            ),
            T(
                (4, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.796875,
                high=0.271484375,
                mean=-0.04837,
                std=0.2419,
            ),
        ),
        {
            "bias": T(
                (512,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.498046875,
                high=0.375,
                mean=-0.0435,
                std=0.2211,
            ),
            "activation": "relu",
        },
        None,
        id="decoder_56",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:63 x1
    pytest.param(
        ["decoder.py:63"],
        (
            T(
                (1, 300, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.439453125,
                mean=0.03914,
                std=0.0672,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.125,
                high=1.84375,
                mean=-0.000395,
                std=0.1273,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.1044921875,
                high=0.298828125,
                mean=0.00327,
                std=0.04356,
            )
        },
        None,
        id="decoder_63",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:703 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:704 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:705 x1, models/demos/vision/detection/rtdetr/quasar/tt/encoder.py:723 x1
    pytest.param(
        ["encoder.py:703", "encoder.py:704", "encoder.py:705", "encoder.py:723"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.4375,
                high=5.125,
                mean=-0.0339,
                std=0.8551,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.365234375,
                high=0.353515625,
                mean=0.0001267,
                std=0.07508,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.138671875,
                high=0.1474609375,
                mean=0.004692,
                std=0.04459,
            )
        },
        None,
        id="encoder_703_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:347 x1
    pytest.param(
        ["decoder.py:347"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.25,
                high=2.4375,
                mean=-0.03424,
                std=0.5979,
            ),
            T(
                (256, 192),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.255859375,
                high=0.25,
                mean=0.00028,
                std=0.05065,
            ),
        ),
        {
            "bias": T(
                (192,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0625,
                high=4.03125,
                mean=0.002174,
                std=2.382,
            ),
            "dtype": ttnn.DataType.FLOAT32,
        },
        None,
        id="decoder_347",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:358 x1
    pytest.param(
        ["decoder.py:358"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.25,
                high=2.4375,
                mean=-0.03424,
                std=0.5979,
            ),
            T(
                (256, 96),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.267578125,
                high=0.205078125,
                mean=0.000518,
                std=0.05038,
            ),
        ),
        {
            "bias": T(
                (96,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.103515625,
                high=0.099609375,
                mean=0.01454,
                std=0.05261,
            )
        },
        None,
        id="decoder_358",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:403 x1
    pytest.param(
        ["decoder.py:403"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.265625,
                high=1.25,
                mean=-0.003598,
                std=0.2471,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.3359375,
                high=0.376953125,
                mean=-3.67e-05,
                std=0.08916,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.154296875,
                high=0.126953125,
                mean=4.254e-05,
                std=0.04896,
            )
        },
        None,
        id="decoder_403",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:101 x1
    pytest.param(
        ["decoder.py:101"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.25,
                high=3.875,
                mean=-0.01166,
                std=1.012,
            ),
            T(
                (256, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.5,
                high=0.58203125,
                mean=-0.0001841,
                std=0.07378,
            ),
        ),
        {
            "bias": T(
                (1024,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.251953125,
                high=0.1044921875,
                mean=-0.04791,
                std=0.05176,
            ),
            "activation": "relu",
        },
        None,
        id="decoder_101",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:107 x1
    pytest.param(
        ["decoder.py:107"],
        (
            T(
                (1, 300, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.875,
                mean=0.1182,
                std=0.4015,
            ),
            T(
                (1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.80078125,
                high=0.55859375,
                mean=7.227e-05,
                std=0.0714,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.330078125,
                high=0.12890625,
                mean=-0.001109,
                std=0.05622,
            )
        },
        None,
        id="decoder_107",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:56 x2
    pytest.param(
        ["decoder.py:56"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.5625,
                high=3.078125,
                mean=-0.005921,
                std=0.7969,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.349609375,
                high=0.318359375,
                mean=-0.0003826,
                std=0.06738,
            ),
        ),
        {
            "bias": T(
                (256,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2470703125,
                high=0.2177734375,
                mean=-0.01951,
                std=0.07889,
            ),
            "activation": "relu",
        },
        None,
        id="decoder_56_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:63 x1
    pytest.param(
        ["decoder.py:63"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.1171875,
                mean=0.07207,
                std=0.1623,
            ),
            T(
                (256, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.640625,
                high=1.796875,
                mean=0.0159,
                std=0.1118,
            ),
        ),
        {
            "bias": T(
                (4,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-0.0133056640625, -0.006591796875, 0.0001163482666015625, 0.0003376007080078125],
            )
        },
        None,
        id="decoder_63_2",
    ),
    # models/demos/vision/detection/rtdetr/quasar/tt/decoder.py:613 x1
    pytest.param(
        ["decoder.py:613"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.5625,
                high=3.078125,
                mean=-0.005921,
                std=0.7969,
            ),
            T(
                (256, 80),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.3984375,
                high=0.439453125,
                mean=-0.001759,
                std=0.1113,
            ),
        ),
        {
            "bias": T(
                (80,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.78125,
                high=-4.4375,
                mean=-4.648,
                std=0.05548,
            )
        },
        None,
        id="decoder_613",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_linear(device, sites, args, kwargs, device_error):
    # A call with a site not in RTDETR_HOST_OPS still runs on the device in the model.
    if "linear" in HOST_OPS or all(f"linear@{site}" in HOST_OPS for site in sites):
        pytest.skip("linear or all its call sites are in RTDETR_HOST_OPS")
    check_call("linear", device, args, kwargs, device_error)
