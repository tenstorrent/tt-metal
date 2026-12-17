# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``unsqueeze`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_unsqueeze.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:53 x1
    pytest.param(
        ["tt_head.py:53"],
        (
            T(
                (100, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-3.875,
                high=3.71875,
                mean=-0.004816,
                std=0.9979,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_53",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:55 x1
    pytest.param(
        ["tt_head.py:55"],
        (
            T(
                (100, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.01428,
                std=1.005,
            ),
            1,
        ),
        {},
        None,
        id="tt_head_55",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:66 x1
    pytest.param(
        ["tt_head.py:66"],
        (
            T(
                (256, 100, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.009546,
                std=1.001,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_66",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:200 x3
    pytest.param(
        ["tt_vad.py:200"],
        (
            T(
                (1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.765625,
                high=4.40625,
                mean=-0.05426,
                std=1.382,
            ),
            0,
        ),
        {},
        None,
        id="tt_vad_200",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:319 x2
    pytest.param(
        ["tt_vad.py:319"],
        (
            T(
                (6, 3, 384, 640),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.03125,
                mean=-0.0001643,
                std=0.9997,
            ),
            0,
        ),
        {},
        None,
        id="tt_vad_319",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:310 x2
    pytest.param(
        ["tt_head.py:310"],
        (
            T(
                (20, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.53125,
                high=4.34375,
                mean=-0.01549,
                std=0.9915,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_310",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:311 x2
    pytest.param(
        ["tt_head.py:311"],
        (
            T(
                (100, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.875,
                high=4.3125,
                mean=0.001787,
                std=0.9995,
            ),
            1,
        ),
        {},
        None,
        id="tt_head_311",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:229 x2
    pytest.param(
        ["tt_transformer.py:229"],
        (
            T(
                (10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=4.78125,
                mean=0.0003394,
                std=1.0,
            ),
            1,
        ),
        {},
        None,
        id="tt_transformer_229",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:360 x2, models/experimental/vad/quasar/tt/tt_transformer.py:363 x2
    pytest.param(
        ["tt_transformer.py:360", "tt_transformer.py:363"],
        (
            T(
                (300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=4.09375,
                mean=0.0004469,
                std=0.9976,
            ),
            0,
        ),
        {},
        None,
        id="tt_transformer_360",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:373 x2, models/experimental/vad/quasar/tt/tt_transformer.py:377 x2
    pytest.param(
        ["tt_transformer.py:373", "tt_transformer.py:377"],
        (
            T(
                (2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.65625,
                high=7.25,
                mean=-0.01248,
                std=1.416,
            ),
            0,
        ),
        {},
        None,
        id="tt_transformer_373",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:73 x2
    pytest.param(
        ["tt_decoder.py:73"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
            2,
        ),
        {},
        None,
        id="tt_decoder_73",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:189 x2
    pytest.param(
        ["tt_decoder.py:189"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
            2,
        ),
        {},
        None,
        id="tt_decoder_189",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:121 x2
    pytest.param(
        ["tt_utils.py:121"],
        (
            T(
                (100, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.4762,
                std=0.271,
            ),
            0,
        ),
        {},
        None,
        id="tt_utils_121",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:522 x2
    pytest.param(
        ["tt_head.py:522"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.6171875,
                high=1.6953125,
                mean=0.03966,
                std=0.5136,
            ),
            2,
        ),
        {},
        None,
        id="tt_head_522",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:560 x2
    pytest.param(
        ["tt_head.py:560"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5107,
                std=0.1344,
            ),
            2,
        ),
        {},
        None,
        id="tt_head_560",
    ),
    # models/experimental/vad/quasar/tt/tt_lanenet.py:28 x12
    pytest.param(
        ["tt_lanenet.py:28"],
        (
            T(
                (100, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.15625,
                mean=1.293,
                std=0.7661,
            ),
            0,
        ),
        {},
        None,
        id="tt_lanenet_28",
    ),
    # models/experimental/vad/quasar/tt/tt_lanenet.py:29 x12
    pytest.param(
        ["tt_lanenet.py:29"],
        (
            T(
                (1, 100, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.15625,
                mean=1.293,
                std=0.7661,
            ),
            2,
        ),
        {},
        None,
        id="tt_lanenet_29",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:739 x2, models/experimental/vad/quasar/tt/tt_head.py:923 x2
    pytest.param(
        ["tt_head.py:739", "tt_head.py:923"],
        (
            T(
                (100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.359375,
                mean=0.5256,
                std=0.6615,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_739",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:950 x2
    pytest.param(
        ["tt_head.py:950"],
        (
            T(
                (100,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.369140625,
                high=0.62109375,
                mean=0.5001,
                std=0.05348,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_950",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:963 x2
    pytest.param(
        ["tt_head.py:963"],
        (
            T(
                (1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.359375,
                mean=0.5256,
                std=0.6615,
            ),
            1,
        ),
        {},
        None,
        id="tt_head_963",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:968 x2
    pytest.param(
        ["tt_head.py:968"],
        (
            T(
                (1, 100, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.09814453125,
                high=0.8046875,
                mean=0.3432,
                std=0.1571,
            ),
            1,
        ),
        {},
        None,
        id="tt_head_968",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:973 x2
    pytest.param(
        ["tt_head.py:973"],
        (
            T((1, 100), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.L1_MEMORY_CONFIG, choices=[0.0, 1.0]),
            1,
        ),
        {},
        None,
        id="tt_head_973",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:590 x2
    pytest.param(
        ["tt_head.py:590"],
        (
            T(
                (1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.6875,
                high=4.1875,
                mean=-5.712e-06,
                std=0.9999,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_590",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:676 x2
    pytest.param(
        ["tt_head.py:676"],
        (
            T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.59375,
                high=2.59375,
                mean=-0.0212,
                std=0.9867,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_676",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1046 x2
    pytest.param(
        ["tt_head.py:1046"],
        (
            T(
                (300,),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.58984375,
                high=0.80859375,
                mean=0.6881,
                std=0.04364,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_1046",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1046 x2
    pytest.param(
        ["tt_head.py:1046"],
        (
            T(
                (100,),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.369140625,
                high=0.62109375,
                mean=0.5001,
                std=0.05348,
            ),
            0,
        ),
        {},
        None,
        id="tt_head_1046_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_unsqueeze(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "unsqueeze" in HOST_OPS or all(f"unsqueeze@{site}" in HOST_OPS for site in sites):
        pytest.skip("unsqueeze or all its call sites are in VAD_HOST_OPS")
    check_call("unsqueeze", device, args, kwargs, device_error)
