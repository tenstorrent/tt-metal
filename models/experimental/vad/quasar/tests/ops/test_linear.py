# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``linear`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_linear.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_transformer.py:250 x2
    pytest.param(
        ["tt_transformer.py:250"],
        (
            T(
                (1, 18),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.171875,
                high=1.5390625,
                mean=-0.03147,
                std=0.8836,
            ),
            T(
                (18, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2353515625,
                high=0.2353515625,
                mean=0.003288,
                std=0.1352,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.232421875,
                high=0.2333984375,
                mean=-0.01329,
                std=0.1372,
            )
        },
        None,
        id="tt_transformer_250",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:252 x2
    pytest.param(
        ["tt_transformer.py:252"],
        (
            T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.515625,
                mean=0.2658,
                std=0.3554,
            ),
            T(
                (128, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.08837890625,
                high=0.08837890625,
                mean=0.0001186,
                std=0.05106,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.087890625,
                high=0.08837890625,
                mean=0.00119,
                std=0.05197,
            )
        },
        None,
        id="tt_transformer_252",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x9
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.5,
                high=8.5625,
                mean=3.079e-05,
                std=1.416,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0002355,
                std=0.0361,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.061767578125,
                mean=-0.003272,
                std=0.03602,
            )
        },
        None,
        id="matmul_helpers_39",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 10000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.09375,
                high=10.3125,
                mean=-0.004756,
                std=1.584,
            ),
            T(
                (512, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=2.082e-06,
                std=0.02545,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=4.0,
                mean=-1.865e-08,
                std=2.381,
            )
        },
        None,
        id="matmul_helpers_39_2",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 10000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.09375,
                high=10.3125,
                mean=-0.004756,
                std=1.584,
            ),
            T(
                (512, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=4.773e-05,
                std=0.02563,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.043212890625,
                high=0.04345703125,
                mean=-0.0005245,
                std=0.02592,
            )
        },
        None,
        id="matmul_helpers_39_3",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.90625,
                high=7.875,
                mean=0.04394,
                std=2.196,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=7.906e-05,
                std=0.03604,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.062255859375,
                high=0.06201171875,
                mean=0.00184,
                std=0.03618,
            )
        },
        None,
        id="matmul_helpers_41",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 18432, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=5.625,
                mean=-1.155e-05,
                std=0.9998,
            ),
            T(
                (256, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.0002734,
                std=0.03612,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.0,
                high=8.0,
                mean=-3.356e-08,
                std=4.39,
            )
        },
        None,
        id="matmul_helpers_41_2",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 18432, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=5.625,
                mean=-1.155e-05,
                std=0.9998,
            ),
            T(
                (256, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0004319,
                std=0.03607,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.061279296875,
                high=0.06103515625,
                mean=0.009335,
                std=0.03625,
            )
        },
        None,
        id="matmul_helpers_41_3",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.21875,
                high=5.28125,
                mean=6.483e-06,
                std=0.9999,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=1.909e-05,
                std=0.03606,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.061767578125,
                mean=-0.001049,
                std=0.03478,
            )
        },
        None,
        id="matmul_helpers_39_4",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 10000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.609375,
                mean=0.2124,
                std=0.3265,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=6.085e-05,
                std=0.02553,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0439453125,
                high=0.04296875,
                mean=0.003132,
                std=0.02593,
            )
        },
        None,
        id="matmul_helpers_39_5",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:365 x2
    pytest.param(
        ["tt_transformer.py:365"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=4.09375,
                mean=0.0004469,
                std=0.9976,
            ),
            T(
                (256, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.062255859375,
                high=0.0625,
                mean=0.001133,
                std=0.03586,
            ),
        ),
        {
            "bias": T(
                (1, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-0.000370025634765625, 0.0322265625, 0.04541015625],
            )
        },
        None,
        id="tt_transformer_365",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:379 x2
    pytest.param(
        ["tt_transformer.py:379"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.65625,
                high=7.25,
                mean=-0.01248,
                std=1.416,
            ),
            T(
                (256, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0615234375,
                mean=-0.001461,
                std=0.03484,
            ),
        ),
        {
            "bias": T(
                (1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-0.015625, 0.028076171875],
            )
        },
        None,
        id="tt_transformer_379",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x10
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.28125,
                high=5.5,
                mean=-0.001497,
                std=1.414,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07666015625,
                high=0.07666015625,
                mean=5.561e-05,
                std=0.0441,
            ),
        ),
        {"bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0])},
        None,
        id="matmul_helpers_41_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:174 x2
    pytest.param(
        ["tt_mha.py:174"],
        (
            T(
                (300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.62109375,
                high=0.5390625,
                mean=0.005283,
                std=0.07715,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.000126,
                std=0.03617,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06201171875,
                high=0.0615234375,
                mean=-0.0008153,
                std=0.03612,
            )
        },
        None,
        id="tt_mha_174",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.125,
                high=5.34375,
                mean=0.0004213,
                std=1.416,
            ),
            T(
                (256, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0003591,
                std=0.03599,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=4.0,
                mean=-1.865e-08,
                std=2.39,
            )
        },
        None,
        id="matmul_helpers_39_6",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.125,
                high=5.34375,
                mean=0.0004213,
                std=1.416,
            ),
            T(
                (256, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.0004653,
                std=0.03626,
            ),
        ),
        {
            "bias": T(
                (1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.058349609375,
                high=0.0615234375,
                mean=0.007637,
                std=0.03827,
            )
        },
        None,
        id="matmul_helpers_39_7",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.671875,
                high=2.03125,
                mean=-0.01321,
                std=0.4639,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-4.142e-06,
                std=0.03607,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.061279296875,
                high=0.062255859375,
                mean=0.003592,
                std=0.03605,
            )
        },
        None,
        id="matmul_helpers_39_8",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.25,
                high=4.46875,
                mean=1.89e-05,
                std=0.9999,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-4.189e-05,
                std=0.03612,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06201171875,
                high=0.062255859375,
                mean=-0.0008167,
                std=0.03513,
            )
        },
        None,
        id="matmul_helpers_41_5",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 300, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.578125,
                mean=0.2317,
                std=0.3384,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=6.583e-05,
                std=0.02559,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0439453125,
                high=0.0439453125,
                mean=-0.002136,
                std=0.02628,
            )
        },
        None,
        id="matmul_helpers_41_6",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:89 x2
    pytest.param(
        ["tt_decoder.py:89"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.984375,
                high=4.1875,
                mean=-3.112e-06,
                std=1.0,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=7.783e-05,
                std=0.03609,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0615234375,
                high=0.06201171875,
                mean=-0.002077,
                std=0.0351,
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_decoder_89",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:89 x2
    pytest.param(
        ["tt_decoder.py:89"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.0,
                high=2.484375,
                mean=0.2317,
                std=0.3388,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.000126,
                std=0.0361,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.06201171875,
                mean=-0.0001537,
                std=0.03462,
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_decoder_89_2",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:89 x2
    pytest.param(
        ["tt_decoder.py:89"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.0,
                high=1.0078125,
                mean=0.09415,
                std=0.1412,
            ),
            T(
                (256, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0001393,
                std=0.03583,
            ),
        ),
        {
            "bias": T(
                (1, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.061279296875,
                high=0.02587890625,
                mean=-0.007236,
                std=0.03064,
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_decoder_89_3",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x6
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.4375,
                high=9.25,
                mean=-0.02744,
                std=1.999,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07666015625,
                high=0.07666015625,
                mean=0.0001834,
                std=0.04414,
            ),
        ),
        {"bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0])},
        None,
        id="matmul_helpers_41_7",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:174 x2
    pytest.param(
        ["tt_mha.py:174"],
        (
            T(
                (2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.453125,
                high=1.9921875,
                mean=-0.01886,
                std=0.3503,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.0002767,
                std=0.03609,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.061279296875,
                high=0.0625,
                mean=-4.375e-05,
                std=0.03571,
            )
        },
        None,
        id="tt_mha_174_2",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.71875,
                high=8.3125,
                mean=-0.01249,
                std=1.736,
            ),
            T(
                (256, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0004343,
                std=0.0361,
            ),
        ),
        {
            "bias": T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=4.0,
                mean=-1.865e-08,
                std=2.39,
            )
        },
        None,
        id="matmul_helpers_39_9",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.71875,
                high=8.3125,
                mean=-0.01249,
                std=1.736,
            ),
            T(
                (256, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0004446,
                std=0.036,
            ),
        ),
        {
            "bias": T(
                (1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06201171875,
                high=0.05419921875,
                mean=0.0003402,
                std=0.03702,
            )
        },
        None,
        id="matmul_helpers_39_10",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.9296875,
                high=1.78125,
                mean=0.004213,
                std=0.4628,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-1.322e-05,
                std=0.03615,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06201171875,
                high=0.06201171875,
                mean=-0.001044,
                std=0.03634,
            )
        },
        None,
        id="matmul_helpers_39_11",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.75,
                high=4.5,
                mean=2.206e-06,
                std=0.9999,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.0001048,
                std=0.03609,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06201171875,
                high=0.062255859375,
                mean=0.000732,
                std=0.03687,
            )
        },
        None,
        id="matmul_helpers_41_8",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 2000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.609375,
                mean=0.2334,
                std=0.3386,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=-5.914e-05,
                std=0.0255,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.043701171875,
                mean=-0.002263,
                std=0.02684,
            )
        },
        None,
        id="matmul_helpers_41_9",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:204 x4, models/experimental/vad/quasar/tt/tt_head.py:473 x4
    pytest.param(
        ["tt_decoder.py:204", "tt_head.py:473"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.90625,
                high=4.71875,
                mean=-3.092e-06,
                std=0.9999,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.0002488,
                std=0.03612,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.061767578125,
                high=0.062255859375,
                mean=-8.646e-05,
                std=0.03694,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_decoder_204",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:204 x2
    pytest.param(
        ["tt_decoder.py:204"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.078125,
                mean=0.1064,
                std=0.144,
            ),
            T(
                (256, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0615234375,
                high=0.062255859375,
                mean=-0.001442,
                std=0.03661,
            ),
        ),
        {
            "bias": T(
                (1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-0.06201171875, 0.00927734375],
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_decoder_204_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:380 x4, models/experimental/vad/quasar/tt/tt_head.py:401 x4, models/experimental/vad/quasar/tt/tt_head.py:691 x2
    pytest.param(
        ["tt_head.py:380", "tt_head.py:401", "tt_head.py:691"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.984375,
                high=4.1875,
                mean=-3.112e-06,
                std=1.0,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-7.416e-06,
                std=0.03617,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06201171875,
                high=0.062255859375,
                mean=0.003325,
                std=0.03647,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_head_380",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:380 x2, models/experimental/vad/quasar/tt/tt_head.py:401 x2
    pytest.param(
        ["tt_head.py:380", "tt_head.py:401"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.984375,
                mean=0.3993,
                std=0.5875,
            ),
            T(
                (256, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0008526,
                std=0.03604,
            ),
        ),
        {
            "bias": T(
                (1, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.06103515625,
                high=0.060546875,
                mean=-0.01586,
                std=0.04416,
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_head_380_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:454 x4
    pytest.param(
        ["tt_head.py:454"],
        (
            T(
                (1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.34375,
                high=2.984375,
                mean=1.861e-06,
                std=0.7467,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.0001938,
                std=0.03621,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.060791015625,
                mean=0.001867,
                std=0.03515,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_head_454",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:454 x2
    pytest.param(
        ["tt_head.py:454"],
        (
            T(
                (1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.734375,
                mean=0.3986,
                std=0.5862,
            ),
            T(
                (256, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.062255859375,
                high=0.0625,
                mean=-0.0003534,
                std=0.03623,
            ),
        ),
        {
            "bias": T(
                (1, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-0.025146484375, -0.0123291015625, 0.0257568359375],
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_head_454_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:473 x2
    pytest.param(
        ["tt_head.py:473"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.078125,
                mean=0.1064,
                std=0.144,
            ),
            T(
                (256, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0615234375,
                high=0.062255859375,
                mean=-0.001442,
                std=0.03661,
            ),
        ),
        {
            "bias": T(
                (1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-0.06201171875, 0.00927734375],
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_head_473",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:519 x2, models/experimental/vad/quasar/tt/tt_head.py:714 x2
    pytest.param(
        ["tt_head.py:519", "tt_head.py:714"],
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
            T(
                (2, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.70703125,
                high=0.703125,
                mean=0.007397,
                std=0.4095,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.69921875,
                high=0.69921875,
                mean=0.03238,
                std=0.4112,
            )
        },
        None,
        id="tt_head_519",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x6
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.96875,
                high=6.59375,
                mean=0.06001,
                std=1.518,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07666015625,
                high=0.07666015625,
                mean=9.05e-05,
                std=0.04412,
            ),
        ),
        {"bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0])},
        None,
        id="matmul_helpers_41_10",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:174 x4
    pytest.param(
        ["tt_mha.py:174"],
        (
            T(
                (1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.046875,
                high=1.71875,
                mean=-0.008369,
                std=0.4258,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=9.683e-05,
                std=0.03618,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.062255859375,
                high=0.0625,
                mean=0.0003936,
                std=0.03666,
            )
        },
        None,
        id="tt_mha_174_3",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.53125,
                high=4.1875,
                mean=6.032e-06,
                std=0.9998,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=8.374e-05,
                std=0.03614,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.062255859375,
                high=0.06201171875,
                mean=7.81e-05,
                std=0.0366,
            )
        },
        None,
        id="matmul_helpers_41_11",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x2
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 1800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.6875,
                mean=0.2454,
                std=0.3464,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=2.036e-05,
                std=0.02549,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0439453125,
                high=0.044189453125,
                mean=-0.0003567,
                std=0.02582,
            )
        },
        None,
        id="matmul_helpers_41_12",
    ),
    # models/experimental/vad/quasar/tt/tt_mlp.py:16 x12
    pytest.param(
        ["tt_mlp.py:16"],
        (
            T(
                (1, 100, 20, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.90625,
                high=4.71875,
                mean=-3.092e-06,
                std=0.9999,
            ),
            T(
                (256, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0003052,
                std=0.0361,
            ),
        ),
        {
            "bias": T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0615234375,
                high=0.06103515625,
                mean=-0.0003825,
                std=0.03743,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_mlp_16",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:595 x2
    pytest.param(
        ["tt_head.py:595"],
        (
            T((1, 1800, 2), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            T(
                (2, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.70703125,
                high=0.703125,
                mean=-0.009422,
                std=0.4062,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.69921875,
                high=0.69921875,
                mean=-0.01354,
                std=0.4198,
            )
        },
        None,
        id="tt_head_595",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:599 x2
    pytest.param(
        ["tt_head.py:599"],
        (
            T(
                (101, 1800, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.71875,
                high=1.0,
                mean=-0.1561,
                std=0.2323,
            ),
            T(
                (2, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.70703125,
                high=0.703125,
                mean=-0.009422,
                std=0.4062,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.69921875,
                high=0.69921875,
                mean=-0.01354,
                std=0.4198,
            )
        },
        None,
        id="tt_head_599",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.625,
                high=4.75,
                mean=-0.01356,
                std=1.104,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07666015625,
                high=0.07666015625,
                mean=-0.0001619,
                std=0.04401,
            ),
        ),
        {"bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0])},
        None,
        id="matmul_helpers_39_12",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x4
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 181800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7421875,
                high=3.90625,
                mean=0.5067,
                std=0.8292,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07666015625,
                high=0.07666015625,
                mean=-9.968e-05,
                std=0.04426,
            ),
        ),
        {"bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0])},
        None,
        id="matmul_helpers_41_13",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.375,
                high=4.65625,
                mean=-2.361e-05,
                std=1.0,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-9.886e-05,
                std=0.03603,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.062255859375,
                high=0.062255859375,
                mean=0.0007426,
                std=0.03577,
            )
        },
        None,
        id="matmul_helpers_39_13",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x2
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 1800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.96875,
                mean=0.222,
                std=0.332,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=6.297e-05,
                std=0.02556,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.043701171875,
                high=0.0439453125,
                mean=0.001175,
                std=0.02586,
            )
        },
        None,
        id="matmul_helpers_39_14",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:632 x4, models/experimental/vad/quasar/tt/tt_head.py:645 x4
    pytest.param(
        ["tt_head.py:632", "tt_head.py:645"],
        (
            T(
                (1, 300, 6, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.6875,
                high=4.59375,
                mean=-2.272e-07,
                std=0.9999,
            ),
            T(
                (512, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=1.822e-06,
                std=0.02555,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.043701171875,
                mean=-0.0009109,
                std=0.02554,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_head_632",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:632 x2
    pytest.param(
        ["tt_head.py:632"],
        (
            T(
                (1, 300, 6, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.25,
                mean=0.0927,
                std=0.138,
            ),
            T(
                (512, 12),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=-0.0002465,
                std=0.0258,
            ),
        ),
        {
            "bias": T(
                (1, 12),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.03857421875,
                high=0.0380859375,
                mean=0.001294,
                std=0.02439,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_head_632_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:645 x2
    pytest.param(
        ["tt_head.py:645"],
        (
            T(
                (1, 300, 6, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.5625,
                mean=0.3998,
                std=0.5811,
            ),
            T(
                (512, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0439453125,
                high=0.044189453125,
                mean=-0.001497,
                std=0.02451,
            ),
        ),
        {
            "bias": T(
                (1, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[-0.041748046875]
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_head_645",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:681 x2
    pytest.param(
        ["tt_head.py:681"],
        (
            T((1, 1, 2), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            T(
                (2, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.703125,
                high=0.703125,
                mean=0.02558,
                std=0.4052,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6953125,
                high=0.69140625,
                mean=0.0003427,
                std=0.3991,
            )
        },
        None,
        id="tt_head_681",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:691 x2
    pytest.param(
        ["tt_head.py:691"],
        (
            T(
                (1, 300, 3072),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.6875,
                high=4.59375,
                mean=-2.272e-07,
                std=0.9999,
            ),
            T(
                (3072, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.01806640625,
                high=0.01806640625,
                mean=2.11e-05,
                std=0.01042,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.01806640625,
                high=0.017822265625,
                mean=-0.0003675,
                std=0.01016,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_head_691",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x4
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.703125,
                high=2.671875,
                mean=-0.0209,
                std=1.031,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07666015625,
                high=0.07666015625,
                mean=-3.276e-05,
                std=0.04417,
            ),
        ),
        {"bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0])},
        None,
        id="matmul_helpers_39_15",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:174 x4
    pytest.param(
        ["tt_mha.py:174"],
        (
            T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.66015625,
                high=0.67578125,
                mean=-0.04004,
                std=0.2498,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=8.984e-05,
                std=0.03621,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0001533,
                std=0.03673,
            )
        },
        None,
        id="tt_mha_174_4",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x4
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.734375,
                high=2.671875,
                mean=-0.0003057,
                std=1.002,
            ),
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-1.322e-06,
                std=0.03608,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=-0.001846,
                std=0.0354,
            )
        },
        None,
        id="matmul_helpers_39_16",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:39 x4
    pytest.param(
        ["matmul_helpers.py:39"],
        (
            T(
                (1, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.984375,
                mean=0.2431,
                std=0.3539,
            ),
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=-4.973e-06,
                std=0.02547,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.042236328125,
                high=0.044189453125,
                mean=-0.001024,
                std=0.02504,
            )
        },
        None,
        id="matmul_helpers_39_17",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:729 x2
    pytest.param(
        ["tt_head.py:729"],
        (
            T((1, 1, 2), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            T(
                (2, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.703125,
                high=0.70703125,
                mean=0.02209,
                std=0.4113,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6796875,
                high=0.69921875,
                mean=-0.001554,
                std=0.3949,
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_head_729",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:771 x2
    pytest.param(
        ["tt_head.py:771"],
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
            T(
                (2, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.703125,
                high=0.70703125,
                mean=0.02209,
                std=0.4113,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6796875,
                high=0.69921875,
                mean=-0.001554,
                std=0.3949,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_head_771",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x4
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.2265625,
                high=3.703125,
                mean=0.5424,
                std=0.8128,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07666015625,
                high=0.07666015625,
                mean=-0.0001416,
                std=0.04412,
            ),
        ),
        {"bias": T((256,), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0])},
        None,
        id="matmul_helpers_41_14",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:820 x2
    pytest.param(
        ["tt_head.py:820"],
        (
            T(
                (1, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.015625,
                high=2.78125,
                mean=-6.199e-06,
                std=1.001,
            ),
            T(
                (512, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=5.109e-05,
                std=0.02549,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0439453125,
                high=0.044189453125,
                mean=-0.001164,
                std=0.02581,
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_head_820",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:820 x2
    pytest.param(
        ["tt_head.py:820"],
        (
            T(
                (1, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.0,
                high=1.3984375,
                mean=0.252,
                std=0.3557,
            ),
            T(
                (512, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=5.527e-05,
                std=0.02552,
            ),
        ),
        {
            "bias": T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0439453125,
                high=0.043701171875,
                mean=-0.0001624,
                std=0.02525,
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_head_820_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:820 x2
    pytest.param(
        ["tt_head.py:820"],
        (
            T(
                (1, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.0,
                high=0.8359375,
                mean=0.0996,
                std=0.1457,
            ),
            T(
                (512, 36),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.044189453125,
                high=0.044189453125,
                mean=0.0003435,
                std=0.0255,
            ),
        ),
        {
            "bias": T(
                (1, 36),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.042724609375,
                high=0.043212890625,
                mean=0.008558,
                std=0.02701,
            ),
            "memory_config": ttnn.L1_MEMORY_CONFIG,
        },
        None,
        id="tt_head_820_3",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:41 x1
    pytest.param(
        ["matmul_helpers.py:41"],
        (
            T(
                (1, 1, 20000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.625,
                high=7.4375,
                mean=0.0007035,
                std=1.212,
            ),
            T(
                (256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.0625,
                mean=0.0002355,
                std=0.0361,
            ),
        ),
        {
            "bias": T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.0625,
                high=0.061767578125,
                mean=-0.003272,
                std=0.03602,
            )
        },
        None,
        id="matmul_helpers_41_15",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_linear(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "linear" in HOST_OPS or all(f"linear@{site}" in HOST_OPS for site in sites):
        pytest.skip("linear or all its call sites are in VAD_HOST_OPS")
    check_call("linear", device, args, kwargs, device_error)
