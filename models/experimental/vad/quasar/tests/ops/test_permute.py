# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``permute`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_permute.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_mha.py:50 x6
    pytest.param(
        ["tt_mha.py:50"],
        (
            T(
                (256, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.07666015625,
                high=0.07666015625,
                mean=0.0003016,
                std=0.04419,
            ),
            (
                1,
                0,
            ),
        ),
        {},
        None,
        id="tt_mha_50",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:65 x1
    pytest.param(
        ["tt_head.py:65"],
        (
            T(
                (100, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.009546,
                std=1.001,
            ),
            (
                2,
                0,
                1,
            ),
        ),
        {},
        None,
        id="tt_head_65",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:185 x3
    pytest.param(
        ["tt_vad.py:185"],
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
            (
                0,
                2,
                3,
                1,
            ),
        ),
        {},
        None,
        id="tt_vad_185",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:204 x3
    pytest.param(
        ["tt_vad.py:204"],
        (
            T(
                (6, 12, 20, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.765625,
                high=4.40625,
                mean=-0.05426,
                std=1.382,
            ),
            (
                0,
                3,
                1,
                2,
            ),
        ),
        {},
        None,
        id="tt_vad_204",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:237 x2
    pytest.param(
        ["tt_transformer.py:237"],
        (
            T(
                (1, 256, 10000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.009546,
                std=1.001,
            ),
            (
                2,
                0,
                1,
            ),
        ),
        {},
        None,
        id="tt_transformer_237",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:269 x2
    pytest.param(
        ["tt_transformer.py:269"],
        (
            T(
                (1, 6, 256, 240),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.34375,
                high=6.0,
                mean=-0.07183,
                std=1.689,
            ),
            (
                1,
                0,
                3,
                2,
            ),
        ),
        {},
        None,
        id="tt_transformer_269",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:284 x2
    pytest.param(
        ["tt_transformer.py:284"],
        (
            T(
                (6, 1, 240, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.90625,
                high=7.875,
                mean=0.04394,
                std=2.196,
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
        id="tt_transformer_284",
    ),
    # models/experimental/vad/quasar/tt/tt_deformable_attention.py:84 x4, models/experimental/vad/quasar/tt/tt_encoder.py:172 x2, models/experimental/vad/quasar/tt/tt_encoder.py:179 x1
    pytest.param(
        ["tt_deformable_attention.py:84", "tt_encoder.py:172", "tt_encoder.py:179"],
        (
            T(
                (10000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.5,
                high=8.5625,
                mean=3.079e-05,
                std=1.416,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_deformable_attention_84",
    ),
    # models/experimental/vad/quasar/tt/tt_encoder.py:173 x2
    pytest.param(
        ["tt_encoder.py:173"],
        (
            T(
                (10000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.009546,
                std=1.001,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_encoder_173",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:85 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:85"],
        (
            T(
                (6, 240, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.90625,
                high=7.875,
                mean=0.04394,
                std=2.196,
            ),
            (
                2,
                0,
                1,
                3,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_85",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:385 x2
    pytest.param(
        ["tt_transformer.py:385"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=4.5,
                mean=-0.001943,
                std=0.9973,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_transformer_385",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:116 x2, models/experimental/vad/quasar/tt/tt_deformable_attention.py:118 x2, models/experimental/vad/quasar/tt/tt_head.py:506 x2, models/experimental/vad/quasar/tt/tt_head.py:720 x2, models/experimental/vad/quasar/tt/tt_head.py:721 x2, models/experimental/vad/quasar/tt/tt_head.py:723 x2, models/experimental/vad/quasar/tt/tt_transformer.py:386 x2
    pytest.param(
        [
            "tt_decoder.py:116",
            "tt_deformable_attention.py:118",
            "tt_head.py:506",
            "tt_head.py:720",
            "tt_head.py:721",
            "tt_head.py:723",
            "tt_transformer.py:386",
        ],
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
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_decoder_116",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:387 x2
    pytest.param(
        ["tt_transformer.py:387"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.8125,
                high=6.75,
                mean=-0.01494,
                std=1.404,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_transformer_387",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:226 x2, models/experimental/vad/quasar/tt/tt_deformable_attention.py:118 x2, models/experimental/vad/quasar/tt/tt_transformer.py:388 x2
    pytest.param(
        ["tt_decoder.py:226", "tt_deformable_attention.py:118", "tt_transformer.py:388"],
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
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_decoder_226",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:211 x1, models/experimental/vad/quasar/tt/tt_transformer.py:389 x2
    pytest.param(
        ["tt_transformer.py:211", "tt_transformer.py:389"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.28125,
                high=5.03125,
                mean=2.682e-06,
                std=0.9999,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_transformer_211",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:121 x12, models/experimental/vad/quasar/tt/tt_mha.py:122 x12, models/experimental/vad/quasar/tt/tt_mha.py:123 x12
    pytest.param(
        ["tt_mha.py:121", "tt_mha.py:122", "tt_mha.py:123"],
        (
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
            (
                1,
                0,
            ),
        ),
        {},
        None,
        id="tt_mha_121",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:134 x2, models/experimental/vad/quasar/tt/tt_mha.py:137 x4, models/experimental/vad/quasar/tt/tt_mha.py:140 x4
    pytest.param(
        ["tt_mha.py:134", "tt_mha.py:137", "tt_mha.py:140"],
        (
            T(
                (300, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.25,
                high=4.25,
                mean=0.006766,
                std=0.9961,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_134",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:146 x4
    pytest.param(
        ["tt_mha.py:146"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=4.28125,
                mean=0.0003881,
                std=1.002,
            ),
            (
                0,
                2,
                1,
            ),
        ),
        {},
        None,
        id="tt_mha_146",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:171 x2
    pytest.param(
        ["tt_mha.py:171"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.62109375,
                high=0.5390625,
                mean=0.005283,
                std=0.07715,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_171",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:81 x2, models/experimental/vad/quasar/tt/tt_deformable_attention.py:83 x2
    pytest.param(
        ["tt_decoder.py:81", "tt_deformable_attention.py:83"],
        (
            T(
                (300, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.125,
                high=5.34375,
                mean=0.0004213,
                std=1.416,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_decoder_81",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:134 x2, models/experimental/vad/quasar/tt/tt_mha.py:137 x2, models/experimental/vad/quasar/tt/tt_mha.py:140 x2
    pytest.param(
        ["tt_mha.py:134", "tt_mha.py:137", "tt_mha.py:140"],
        (
            T(
                (2000, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.625,
                high=7.1875,
                mean=-0.008545,
                std=1.399,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_134_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:146 x2
    pytest.param(
        ["tt_mha.py:146"],
        (
            T(
                (8, 2000, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.6875,
                high=6.8125,
                mean=-0.01961,
                std=1.416,
            ),
            (
                0,
                2,
                1,
            ),
        ),
        {},
        None,
        id="tt_mha_146_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:171 x2
    pytest.param(
        ["tt_mha.py:171"],
        (
            T(
                (8, 2000, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.453125,
                high=1.9921875,
                mean=-0.01886,
                std=0.3503,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_171_2",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:197 x2, models/experimental/vad/quasar/tt/tt_deformable_attention.py:83 x2
    pytest.param(
        ["tt_decoder.py:197", "tt_deformable_attention.py:83"],
        (
            T(
                (2000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.71875,
                high=8.3125,
                mean=-0.01249,
                std=1.736,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_decoder_197",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:359 x2
    pytest.param(
        ["tt_head.py:359"],
        (
            T(
                (1, 300, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.984375,
                high=4.1875,
                mean=-3.112e-06,
                std=1.0,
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
        id="tt_head_359",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:366 x2
    pytest.param(
        ["tt_head.py:366"],
        (
            T(
                (1, 2000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.90625,
                high=4.71875,
                mean=-3.092e-06,
                std=0.9999,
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
        id="tt_head_366",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:527 x2
    pytest.param(
        ["tt_head.py:527"],
        (
            T(
                (1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.6171875,
                high=1.6953125,
                mean=0.03966,
                std=0.5136,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_527",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:134 x2, models/experimental/vad/quasar/tt/tt_mha.py:137 x2, models/experimental/vad/quasar/tt/tt_mha.py:140 x2
    pytest.param(
        ["tt_mha.py:134", "tt_mha.py:137", "tt_mha.py:140"],
        (
            T(
                (1800, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=4.25,
                mean=-0.05067,
                std=1.071,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_134_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:146 x2
    pytest.param(
        ["tt_mha.py:146"],
        (
            T(
                (8, 1800, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.25,
                high=5.375,
                mean=0.01316,
                std=1.075,
            ),
            (
                0,
                2,
                1,
            ),
        ),
        {},
        None,
        id="tt_mha_146_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:171 x2
    pytest.param(
        ["tt_mha.py:171"],
        (
            T(
                (8, 1800, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.046875,
                high=1.71875,
                mean=-0.008369,
                std=0.4258,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_171_3",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:585 x2
    pytest.param(
        ["tt_head.py:585"],
        (
            T(
                (1800, 101, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.359375,
                mean=0.5204,
                std=0.6603,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_585",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:586 x2, models/experimental/vad/quasar/tt/tt_head.py:619 x2
    pytest.param(
        ["tt_head.py:586", "tt_head.py:619"],
        (
            T(
                (1800, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.6875,
                high=4.1875,
                mean=-5.712e-06,
                std=0.9999,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_586",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:598 x2
    pytest.param(
        ["tt_head.py:598"],
        (
            T(
                (1800, 101, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.71875,
                high=1.0,
                mean=-0.1561,
                std=0.2323,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_598",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:134 x2
    pytest.param(
        ["tt_mha.py:134"],
        (
            T(
                (1, 14400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.40625,
                high=3.28125,
                mean=-0.009474,
                std=0.7735,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_134_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:137 x2, models/experimental/vad/quasar/tt/tt_mha.py:140 x2
    pytest.param(
        ["tt_mha.py:137", "tt_mha.py:140"],
        (
            T(
                (101, 14400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.96875,
                high=3.046875,
                mean=-0.05864,
                std=0.7288,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_137",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:146 x2
    pytest.param(
        ["tt_mha.py:146"],
        (
            T(
                (14400, 101, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.96875,
                high=3.046875,
                mean=-0.05864,
                std=0.7288,
            ),
            (
                0,
                2,
                1,
            ),
        ),
        {},
        None,
        id="tt_mha_146_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:171 x2
    pytest.param(
        ["tt_mha.py:171"],
        (
            T(
                (14400, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.921875,
                high=1.3515625,
                mean=-0.00136,
                std=0.3595,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_171_4",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:719 x2, models/experimental/vad/quasar/tt/tt_head.py:722 x2, models/experimental/vad/quasar/tt/tt_head.py:809 x2, models/experimental/vad/quasar/tt/tt_head.py:810 x2
    pytest.param(
        ["tt_head.py:719", "tt_head.py:722", "tt_head.py:809", "tt_head.py:810"],
        (
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.59375,
                high=2.59375,
                mean=-0.0212,
                std=0.9867,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_719",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:134 x4
    pytest.param(
        ["tt_mha.py:134"],
        (
            T(
                (1, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.21875,
                high=2.15625,
                mean=0.04526,
                std=0.7107,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_134_5",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:171 x4
    pytest.param(
        ["tt_mha.py:171"],
        (
            T(
                (8, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.66015625,
                high=0.67578125,
                mean=-0.04004,
                std=0.2498,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_171_5",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:779 x2, models/experimental/vad/quasar/tt/tt_head.py:780 x2, models/experimental/vad/quasar/tt/tt_head.py:782 x2
    pytest.param(
        ["tt_head.py:779", "tt_head.py:780", "tt_head.py:782"],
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
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_779",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:781 x2
    pytest.param(
        ["tt_head.py:781"],
        (
            T(
                (1, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-0.6796875,
                high=0.69921875,
                mean=-0.001554,
                std=0.3949,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_781",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:137 x2, models/experimental/vad/quasar/tt/tt_mha.py:140 x2
    pytest.param(
        ["tt_mha.py:137", "tt_mha.py:140"],
        (
            T(
                (100, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.046875,
                high=2.34375,
                mean=-0.0006279,
                std=0.6299,
            ),
            (
                1,
                0,
                2,
            ),
        ),
        {},
        None,
        id="tt_mha_137_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:146 x2
    pytest.param(
        ["tt_mha.py:146"],
        (
            T(
                (8, 100, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.046875,
                high=2.34375,
                mean=-0.0006279,
                std=0.6299,
            ),
            (
                0,
                2,
                1,
            ),
        ),
        {},
        None,
        id="tt_mha_146_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_permute(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "permute" in HOST_OPS or all(f"permute@{site}" in HOST_OPS for site in sites):
        pytest.skip("permute or all its call sites are in VAD_HOST_OPS")
    check_call("permute", device, args, kwargs, device_error)
