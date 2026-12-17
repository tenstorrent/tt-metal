# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_layout`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_to_layout.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:236 x1
    pytest.param(
        ["tt_head.py:236"],
        (
            T(
                (1, 256, 100, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.009546,
                std=1.001,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="tt_head_236",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:201 x3
    pytest.param(
        ["tt_vad.py:201"],
        (
            T(
                (1, 1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.765625,
                high=4.40625,
                mean=-0.05426,
                std=1.382,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="tt_vad_201",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:170 x2
    pytest.param(
        ["tt_point_sampling.py:170"],
        (
            T(
                (6, 1, 400, 200),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2981888.0,
                high=2473984.0,
                mean=-269300.0,
                std=663700.0,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_point_sampling_170",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:170 x2
    pytest.param(
        ["tt_point_sampling.py:170"],
        (
            T((6, 1, 400, 100), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_point_sampling_170_2",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:222 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:222"],
        (
            T(
                (6, 1, 10000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0],
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_222",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:256 x2
    pytest.param(
        ["tt_vad.py:256"],
        (
            T(
                (1, 6, 256, 12, 20),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.34375,
                high=6.0,
                mean=-0.07183,
                std=1.689,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_vad_256",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:235 x2
    pytest.param(
        ["tt_transformer.py:235"],
        (
            T(
                (10000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=4.78125,
                mean=0.0003394,
                std=1.0,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_transformer_235",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:306 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:306"],
        (
            T(
                (1, 1, 6, 10000),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=3071,
                unique=False,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_306",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:308 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:308"],
        (
            T(
                (1, 1, 6, 3072),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=9999,
                unique=False,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_308",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:34 x4
    pytest.param(
        ["tt_sca_rebatch_plan.py:34"],
        (
            T(
                (1, 1, 6, 3072),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=9999,
                unique=False,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_34",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:320 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:320"],
        (
            T(
                (6, 1, 10000, 4, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=-2.8,
                std=6.723,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_320",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:34 x4
    pytest.param(
        ["tt_sca_rebatch_plan.py:34"],
        (
            T(
                (1, 1, 1, 10000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=18431,
                unique=False,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_34_2",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:353 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:353"],
        (
            T((1, 6), ttnn.DataType.UINT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[954, 1439, 3040]),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_353",
    ),
    # models/experimental/vad/quasar/tt/tt_deformable_attention.py:89 x4, models/experimental/vad/quasar/tt/tt_temporal_self_attention.py:93 x2
    pytest.param(
        ["tt_deformable_attention.py:89", "tt_temporal_self_attention.py:93"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_deformable_attention_89",
    ),
    # models/experimental/vad/quasar/tt/tt_temporal_self_attention.py:113 x2
    pytest.param(
        ["tt_temporal_self_attention.py:113"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_temporal_self_attention_113",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:44 x2
    pytest.param(
        ["tt_utils.py:44"],
        (
            T(
                (1, 10000, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.625,
                high=7.03125,
                mean=-0.05744,
                std=2.569,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_44",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:50 x2
    pytest.param(
        ["tt_utils.py:50"],
        (
            T(
                (1, 10000, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00151824951171875,
                high=0.97265625,
                mean=0.25,
                std=0.1661,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_50",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:73 x2
    pytest.param(
        ["tt_utils.py:73"],
        (
            T(
                (1, 20000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=3.6875,
                mean=-0.08385,
                std=0.8255,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_73",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:74 x2
    pytest.param(
        ["tt_utils.py:74"],
        (
            T(
                (1, 10000, 2, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.004999999888241291,
                high=0.9950000047683716,
                mean=0.5,
                std=0.2887,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_utils_74",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:110 x4, models/experimental/vad/quasar/tt/tt_temporal_self_attention.py:132 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:110", "tt_temporal_self_attention.py:132"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.5,
                high=4.84375,
                mean=-0.1614,
                std=1.208,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_110",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:76 x2, models/experimental/vad/quasar/tt/tt_utils.py:73 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:76", "tt_utils.py:73"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=5.625,
                mean=-4.56e-07,
                std=0.9998,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_spatial_cross_attention_76",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:202 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:202"],
        (
            T(
                (6, 240, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.90625,
                high=7.875,
                mean=0.04394,
                std=2.196,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_202",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:208 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:208"],
        (
            T(
                (6, 3072, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=5.625,
                mean=-1.155e-05,
                std=0.9998,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_208",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:44 x2
    pytest.param(
        ["tt_utils.py:44"],
        (
            T(
                (6, 3072, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=0.01528,
                std=4.428,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_44_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:50 x2
    pytest.param(
        ["tt_utils.py:50"],
        (
            T(
                (6, 3072, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.69921875,
                mean=0.125,
                std=0.06498,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_50_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:73 x2
    pytest.param(
        ["tt_utils.py:73"],
        (
            T(
                (6, 240, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.71875,
                high=4.75,
                mean=0.07297,
                std=1.329,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_73_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:74 x2
    pytest.param(
        ["tt_utils.py:74"],
        (
            T(
                (6, 3072, 4, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=0.2365,
                std=3.946,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_utils_74_2",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:358 x2
    pytest.param(
        ["tt_transformer.py:358"],
        (
            T(
                (300, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=4.5,
                mean=-0.0007483,
                std=0.9975,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="tt_transformer_358",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:362 x2
    pytest.param(
        ["tt_transformer.py:362"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=4.09375,
                mean=0.0004469,
                std=0.9976,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_transformer_362",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:370 x2
    pytest.param(
        ["tt_transformer.py:370"],
        (
            T(
                (2000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.8125,
                high=7.25,
                mean=-0.01371,
                std=1.41,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="tt_transformer_370",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:376 x2
    pytest.param(
        ["tt_transformer.py:376"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.65625,
                high=7.25,
                mean=-0.01248,
                std=1.416,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_transformer_376",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:72 x2
    pytest.param(
        ["tt_decoder.py:72"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_decoder_72",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:130 x2, models/experimental/vad/quasar/tt/tt_mha.py:177 x2, models/experimental/vad/quasar/tt/tt_mha.py:81 x2, models/experimental/vad/quasar/tt/tt_mha.py:87 x2
    pytest.param(
        ["tt_mha.py:130", "tt_mha.py:177", "tt_mha.py:81", "tt_mha.py:87"],
        (
            T(
                (300, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=4.5,
                mean=-0.001943,
                std=0.9973,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_mha_81",
    ),
    # models/experimental/vad/quasar/tt/tt_deformable_attention.py:95 x2
    pytest.param(
        ["tt_deformable_attention.py:95"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_deformable_attention_95",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:44 x2
    pytest.param(
        ["tt_utils.py:44"],
        (
            T(
                (1, 300, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.78125,
                high=6.96875,
                mean=-0.007251,
                std=2.504,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_44_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:50 x2
    pytest.param(
        ["tt_utils.py:50"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0059814453125,
                high=0.94921875,
                mean=0.25,
                std=0.16,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_50_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:74 x2
    pytest.param(
        ["tt_utils.py:74"],
        (
            T(
                (1, 300, 1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_utils_74_3",
    ),
    # models/experimental/vad/quasar/tt/tt_deformable_attention.py:115 x2
    pytest.param(
        ["tt_deformable_attention.py:115"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.671875,
                high=2.03125,
                mean=-0.01321,
                std=0.4639,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_deformable_attention_115",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:109 x2
    pytest.param(
        ["tt_utils.py:109"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_utils_109",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:109 x2
    pytest.param(
        ["tt_utils.py:109"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.2236328125,
                high=0.84765625,
                mean=0.516,
                std=0.1294,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_utils_109_2",
    ),
    # models/experimental/vad/quasar/tt/tt_decoder.py:188 x2
    pytest.param(
        ["tt_decoder.py:188"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_decoder_188",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:130 x2, models/experimental/vad/quasar/tt/tt_mha.py:177 x2, models/experimental/vad/quasar/tt/tt_mha.py:81 x2, models/experimental/vad/quasar/tt/tt_mha.py:87 x2
    pytest.param(
        ["tt_mha.py:130", "tt_mha.py:177", "tt_mha.py:81", "tt_mha.py:87"],
        (
            T(
                (2000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.8125,
                high=6.75,
                mean=-0.01494,
                std=1.404,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_mha_81_2",
    ),
    # models/experimental/vad/quasar/tt/tt_deformable_attention.py:95 x2
    pytest.param(
        ["tt_deformable_attention.py:95"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_deformable_attention_95_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:44 x2
    pytest.param(
        ["tt_utils.py:44"],
        (
            T(
                (1, 2000, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.625,
                high=7.46875,
                mean=-0.01748,
                std=2.608,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_44_4",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:50 x2
    pytest.param(
        ["tt_utils.py:50"],
        (
            T(
                (1, 2000, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0010833740234375,
                high=0.984375,
                mean=0.25,
                std=0.1863,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_50_4",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:74 x2
    pytest.param(
        ["tt_utils.py:74"],
        (
            T(
                (1, 2000, 1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_utils_74_4",
    ),
    # models/experimental/vad/quasar/tt/tt_deformable_attention.py:115 x2
    pytest.param(
        ["tt_deformable_attention.py:115"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.9296875,
                high=1.78125,
                mean=0.004213,
                std=0.4628,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_deformable_attention_115_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:109 x4
    pytest.param(
        ["tt_utils.py:109"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_utils_109_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:109 x2
    pytest.param(
        ["tt_utils.py:109"],
        (
            T(
                (1, 300, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.84765625,
                mean=0.5052,
                std=0.1331,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_utils_109_4",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:122 x2
    pytest.param(
        ["tt_utils.py:122"],
        (
            T(
                (1, 100, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.4762,
                std=0.271,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="tt_utils_122",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:925 x2
    pytest.param(
        ["tt_head.py:925"],
        (
            T(
                (1, 100, 20, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.5045,
                std=0.1725,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_head_925",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:926 x2
    pytest.param(
        ["tt_head.py:926"],
        (
            T(
                (1, 100, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-1.09375,
                high=0.49609375,
                mean=-0.272,
                std=0.2997,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_head_926",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:750 x2, models/experimental/vad/quasar/tt/tt_head.py:933 x2
    pytest.param(
        ["tt_head.py:750", "tt_head.py:933"],
        (
            T(
                (1, 100, 20),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.26171875,
                high=1.25,
                mean=0.7351,
                std=0.1653,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_head_750",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:980 x2
    pytest.param(
        ["tt_head.py:980"],
        (
            T(
                (1, 1800, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5107,
                std=0.1343,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_head_980",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:989 x2
    pytest.param(
        ["tt_head.py:989"],
        (
            T(
                (1, 1800, 100, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.09814453125,
                high=0.8046875,
                mean=0.3432,
                std=0.1567,
            ),
        ),
        {"layout": ttnn.Layout.TILE, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_989",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:990 x2
    pytest.param(
        ["tt_head.py:990"],
        (
            T(
                (1, 1800, 1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5107,
                std=0.1343,
            ),
        ),
        {"layout": ttnn.Layout.TILE, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_990",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1027 x2
    pytest.param(
        ["tt_head.py:1027"],
        (
            T((1800, 100), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0, 2.0]),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_head_1027",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1028 x2
    pytest.param(
        ["tt_head.py:1028"],
        (
            T((1800, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_head_1028",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:162 x2
    pytest.param(
        ["tt_mha.py:162"],
        (
            T(
                (1, 181800),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            ttnn.Layout.TILE,
        ),
        {},
        "Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 23386112 B which is beyond max L1 size of 1572864 B",
        id="tt_mha_162",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1041 x2
    pytest.param(
        ["tt_head.py:1041"],
        (
            T(
                (1, 300, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.296875,
                high=1.4296875,
                mean=0.1123,
                std=0.4455,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_head_1041",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1043 x2
    pytest.param(
        ["tt_head.py:1043"],
        (
            T(
                (1, 300, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.21484375,
                high=0.80859375,
                mean=0.5271,
                std=0.1065,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="tt_head_1043",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:713 x2
    pytest.param(
        ["tt_head.py:713"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_head_713",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:162 x2
    pytest.param(
        ["tt_mha.py:162"],
        (
            T((1, 300), ttnn.DataType.FLOAT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_mha_162_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1041 x2
    pytest.param(
        ["tt_head.py:1041"],
        (
            T(
                (1, 100, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.09375,
                high=0.49609375,
                mean=-0.272,
                std=0.2997,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_head_1041_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1043 x2
    pytest.param(
        ["tt_head.py:1043"],
        (
            T(
                (1, 100, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.25,
                high=0.62109375,
                mean=0.4338,
                std=0.07246,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="tt_head_1043_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:770 x2
    pytest.param(
        ["tt_head.py:770"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_head_770",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:162 x2
    pytest.param(
        ["tt_mha.py:162"],
        (
            T((1, 100), ttnn.DataType.FLOAT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_mha_162_3",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:208 x1, models/experimental/vad/quasar/tt/tt_vad.py:271 x2
    pytest.param(
        ["tt_transformer.py:208", "tt_vad.py:271"],
        (
            T(
                (10000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.28125,
                high=5.03125,
                mean=2.682e-06,
                std=0.9999,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_transformer_208",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:22 x2, models/experimental/vad/quasar/tt/tt_nms_free_coder.py:39 x2
    pytest.param(
        ["tt_nms_free_coder.py:22", "tt_nms_free_coder.py:39"],
        (
            T(
                (1, 1, 300, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.296875,
                high=1.4296875,
                mean=0.1123,
                std=0.4455,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_22",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:42 x4
    pytest.param(
        ["tt_nms_free_coder.py:42"],
        (
            T((1, 100), ttnn.DataType.UINT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, low=2, high=290, unique=False),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_nms_free_coder_42",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:43 x2
    pytest.param(
        ["tt_nms_free_coder.py:43"],
        (
            T(
                (100, 10),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=290,
                unique=False,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_43",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:39 x2
    pytest.param(
        ["tt_nms_free_coder.py:39"],
        (
            T(
                (1, 300, 72),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.322265625,
                high=0.263671875,
                mean=-0.01207,
                std=0.08393,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_39",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:43 x2
    pytest.param(
        ["tt_nms_free_coder.py:43"],
        (
            T(
                (100, 72),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=290,
                unique=False,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_43_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:22 x2
    pytest.param(
        ["tt_nms_free_coder.py:22"],
        (
            T(
                (1, 1, 100, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.09375,
                high=0.49609375,
                mean=-0.272,
                std=0.2997,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_22_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:39 x2
    pytest.param(
        ["tt_nms_free_coder.py:39"],
        (
            T(
                (1, 1, 100, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.234375,
                high=0.79296875,
                mean=0.4746,
                std=0.1224,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_39_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:42 x4
    pytest.param(
        ["tt_nms_free_coder.py:42"],
        (
            T((1, 50), ttnn.DataType.UINT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, low=0, high=99, unique=False),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_nms_free_coder_42_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:43 x2
    pytest.param(
        ["tt_nms_free_coder.py:43"],
        (
            T(
                (50, 4),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=99,
                unique=False,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_43_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:39 x2
    pytest.param(
        ["tt_nms_free_coder.py:39"],
        (
            T(
                (1, 100, 40),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.5045,
                std=0.1725,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_39_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:43 x2
    pytest.param(
        ["tt_nms_free_coder.py:43"],
        (
            T(
                (50, 40),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=99,
                unique=False,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_43_4",
    ),
    # models/experimental/vad/quasar/tt/tt_temporal_self_attention.py:103 x1
    pytest.param(
        ["tt_temporal_self_attention.py:103"],
        (
            T(
                (2, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.625,
                high=7.4375,
                mean=0.0007035,
                std=1.212,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_temporal_self_attention_103",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_layout(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "to_layout" in HOST_OPS or all(f"to_layout@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_layout or all its call sites are in VAD_HOST_OPS")
    check_call("to_layout", device, args, kwargs, device_error)
