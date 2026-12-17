# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``reshape`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_reshape.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_vad.py:188 x3
    pytest.param(
        ["tt_vad.py:188"],
        (
            T(
                (6, 384, 640, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.03125,
                mean=-0.0001643,
                std=0.9997,
            ),
            (
                1,
                1,
                1474560,
                3,
            ),
        ),
        {},
        None,
        id="tt_vad_188",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x3
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 1474560, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.03125,
                mean=-0.0001643,
                std=0.9997,
            ),
            (
                1,
                1,
                1474560,
                3,
            ),
        ),
        {},
        None,
        id="common_354",
    ),
    # models/experimental/vad/quasar/tt/tt_backbone.py:98 x6
    pytest.param(
        ["tt_backbone.py:98"],
        (
            T(
                (3, 96, 160, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.298828125,
                mean=0.05599,
                std=0.08299,
            ),
            (
                1,
                1,
                -1,
                64,
            ),
        ),
        {},
        None,
        id="tt_backbone_98",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x6
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 92160, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.298828125,
                mean=0.05599,
                std=0.08299,
            ),
            (
                1,
                1,
                92160,
                64,
            ),
        ),
        {},
        None,
        id="common_354_2",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x12
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 92160, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.72265625,
                mean=0.09516,
                std=0.1566,
            ),
            (
                1,
                1,
                92160,
                64,
            ),
        ),
        {},
        None,
        id="common_354_3",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x9
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 92160, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.65625,
                mean=0.07503,
                std=0.1202,
            ),
            (
                1,
                1,
                92160,
                256,
            ),
        ),
        {},
        None,
        id="common_354_4",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x3
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 92160, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.21875,
                mean=0.146,
                std=0.212,
            ),
            (
                1,
                1,
                92160,
                128,
            ),
        ),
        {},
        None,
        id="common_354_5",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x9
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 23040, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.3984375,
                mean=0.15,
                std=0.2636,
            ),
            (
                1,
                1,
                23040,
                128,
            ),
        ),
        {},
        None,
        id="common_354_6",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x9
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 23040, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.234375,
                mean=0.1139,
                std=0.1739,
            ),
            (
                1,
                1,
                23040,
                512,
            ),
        ),
        {},
        None,
        id="common_354_7",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x3
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 23040, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.3828125,
                mean=0.2266,
                std=0.309,
            ),
            (
                1,
                1,
                23040,
                256,
            ),
        ),
        {},
        None,
        id="common_354_8",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x9
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 5760, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.734375,
                mean=0.2127,
                std=0.328,
            ),
            (
                1,
                1,
                5760,
                256,
            ),
        ),
        {},
        None,
        id="common_354_9",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x9
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 5760, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.9296875,
                mean=0.1256,
                std=0.1964,
            ),
            (
                1,
                1,
                5760,
                1024,
            ),
        ),
        {},
        None,
        id="common_354_10",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x3
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 1440, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.6328125,
                mean=0.1585,
                std=0.205,
            ),
            (
                1,
                1,
                1440,
                2048,
            ),
        ),
        {},
        None,
        id="common_354_11",
    ),
    # models/experimental/vad/quasar/tt/common.py:354 x3
    pytest.param(
        ["common.py:354"],
        (
            T(
                (1, 1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.1875,
                high=2.578125,
                mean=-0.005054,
                std=1.075,
            ),
            (
                1,
                1,
                1440,
                256,
            ),
        ),
        {},
        None,
        id="common_354_12",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:203 x3
    pytest.param(
        ["tt_vad.py:203"],
        (
            T(
                (1, 1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.765625,
                high=4.40625,
                mean=-0.05426,
                std=1.382,
            ),
            (
                6,
                12,
                20,
                256,
            ),
        ),
        {},
        None,
        id="tt_vad_203",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:210 x3
    pytest.param(
        ["tt_vad.py:210"],
        (
            T(
                (6, 256, 12, 20),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.765625,
                high=4.40625,
                mean=-0.05426,
                std=1.382,
            ),
            (
                1,
                6,
                256,
                12,
                20,
            ),
        ),
        {},
        None,
        id="tt_vad_210",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:169 x2
    pytest.param(
        ["tt_point_sampling.py:169"],
        (
            T(
                (1, 6, 400, 200),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2981888.0,
                high=2473984.0,
                mean=-269300.0,
                std=663700.0,
            ),
            (
                6,
                1,
                400,
                200,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_169",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:170 x2
    pytest.param(
        ["tt_point_sampling.py:170"],
        (
            T(
                (6, 1, 400, 200),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2981888.0,
                high=2473984.0,
                mean=-269300.0,
                std=663700.0,
            ),
            (
                6,
                1,
                10000,
                4,
                2,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_170",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:169 x2
    pytest.param(
        ["tt_point_sampling.py:169"],
        (
            T((1, 6, 400, 100), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            (
                6,
                1,
                400,
                100,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_169_2",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:170 x2
    pytest.param(
        ["tt_point_sampling.py:170"],
        (
            T(
                (6, 1, 400, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0],
            ),
            (
                6,
                1,
                10000,
                4,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_170_2",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:228 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:228"],
        (
            T((6, 1, 1, 10000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            (
                1,
                1,
                6,
                10000,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_228",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:313 x2
    pytest.param(
        ["tt_head.py:313"],
        (
            T(
                (100, 20, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.8125,
                high=7.25,
                mean=-0.01371,
                std=1.41,
            ),
            (
                2000,
                512,
            ),
        ),
        {},
        None,
        id="tt_head_313",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:236 x2
    pytest.param(
        ["tt_transformer.py:236"],
        (
            T(
                (1, 256, 100, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.09375,
                mean=-0.009546,
                std=1.001,
            ),
            [1, 256, 10000],
        ),
        {},
        None,
        id="tt_transformer_236",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:175 x4, models/experimental/vad/quasar/tt/tt_transformer.py:260 x2
    pytest.param(
        ["tt_mha.py:175", "tt_transformer.py:260"],
        (
            T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.7265625,
                high=4.6875,
                mean=-0.000117,
                std=1.002,
            ),
            (
                1,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_175",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:268 x2
    pytest.param(
        ["tt_transformer.py:268"],
        (
            T(
                (1, 6, 256, 12, 20),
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
                6,
                256,
                240,
            ),
        ),
        {},
        None,
        id="tt_transformer_268",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:273 x2
    pytest.param(
        ["tt_transformer.py:273"],
        (
            T(
                (6, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.375,
                high=3.296875,
                mean=-0.0002868,
                std=1.018,
            ),
            (
                6,
                1,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_transformer_273",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:278 x2
    pytest.param(
        ["tt_transformer.py:278"],
        (
            T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.46875,
                high=3.203125,
                mean=0.1159,
                std=0.9982,
            ),
            (
                1,
                1,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_transformer_278",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:35 x4
    pytest.param(
        ["tt_sca_rebatch_plan.py:35"],
        (
            T(
                (1, 1, 6, 3072),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=9999,
                unique=False,
            ),
            (
                1,
                1,
                1,
                18432,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_35",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:319 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:319"],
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
            (
                1,
                1,
                60000,
                8,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_319",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:328 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:328"],
        (
            T(
                (1, 18432, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=0.2365,
                std=3.946,
            ),
            (
                6,
                3072,
                4,
                2,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_328",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:35 x4
    pytest.param(
        ["tt_sca_rebatch_plan.py:35"],
        (
            T(
                (1, 1, 1, 10000),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=18431,
                unique=False,
            ),
            (
                1,
                1,
                1,
                10000,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_35_2",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:348 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:348"],
        (
            T(
                (1, 1, 6, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[954.0, 1439.0, 3040.0],
            ),
            (
                1,
                6,
                1,
                1,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_348",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:352 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:352"],
        (
            T(
                (1, 6, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[954.0, 1439.0, 3040.0],
            ),
            (
                1,
                6,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_352",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:353 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:353"],
        (
            T((1, 6), ttnn.DataType.UINT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[954, 1439, 3040]),
            (6,),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_353",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:356 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:356"],
        (
            T((1, 1, 10000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0, 2.0]),
            (
                1,
                10000,
                1,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_356",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:31 x2
    pytest.param(
        ["tt_utils.py:31"],
        (
            T(
                (1, 10000, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.625,
                high=7.03125,
                mean=-0.05744,
                std=2.569,
            ),
            (
                1,
                10000,
                8,
                16,
            ),
        ),
        {},
        None,
        id="tt_utils_31",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:15 x2
    pytest.param(
        ["tt_utils.py:15"],
        (
            T(
                (1, 10000, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=3.921875,
                mean=0.03021,
                std=0.8814,
            ),
            (
                -1,
                4,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_15",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:19 x2
    pytest.param(
        ["tt_utils.py:19"],
        (
            T(
                (160000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00151824951171875,
                high=0.97265625,
                mean=0.25,
                std=0.1661,
            ),
            ttnn.Shape([1, 10000, 64]),
        ),
        {},
        None,
        id="tt_utils_19",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:49 x2
    pytest.param(
        ["tt_utils.py:49"],
        (
            T(
                (1, 10000, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00151824951171875,
                high=0.97265625,
                mean=0.25,
                std=0.1661,
            ),
            (
                1,
                10000,
                8,
                8,
            ),
        ),
        {},
        None,
        id="tt_utils_49",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:75 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:75"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=5.625,
                mean=-4.56e-07,
                std=0.9998,
            ),
            (
                1,
                1,
                10000,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_75",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:79 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:79"],
        (
            T(
                (1, 18432, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=5.625,
                mean=-1.155e-05,
                std=0.9998,
            ),
            (
                6,
                3072,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_79",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:86 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:86"],
        (
            T(
                (1, 6, 240, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.90625,
                high=7.875,
                mean=0.04394,
                std=2.196,
            ),
            (
                6,
                240,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_86",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x2
    pytest.param(
        ["matmul_helpers.py:40"],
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
            (
                1,
                1,
                1440,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x2
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.71875,
                high=4.75,
                mean=0.07297,
                std=1.329,
            ),
            (
                6,
                240,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x4
    pytest.param(
        ["matmul_helpers.py:40"],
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
            (
                1,
                1,
                18432,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_2",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x2
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 18432, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=0.01528,
                std=4.428,
            ),
            (
                6,
                3072,
                128,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:31 x2
    pytest.param(
        ["tt_utils.py:31"],
        (
            T(
                (6, 3072, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=0.01528,
                std=4.428,
            ),
            (
                6,
                3072,
                8,
                16,
            ),
        ),
        {},
        None,
        id="tt_utils_31_2",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x2
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 18432, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.34375,
                high=2.46875,
                mean=0.02603,
                std=0.5367,
            ),
            (
                6,
                3072,
                64,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:15 x2
    pytest.param(
        ["tt_utils.py:15"],
        (
            T(
                (6, 3072, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.34375,
                high=2.46875,
                mean=0.02603,
                std=0.5367,
            ),
            (
                -1,
                8,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_15_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:19 x2
    pytest.param(
        ["tt_utils.py:19"],
        (
            T(
                (147456, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.69921875,
                mean=0.125,
                std=0.06498,
            ),
            ttnn.Shape([6, 3072, 64]),
        ),
        {},
        None,
        id="tt_utils_19_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:49 x2
    pytest.param(
        ["tt_utils.py:49"],
        (
            T(
                (6, 3072, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00909423828125,
                high=0.69921875,
                mean=0.125,
                std=0.06498,
            ),
            (
                6,
                3072,
                8,
                8,
            ),
        ),
        {},
        None,
        id="tt_utils_49_2",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:98 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:98"],
        (
            T(
                (6, 3072, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.875,
                high=4.34375,
                mean=0.0392,
                std=0.7012,
            ),
            (
                1,
                6,
                3072,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_98",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:106 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:106"],
        (
            T(
                (1, 6, 3072, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.875,
                high=4.34375,
                mean=0.0392,
                std=0.7012,
            ),
            (
                1,
                1,
                18432,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_106",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:111 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:111"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.875,
                high=4.34375,
                mean=0.04372,
                std=0.9084,
            ),
            (
                1,
                10000,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_111",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x12
    pytest.param(
        ["matmul_helpers.py:40"],
        (
            T(
                (300, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.28125,
                high=5.5,
                mean=-0.001497,
                std=1.414,
            ),
            (
                1,
                1,
                300,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_3",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x12
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.25,
                high=4.25,
                mean=0.006766,
                std=0.9961,
            ),
            (
                300,
                1,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:133 x2, models/experimental/vad/quasar/tt/tt_mha.py:136 x4, models/experimental/vad/quasar/tt/tt_mha.py:139 x4
    pytest.param(
        ["tt_mha.py:133", "tt_mha.py:136", "tt_mha.py:139"],
        (
            T(
                (300, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.25,
                high=4.25,
                mean=0.006766,
                std=0.9961,
            ),
            (
                300,
                8,
                32,
            ),
        ),
        {},
        None,
        id="tt_mha_133",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:172 x2
    pytest.param(
        ["tt_mha.py:172"],
        (
            T(
                (300, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.62109375,
                high=0.5390625,
                mean=0.005283,
                std=0.07715,
            ),
            (
                300,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_172",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:175 x2
    pytest.param(
        ["tt_mha.py:175"],
        (
            T(
                (300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.2333984375,
                high=0.263671875,
                mean=-0.002823,
                std=0.05929,
            ),
            (
                300,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_175_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:31 x2
    pytest.param(
        ["tt_utils.py:31"],
        (
            T(
                (1, 300, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.78125,
                high=6.96875,
                mean=-0.007251,
                std=2.504,
            ),
            (
                1,
                300,
                8,
                8,
            ),
        ),
        {},
        None,
        id="tt_utils_31_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:15 x2
    pytest.param(
        ["tt_utils.py:15"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.078125,
                high=3.609375,
                mean=0.01937,
                std=0.8163,
            ),
            (
                -1,
                4,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_15_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:19 x2
    pytest.param(
        ["tt_utils.py:19"],
        (
            T(
                (2400, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0059814453125,
                high=0.94921875,
                mean=0.25,
                std=0.16,
            ),
            ttnn.Shape([1, 300, 32]),
        ),
        {},
        None,
        id="tt_utils_19_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:49 x2
    pytest.param(
        ["tt_utils.py:49"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0059814453125,
                high=0.94921875,
                mean=0.25,
                std=0.16,
            ),
            (
                1,
                300,
                8,
                4,
            ),
        ),
        {},
        None,
        id="tt_utils_49_3",
    ),
    # models/experimental/vad/quasar/tt/tt_deformable_attention.py:105 x2
    pytest.param(
        ["tt_deformable_attention.py:105"],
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
            (
                1,
                300,
                1,
                2,
            ),
        ),
        {},
        None,
        id="tt_deformable_attention_105",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x2
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 300, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.796875,
                high=2.578125,
                mean=0.001206,
                std=0.5782,
            ),
            (
                300,
                1,
                512,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_5",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x2
    pytest.param(
        ["matmul_helpers.py:40"],
        (
            T(
                (300, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.578125,
                mean=0.2317,
                std=0.3384,
            ),
            (
                1,
                1,
                300,
                512,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_4",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x8
    pytest.param(
        ["matmul_helpers.py:40"],
        (
            T(
                (2000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.4375,
                high=9.25,
                mean=-0.02744,
                std=1.999,
            ),
            (
                1,
                1,
                2000,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_5",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x8
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.625,
                high=7.1875,
                mean=-0.008545,
                std=1.399,
            ),
            (
                2000,
                1,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_6",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:133 x2, models/experimental/vad/quasar/tt/tt_mha.py:136 x2, models/experimental/vad/quasar/tt/tt_mha.py:139 x2
    pytest.param(
        ["tt_mha.py:133", "tt_mha.py:136", "tt_mha.py:139"],
        (
            T(
                (2000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.625,
                high=7.1875,
                mean=-0.008545,
                std=1.399,
            ),
            (
                2000,
                8,
                32,
            ),
        ),
        {},
        None,
        id="tt_mha_133_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:172 x2
    pytest.param(
        ["tt_mha.py:172"],
        (
            T(
                (2000, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.453125,
                high=1.9921875,
                mean=-0.01886,
                std=0.3503,
            ),
            (
                2000,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_172_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:175 x2
    pytest.param(
        ["tt_mha.py:175"],
        (
            T(
                (2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.140625,
                high=1.0703125,
                mean=0.01756,
                std=0.207,
            ),
            (
                2000,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_175_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:31 x2
    pytest.param(
        ["tt_utils.py:31"],
        (
            T(
                (1, 2000, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.625,
                high=7.46875,
                mean=-0.01748,
                std=2.608,
            ),
            (
                1,
                2000,
                8,
                8,
            ),
        ),
        {},
        None,
        id="tt_utils_31_4",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:15 x2
    pytest.param(
        ["tt_utils.py:15"],
        (
            T(
                (1, 2000, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.59375,
                high=5.0,
                mean=0.03903,
                std=0.9926,
            ),
            (
                -1,
                4,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_utils_15_4",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:19 x2
    pytest.param(
        ["tt_utils.py:19"],
        (
            T(
                (16000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0010833740234375,
                high=0.984375,
                mean=0.25,
                std=0.1863,
            ),
            ttnn.Shape([1, 2000, 32]),
        ),
        {},
        None,
        id="tt_utils_19_4",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:49 x2
    pytest.param(
        ["tt_utils.py:49"],
        (
            T(
                (1, 2000, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0010833740234375,
                high=0.984375,
                mean=0.25,
                std=0.1863,
            ),
            (
                1,
                2000,
                8,
                4,
            ),
        ),
        {},
        None,
        id="tt_utils_49_4",
    ),
    # models/experimental/vad/quasar/tt/tt_deformable_attention.py:105 x2
    pytest.param(
        ["tt_deformable_attention.py:105"],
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
            (
                1,
                2000,
                1,
                2,
            ),
        ),
        {},
        None,
        id="tt_deformable_attention_105_2",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x2
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 2000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.984375,
                high=2.609375,
                mean=0.004853,
                std=0.5788,
            ),
            (
                2000,
                1,
                512,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_7",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x2
    pytest.param(
        ["matmul_helpers.py:40"],
        (
            T(
                (2000, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.609375,
                mean=0.2334,
                std=0.3386,
            ),
            (
                1,
                1,
                2000,
                512,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_6",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:448 x2, models/experimental/vad/quasar/tt/tt_head.py:566 x2, models/experimental/vad/quasar/tt/tt_head.py:737 x2
    pytest.param(
        ["tt_head.py:448", "tt_head.py:566", "tt_head.py:737"],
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
            (
                1,
                100,
                20,
                -1,
            ),
        ),
        {},
        None,
        id="tt_head_448",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:852 x2
    pytest.param(
        ["tt_head.py:852"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.5045,
                std=0.1725,
            ),
            (
                1,
                100,
                20,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_852",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:510 x2
    pytest.param(
        ["tt_head.py:510"],
        (
            T(
                (300, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.984375,
                high=4.1875,
                mean=-3.112e-06,
                std=1.0,
            ),
            (
                300,
                1,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_head_510",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:511 x2
    pytest.param(
        ["tt_head.py:511"],
        (
            T(
                (6, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.59375,
                high=3.21875,
                mean=0.0203,
                std=1.019,
            ),
            (
                1,
                6,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_head_511",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:513 x2
    pytest.param(
        ["tt_head.py:513"],
        (
            T(
                (300, 6, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.25,
                high=6.0,
                mean=0.02032,
                std=1.427,
            ),
            (
                1800,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_head_513",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:524 x2
    pytest.param(
        ["tt_head.py:524"],
        (
            T(
                (1, 300, 6, 256),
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
                1800,
                256,
            ),
        ),
        {},
        None,
        id="tt_head_524",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x8
    pytest.param(
        ["matmul_helpers.py:40"],
        (
            T(
                (1800, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.96875,
                high=6.59375,
                mean=0.06001,
                std=1.518,
            ),
            (
                1,
                1,
                1800,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_7",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x8
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=4.25,
                mean=-0.05067,
                std=1.071,
            ),
            (
                1800,
                1,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_8",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:133 x2, models/experimental/vad/quasar/tt/tt_mha.py:136 x2, models/experimental/vad/quasar/tt/tt_mha.py:139 x2
    pytest.param(
        ["tt_mha.py:133", "tt_mha.py:136", "tt_mha.py:139"],
        (
            T(
                (1800, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=4.25,
                mean=-0.05067,
                std=1.071,
            ),
            (
                1800,
                8,
                32,
            ),
        ),
        {},
        None,
        id="tt_mha_133_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:172 x2
    pytest.param(
        ["tt_mha.py:172"],
        (
            T(
                (1800, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.046875,
                high=1.71875,
                mean=-0.008369,
                std=0.4258,
            ),
            (
                1800,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_172_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:175 x2
    pytest.param(
        ["tt_mha.py:175"],
        (
            T(
                (1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.91796875,
                high=1.0078125,
                mean=0.002246,
                std=0.2554,
            ),
            (
                1800,
                1,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_175_4",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x2
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 1800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.65625,
                high=2.6875,
                mean=0.02578,
                std=0.5815,
            ),
            (
                1800,
                1,
                512,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_9",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x2
    pytest.param(
        ["matmul_helpers.py:40"],
        (
            T(
                (1800, 1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.6875,
                mean=0.2454,
                std=0.3464,
            ),
            (
                1,
                1,
                1800,
                512,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_8",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:562 x2
    pytest.param(
        ["tt_head.py:562"],
        (
            T(
                (1, 300, 6, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5107,
                std=0.1343,
            ),
            (
                1,
                1800,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_562",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:752 x2, models/experimental/vad/quasar/tt/tt_head.py:935 x2
    pytest.param(
        ["tt_head.py:752", "tt_head.py:935"],
        (
            T((1, 100), ttnn.DataType.UINT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[3, 6]),
            [-1],
        ),
        {},
        None,
        id="tt_head_752",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:761 x2, models/experimental/vad/quasar/tt/tt_head.py:942 x2
    pytest.param(
        ["tt_head.py:761", "tt_head.py:942"],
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
            [2000, 2],
        ),
        {},
        None,
        id="tt_head_761",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:765 x2, models/experimental/vad/quasar/tt/tt_head.py:946 x2
    pytest.param(
        ["tt_head.py:765", "tt_head.py:946"],
        (
            T(
                (100, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.09814453125,
                high=0.8046875,
                mean=0.3432,
                std=0.1571,
            ),
            (
                1,
                100,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_765",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:952 x2
    pytest.param(
        ["tt_head.py:952"],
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
                100,
                256,
            ),
        ),
        {},
        None,
        id="tt_head_952",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:980 x2
    pytest.param(
        ["tt_head.py:980"],
        (
            T(
                (1, 1800, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5107,
                std=0.1343,
            ),
            (
                1,
                1800,
                1,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_980",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1010 x2
    pytest.param(
        ["tt_head.py:1010"],
        (
            T(
                (1, 1800, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.359375,
                mean=0.5256,
                std=0.6615,
            ),
            (
                1800,
                100,
                256,
            ),
        ),
        {},
        None,
        id="tt_head_1010",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1011 x2
    pytest.param(
        ["tt_head.py:1011"],
        (
            T(
                (1, 1800, 100, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.71875,
                high=0.60546875,
                mean=-0.1676,
                std=0.2025,
            ),
            (
                1800,
                100,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_1011",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1012 x2
    pytest.param(
        ["tt_head.py:1012"],
        (
            T(
                (1, 1800, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            (
                1800,
                100,
            ),
        ),
        {},
        None,
        id="tt_head_1012",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:587 x2
    pytest.param(
        ["tt_head.py:587"],
        (
            T(
                (1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.6875,
                high=4.1875,
                mean=-5.712e-06,
                std=0.9999,
            ),
            (
                1800,
                256,
            ),
        ),
        {},
        None,
        id="tt_head_587",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x4
    pytest.param(
        ["matmul_helpers.py:40"],
        (
            T(
                (101, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7421875,
                high=3.90625,
                mean=0.5067,
                std=0.8292,
            ),
            (
                1,
                1,
                181800,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_9",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x4
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 181800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.96875,
                high=3.046875,
                mean=-0.05864,
                std=0.7288,
            ),
            (
                101,
                1800,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_10",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:133 x2
    pytest.param(
        ["tt_mha.py:133"],
        (
            T(
                (1, 1800, 256),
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
                14400,
                32,
            ),
        ),
        {},
        None,
        id="tt_mha_133_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:136 x2, models/experimental/vad/quasar/tt/tt_mha.py:139 x2
    pytest.param(
        ["tt_mha.py:136", "tt_mha.py:139"],
        (
            T(
                (101, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.96875,
                high=3.046875,
                mean=-0.05864,
                std=0.7288,
            ),
            (
                101,
                14400,
                32,
            ),
        ),
        {},
        None,
        id="tt_mha_136",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:161 x2
    pytest.param(
        ["tt_mha.py:161"],
        (
            T(
                (1800, 101),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            (
                1,
                181800,
            ),
        ),
        {},
        None,
        id="tt_mha_161",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:163 x2
    pytest.param(
        ["tt_mha.py:163"],
        (
            T(
                (1, 181800),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-998244352.0, 0.0],
            ),
            (
                1800,
                1,
                1,
                101,
            ),
        ),
        {},
        None,
        id="tt_mha_163",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:164 x2
    pytest.param(
        ["tt_mha.py:164"],
        (
            T(
                (1800, 8, 1, 101),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[-998244352.0, 0.0],
            ),
            (
                14400,
                1,
                101,
            ),
        ),
        {},
        None,
        id="tt_mha_164",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:172 x2
    pytest.param(
        ["tt_mha.py:172"],
        (
            T(
                (1, 14400, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.921875,
                high=1.3515625,
                mean=-0.00136,
                std=0.3595,
            ),
            (
                1800,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_172_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:175 x2
    pytest.param(
        ["tt_mha.py:175"],
        (
            T(
                (1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.88671875,
                high=1.0234375,
                mean=0.009045,
                std=0.2176,
            ),
            (
                1,
                1800,
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_175_5",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:621 x2
    pytest.param(
        ["tt_head.py:621"],
        (
            T(
                (1, 1800, 256),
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
                300,
                6,
                256,
            ),
        ),
        {},
        None,
        id="tt_head_621",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:622 x2
    pytest.param(
        ["tt_head.py:622"],
        (
            T(
                (1, 1800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.53125,
                high=4.59375,
                mean=5.258e-06,
                std=0.9999,
            ),
            (
                1,
                300,
                6,
                -1,
            ),
        ),
        {},
        None,
        id="tt_head_622",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:685 x2
    pytest.param(
        ["tt_head.py:685"],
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
            (
                1,
                300,
                -1,
            ),
        ),
        {},
        None,
        id="tt_head_685",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:133 x4
    pytest.param(
        ["tt_mha.py:133"],
        (
            T(
                (1, 1, 256),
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
                8,
                32,
            ),
        ),
        {},
        None,
        id="tt_mha_133_5",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:161 x2
    pytest.param(
        ["tt_mha.py:161"],
        (
            T((1, 300), ttnn.DataType.FLOAT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            (
                1,
                300,
            ),
        ),
        {},
        None,
        id="tt_mha_161_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:163 x2
    pytest.param(
        ["tt_mha.py:163"],
        (
            T((1, 300), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            (
                1,
                1,
                1,
                300,
            ),
        ),
        {},
        None,
        id="tt_mha_163_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:164 x2
    pytest.param(
        ["tt_mha.py:164"],
        (
            T((1, 8, 1, 300), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            (
                8,
                1,
                300,
            ),
        ),
        {},
        None,
        id="tt_mha_164_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:172 x4
    pytest.param(
        ["tt_mha.py:172"],
        (
            T(
                (1, 8, 32),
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
                256,
            ),
        ),
        {},
        None,
        id="tt_mha_172_5",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x4
    pytest.param(
        ["matmul_helpers.py:40"],
        (
            T(
                (100, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.2265625,
                high=3.703125,
                mean=0.5424,
                std=0.8128,
            ),
            (
                1,
                1,
                100,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_10",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x4
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.046875,
                high=2.34375,
                mean=-0.0006279,
                std=0.6299,
            ),
            (
                100,
                1,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_11",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:136 x2, models/experimental/vad/quasar/tt/tt_mha.py:139 x2
    pytest.param(
        ["tt_mha.py:136", "tt_mha.py:139"],
        (
            T(
                (100, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.046875,
                high=2.34375,
                mean=-0.0006279,
                std=0.6299,
            ),
            (
                100,
                8,
                32,
            ),
        ),
        {},
        None,
        id="tt_mha_136_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:161 x2
    pytest.param(
        ["tt_mha.py:161"],
        (
            T((1, 100), ttnn.DataType.FLOAT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            (
                1,
                100,
            ),
        ),
        {},
        None,
        id="tt_mha_161_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:163 x2
    pytest.param(
        ["tt_mha.py:163"],
        (
            T((1, 100), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            (
                1,
                1,
                1,
                100,
            ),
        ),
        {},
        None,
        id="tt_mha_163_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:164 x2
    pytest.param(
        ["tt_mha.py:164"],
        (
            T((1, 8, 1, 100), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            (
                8,
                1,
                100,
            ),
        ),
        {},
        None,
        id="tt_mha_164_3",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:829 x2
    pytest.param(
        ["tt_head.py:829"],
        (
            T(
                (1, 1, 36),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-0.1728515625,
                high=0.232421875,
                mean=0.02705,
                std=0.09331,
            ),
            (
                1,
                3,
                6,
                2,
            ),
        ),
        {},
        None,
        id="tt_head_829",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:22 x2
    pytest.param(
        ["tt_nms_free_coder.py:22"],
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
            (
                1,
                1,
                1,
                3000,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_22",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:32 x2
    pytest.param(
        ["tt_nms_free_coder.py:32"],
        (
            T(
                (1, 1, 1, 100),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.7090190649032593,
                high=0.8068526387214661,
                mean=0.7359,
                std=0.02284,
            ),
            (
                1,
                100,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_32",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:32 x4
    pytest.param(
        ["tt_nms_free_coder.py:32"],
        (
            T((1, 1, 1, 100), ttnn.DataType.UINT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0, 3, 4, 6, 8]),
            (
                1,
                100,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_32_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:39 x2
    pytest.param(
        ["tt_nms_free_coder.py:39"],
        (
            T(
                (1, 1, 300, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-18.0,
                high=19.0,
                mean=0.1031,
                std=2.839,
            ),
            (
                300,
                10,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_39",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:42 x4
    pytest.param(
        ["tt_nms_free_coder.py:42"],
        (
            T(
                (1, 100),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=290,
                unique=False,
            ),
            (
                100,
                1,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_42",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:47 x2
    pytest.param(
        ["tt_nms_free_coder.py:47"],
        (
            T(
                (100, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-16.875,
                high=15.75,
                mean=0.03496,
                std=2.729,
            ),
            (
                1,
                100,
                10,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_47",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:81 x2
    pytest.param(
        ["tt_nms_free_coder.py:81"],
        (
            T(
                (1, 1, 300, 6, 12),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.322265625,
                high=0.263671875,
                mean=-0.01207,
                std=0.08393,
            ),
            (
                1,
                300,
                -1,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_81",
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
            (
                300,
                72,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_39_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:47 x2
    pytest.param(
        ["tt_nms_free_coder.py:47"],
        (
            T(
                (100, 72),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.314453125,
                high=0.263671875,
                mean=-0.009809,
                std=0.08311,
            ),
            (
                1,
                100,
                72,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_47_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:57 x2
    pytest.param(
        ["tt_nms_free_coder.py:57"],
        (
            T((1, 100, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            (
                1,
                100,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_57",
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
            (
                1,
                1,
                1,
                300,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_22_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:32 x2
    pytest.param(
        ["tt_nms_free_coder.py:32"],
        (
            T(
                (1, 1, 1, 50),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.5147662162780762,
                high=0.621540904045105,
                mean=0.5488,
                std=0.02613,
            ),
            (
                1,
                50,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_32_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:32 x4
    pytest.param(
        ["tt_nms_free_coder.py:32"],
        (
            T((1, 1, 1, 50), ttnn.DataType.UINT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0, 1, 2]),
            (
                1,
                50,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_32_4",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:39 x2
    pytest.param(
        ["tt_nms_free_coder.py:39"],
        (
            T(
                (1, 1, 100, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.234375,
                high=0.79296875,
                mean=0.4746,
                std=0.1224,
            ),
            (
                100,
                4,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_39_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:42 x4
    pytest.param(
        ["tt_nms_free_coder.py:42"],
        (
            T(
                (1, 50),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=99,
                unique=False,
            ),
            (
                50,
                1,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_42_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:47 x2
    pytest.param(
        ["tt_nms_free_coder.py:47"],
        (
            T(
                (50, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.263671875,
                high=0.7265625,
                mean=0.4742,
                std=0.1165,
            ),
            (
                1,
                50,
                4,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_47_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:116 x2
    pytest.param(
        ["tt_nms_free_coder.py:116"],
        (
            T(
                (1, 1, 100, 20, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.5045,
                std=0.1725,
            ),
            (
                1,
                100,
                -1,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_116",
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
            (
                100,
                40,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_39_4",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:47 x2
    pytest.param(
        ["tt_nms_free_coder.py:47"],
        (
            T(
                (50, 40),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.88671875,
                mean=0.4947,
                std=0.1639,
            ),
            (
                1,
                50,
                40,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_47_4",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:57 x2
    pytest.param(
        ["tt_nms_free_coder.py:57"],
        (
            T((1, 50, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),
            (
                1,
                50,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_57_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:135 x2
    pytest.param(
        ["tt_nms_free_coder.py:135"],
        (
            T(
                (1, 50, 40),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.88671875,
                mean=0.4947,
                std=0.1639,
            ),
            (
                1,
                50,
                20,
                2,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_135",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:143 x2
    pytest.param(
        ["tt_nms_free_coder.py:143"],
        (
            T(
                (1, 50, 20, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-22.32421875,
                high=22.265625,
                mean=-0.3561,
                std=7.522,
            ),
            (
                1,
                50,
                40,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_143",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:208 x1
    pytest.param(
        ["tt_transformer.py:208"],
        (
            T(
                (10000, 1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.28125,
                high=5.03125,
                mean=2.682e-06,
                std=0.9999,
            ),
            (
                1,
                1,
                10000,
                256,
            ),
        ),
        {},
        None,
        id="tt_transformer_208",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:210 x1
    pytest.param(
        ["tt_transformer.py:210"],
        (
            T(
                (1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.28125,
                high=5.03125,
                mean=2.606e-06,
                std=0.9999,
            ),
            (
                1,
                10000,
                256,
            ),
        ),
        {},
        None,
        id="tt_transformer_210",
    ),
    # models/experimental/vad/quasar/tt/tt_encoder.py:181 x1
    pytest.param(
        ["tt_encoder.py:181"],
        (
            T(
                (1, 2, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.625,
                high=7.4375,
                mean=0.0007035,
                std=1.212,
            ),
            (
                2,
                10000,
                -1,
            ),
        ),
        {},
        None,
        id="tt_encoder_181",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:40 x1
    pytest.param(
        ["matmul_helpers.py:40"],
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
            (
                1,
                1,
                20000,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_40_11",
    ),
    # models/experimental/vad/quasar/tt/matmul_helpers.py:43 x1
    pytest.param(
        ["matmul_helpers.py:43"],
        (
            T(
                (1, 1, 20000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=3.796875,
                mean=-0.09994,
                std=0.7002,
            ),
            (
                2,
                10000,
                256,
            ),
        ),
        {},
        None,
        id="matmul_helpers_43_12",
    ),
    # models/experimental/vad/quasar/tt/tt_temporal_self_attention.py:105 x1
    pytest.param(
        ["tt_temporal_self_attention.py:105"],
        (
            T(
                (2, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=3.796875,
                mean=-0.09994,
                std=0.7002,
            ),
            (
                1,
                20000,
                256,
            ),
        ),
        {},
        None,
        id="tt_temporal_self_attention_105",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reshape(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "reshape" in HOST_OPS or all(f"reshape@{site}" in HOST_OPS for site in sites):
        pytest.skip("reshape or all its call sites are in VAD_HOST_OPS")
    check_call("reshape", device, args, kwargs, device_error)
