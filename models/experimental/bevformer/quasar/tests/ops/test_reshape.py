# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``reshape`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_reshape.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:254 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:254"],
        (
            T(
                (1, 6, 1250, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6717440.0,
                high=4980736.0,
                mean=-618600.0,
                std=1407000.0,
            ),
            (
                6,
                1,
                1250,
                256,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_254",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:256 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:256"],
        (
            T(
                (6, 1, 1250, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6717440.0,
                high=4980736.0,
                mean=-618600.0,
                std=1407000.0,
            ),
            (
                6,
                1,
                40000,
                4,
                2,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_256",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:254 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:254"],
        (
            T((1, 6, 1250, 128), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            (
                6,
                1,
                1250,
                128,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_254_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:256 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:256"],
        (
            T(
                (6, 1, 1250, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0],
            ),
            (
                6,
                1,
                40000,
                4,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_256_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:241 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:241"],
        (
            T((6, 1, 1, 40000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            (
                1,
                1,
                6,
                40000,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_241",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:1192 x12
    pytest.param(
        ["tt_resnet.py:1192"],
        (
            T(
                (1, 232, 400, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.765625,
                mean=0.283,
                std=0.2823,
            ),
            (
                1,
                1,
                92800,
                64,
            ),
        ),
        {},
        None,
        id="tt_resnet_1192",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 92800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.765625,
                mean=0.283,
                std=0.2823,
            ),
            (
                1,
                1,
                92800,
                64,
            ),
        ),
        {},
        None,
        id="tt_common_603",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 92800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.53125,
                mean=0.2974,
                std=0.483,
            ),
            (
                1,
                1,
                92800,
                64,
            ),
        ),
        {},
        None,
        id="tt_common_603_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x12
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 92800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.453125,
                mean=0.128,
                std=0.2255,
            ),
            (
                1,
                1,
                92800,
                256,
            ),
        ),
        {},
        None,
        id="tt_common_603_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:582 x12
    pytest.param(
        ["tt_common.py:582"],
        (
            T(
                (1, 1, 92800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.5,
                mean=0.1691,
                std=0.2317,
            ),
            (
                1,
                232,
                400,
                256,
            ),
        ),
        {},
        None,
        id="tt_common_582",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:588 x12
    pytest.param(
        ["tt_common.py:588"],
        (
            T(
                (1, 116, 200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.484375,
                mean=0.169,
                std=0.2316,
            ),
            (
                1,
                1,
                23200,
                256,
            ),
        ),
        {},
        None,
        id="tt_common_588",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.484375,
                mean=0.169,
                std=0.2316,
            ),
            (
                1,
                1,
                23200,
                256,
            ),
        ),
        {},
        None,
        id="tt_common_603_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 23200, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.828125,
                mean=0.2094,
                std=0.3561,
            ),
            (
                1,
                1,
                23200,
                128,
            ),
        ),
        {},
        None,
        id="tt_common_603_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 23200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.203125,
                mean=0.151,
                std=0.2231,
            ),
            (
                1,
                1,
                23200,
                512,
            ),
        ),
        {},
        None,
        id="tt_common_603_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:582 x12
    pytest.param(
        ["tt_common.py:582"],
        (
            T(
                (1, 1, 23200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.234375,
                mean=0.1807,
                std=0.2346,
            ),
            (
                1,
                116,
                200,
                512,
            ),
        ),
        {},
        None,
        id="tt_common_582_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:588 x12
    pytest.param(
        ["tt_common.py:588"],
        (
            T(
                (1, 58, 100, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.09375,
                mean=0.1805,
                std=0.2344,
            ),
            (
                1,
                1,
                5800,
                512,
            ),
        ),
        {},
        None,
        id="tt_common_588_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 5800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.09375,
                mean=0.1805,
                std=0.2344,
            ),
            (
                1,
                1,
                5800,
                512,
            ),
        ),
        {},
        None,
        id="tt_common_603_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:137 x24
    pytest.param(
        ["tt_resnet.py:137"],
        (
            T(
                (1, 1, 5800, 27),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.671875,
                high=4.9375,
                mean=0.8579,
                std=1.386,
            ),
            (
                1,
                58,
                100,
                27,
            ),
        ),
        {},
        None,
        id="tt_resnet_137",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:186 x12, models/experimental/bevformer/quasar/tt/tt_resnet.py:140 x24
    pytest.param(
        ["tt_fpn.py:186", "tt_resnet.py:140"],
        (
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.140625,
                mean=0.25,
                std=0.4062,
            ),
            (
                1,
                58,
                100,
                256,
            ),
        ),
        {},
        None,
        id="tt_fpn_186",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.328125,
                mean=0.2358,
                std=0.388,
            ),
            (
                1,
                1,
                5800,
                256,
            ),
        ),
        {},
        None,
        id="tt_common_603_8",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 5800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.34375,
                mean=0.1408,
                std=0.2216,
            ),
            (
                1,
                1,
                5800,
                1024,
            ),
        ),
        {},
        None,
        id="tt_common_603_9",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:582 x12
    pytest.param(
        ["tt_common.py:582"],
        (
            T(
                (1, 1, 5800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.1731,
                std=0.2298,
            ),
            (
                1,
                58,
                100,
                1024,
            ),
        ),
        {},
        None,
        id="tt_common_582_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:588 x12
    pytest.param(
        ["tt_common.py:588"],
        (
            T(
                (1, 29, 50, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.265625,
                mean=0.1728,
                std=0.2295,
            ),
            (
                1,
                1,
                1450,
                1024,
            ),
        ),
        {},
        None,
        id="tt_common_588_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 1450, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.265625,
                mean=0.1728,
                std=0.2295,
            ),
            (
                1,
                1,
                1450,
                1024,
            ),
        ),
        {},
        None,
        id="tt_common_603_10",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:137 x24
    pytest.param(
        ["tt_resnet.py:137"],
        (
            T(
                (1, 1, 1450, 27),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.125,
                high=5.78125,
                mean=0.7324,
                std=1.802,
            ),
            (
                1,
                29,
                50,
                27,
            ),
        ),
        {},
        None,
        id="tt_resnet_137_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:140 x24
    pytest.param(
        ["tt_resnet.py:140"],
        (
            T(
                (1, 1, 1450, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.109375,
                mean=0.2581,
                std=0.3906,
            ),
            (
                1,
                29,
                50,
                512,
            ),
        ),
        {},
        None,
        id="tt_resnet_140",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 1450, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.671875,
                mean=0.238,
                std=0.3689,
            ),
            (
                1,
                1,
                1450,
                512,
            ),
        ),
        {},
        None,
        id="tt_common_603_11",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:603 x24
    pytest.param(
        ["tt_common.py:603"],
        (
            T(
                (1, 1, 1450, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.140625,
                mean=0.1443,
                std=0.2197,
            ),
            (
                1,
                1,
                1450,
                2048,
            ),
        ),
        {},
        None,
        id="tt_common_603_12",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:186 x12
    pytest.param(
        ["tt_fpn.py:186"],
        (
            T(
                (1, 1, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.8125,
                mean=0.01021,
                std=1.104,
            ),
            (
                1,
                29,
                50,
                256,
            ),
        ),
        {},
        None,
        id="tt_fpn_186_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:193 x12
    pytest.param(
        ["tt_fpn.py:193"],
        (
            T(
                (1, 58, 100, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.8125,
                mean=0.01021,
                std=1.104,
            ),
            [1, 1, 5800, 256],
        ),
        {},
        None,
        id="tt_fpn_193",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:193 x12
    pytest.param(
        ["tt_fpn.py:193"],
        (
            T(
                (1, 116, 200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5625,
                high=4.3125,
                mean=-0.05644,
                std=1.237,
            ),
            [1, 1, 23200, 256],
        ),
        {},
        None,
        id="tt_fpn_193_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:175 x2
    pytest.param(
        ["tt_perception_transformer.py:175"],
        (
            T(
                (1, 1, 139200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.40625,
                high=7.8125,
                mean=0.0521,
                std=2.034,
            ),
            (
                1,
                6,
                23200,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_175",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:180 x2
    pytest.param(
        ["tt_perception_transformer.py:180"],
        (
            T(
                (1, 6, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.4375,
                high=9.875,
                mean=0.022,
                std=2.477,
            ),
            (
                6,
                23200,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_180",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:175 x2
    pytest.param(
        ["tt_perception_transformer.py:175"],
        (
            T(
                (1, 1, 34800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.96875,
                high=6.53125,
                mean=0.01859,
                std=1.782,
            ),
            (
                1,
                6,
                5800,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_175_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:180 x2
    pytest.param(
        ["tt_perception_transformer.py:180"],
        (
            T(
                (1, 6, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.3125,
                high=8.125,
                mean=-0.03857,
                std=2.207,
            ),
            (
                6,
                5800,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_180_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:175 x2
    pytest.param(
        ["tt_perception_transformer.py:175"],
        (
            T(
                (1, 1, 8700, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.4375,
                high=4.8125,
                mean=-0.009579,
                std=1.477,
            ),
            (
                1,
                6,
                1450,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_175_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:180 x2
    pytest.param(
        ["tt_perception_transformer.py:180"],
        (
            T(
                (1, 6, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.375,
                high=8.5,
                mean=-0.01281,
                std=2.053,
            ),
            (
                6,
                1450,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_180_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:175 x2
    pytest.param(
        ["tt_perception_transformer.py:175"],
        (
            T(
                (1, 1, 2250, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.125,
                high=6.4375,
                mean=-0.1016,
                std=1.982,
            ),
            (
                1,
                6,
                375,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_175_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:180 x2
    pytest.param(
        ["tt_perception_transformer.py:180"],
        (
            T(
                (1, 6, 375, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.4375,
                high=7.84375,
                mean=-0.1515,
                std=2.455,
            ),
            (
                6,
                375,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_180_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:205 x2
    pytest.param(
        ["tt_perception_transformer.py:205"],
        (
            T(
                (6, 30825, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.4375,
                high=9.875,
                mean=0.006854,
                std=2.41,
            ),
            (
                1,
                6,
                30825,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_205",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:48 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:48"],
        (
            T(
                (1, 1, 6, 10016),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=39999,
                unique=False,
            ),
            (
                1,
                1,
                1,
                60096,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_48",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:334 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:334"],
        (
            T(
                (6, 1, 40000, 4, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=-2.752,
                std=6.714,
            ),
            (
                1,
                1,
                240000,
                8,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_334",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:343 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:343"],
        (
            T(
                (1, 60096, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=8.5,
                mean=-0.3737,
                std=3.013,
            ),
            (
                6,
                10016,
                4,
                2,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_343",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:48 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:48"],
        (
            T(
                (1, 1, 1, 40000),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=60095,
                unique=True,
            ),
            (
                1,
                1,
                1,
                40000,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_48_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:363 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:363"],
        (
            T(
                (1, 1, 6, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[6316.0, 7194.0, 7245.0, 7657.0, 7676.0, 9885.0],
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
        id="tt_spatial_cross_attention_363",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:367 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:367"],
        (
            T(
                (1, 6, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[6316.0, 7194.0, 7245.0, 7657.0, 7676.0, 9885.0],
            ),
            (
                1,
                6,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_367",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:368 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:368"],
        (
            T(
                (1, 6),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[6316, 7194, 7245, 7657, 7676, 9885],
            ),
            (6,),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_368",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:371 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:371"],
        (
            T((1, 1, 40000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0, 2.0]),
            (
                1,
                40000,
                1,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_371",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:82 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:82"],
        (
            T(
                (1, 40000, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-20.25,
                high=19.625,
                mean=-0.07482,
                std=4.043,
            ),
            (
                -1,
                4,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_82",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:86 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:86"],
        (
            T(
                (640000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.2931877790833823e-12,
                high=1.0,
                mean=0.25,
                std=0.3565,
            ),
            ttnn.Shape([1, 40000, 64]),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_86",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:100 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:100"],
        (
            T(
                (1, 40000, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.375,
                high=7.59375,
                mean=0.04333,
                std=2.457,
            ),
            (
                1,
                40000,
                8,
                16,
            ),
        ),
        {},
        None,
        id="tt_ms_deformable_attention_100",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:251 x2
    pytest.param(
        ["tt_temporal_self_attention.py:251"],
        (
            T(
                (1, 40000, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.2931877790833823e-12,
                high=1.0,
                mean=0.25,
                std=0.3565,
            ),
            (
                1,
                40000,
                8,
                8,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_temporal_self_attention_251",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:270 x1
    pytest.param(
        ["tt_temporal_self_attention.py:270"],
        (
            T(
                (1, 40000, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0024999999441206455,
                high=0.9975000023841858,
                mean=0.5,
                std=0.2887,
            ),
            (
                1,
                40000,
                1,
                2,
            ),
        ),
        {},
        None,
        id="tt_temporal_self_attention_270",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:186 x1, models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:557 x2
    pytest.param(
        ["tt_perception_transformer.py:186", "tt_spatial_cross_attention.py:557"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.9375,
                mean=-7.571e-06,
                std=0.9997,
            ),
            (
                1,
                1,
                40000,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_186",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:561 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:561"],
        (
            T(
                (1, 60096, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.9375,
                mean=-7.63e-05,
                std=0.9996,
            ),
            (
                6,
                10016,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_561",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:577 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:577"],
        (
            T(
                (1, 6, 30825, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.4375,
                high=9.875,
                mean=0.006854,
                std=2.41,
            ),
            (
                6,
                30825,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_577",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:538 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:538"],
        (
            T(
                (6, 10016, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.75,
                high=8.125,
                mean=-0.1617,
                std=1.824,
            ),
            (
                6,
                80128,
                32,
            ),
        ),
        {},
        None,
        id="tt_ms_deformable_attention_538",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:540 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:540"],
        (
            T(
                (6, 80128, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=9.350478649139404e-07,
                high=0.96875,
                mean=0.03125,
                std=0.07102,
            ),
            (
                6,
                10016,
                8,
                32,
            ),
        ),
        {},
        None,
        id="tt_ms_deformable_attention_540",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:611 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:611"],
        (
            T(
                (6, 10016, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.125,
                high=7.75,
                mean=0.04164,
                std=1.355,
            ),
            (
                1,
                6,
                10016,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_611",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:620 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:620"],
        (
            T(
                (1, 6, 10016, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.125,
                high=7.75,
                mean=0.04164,
                std=1.355,
            ),
            (
                1,
                1,
                60096,
                256,
            ),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_620",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:188 x1, models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:625 x4
    pytest.param(
        ["tt_perception_transformer.py:188", "tt_spatial_cross_attention.py:625"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.125,
                high=7.75,
                mean=0.04809,
                std=1.509,
            ),
            (
                1,
                40000,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_188",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:82 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:82"],
        (
            T(
                (1, 900, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-2.734375,
                high=9.375,
                mean=2.845e-05,
                std=0.7544,
            ),
            (
                -1,
                4,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_82_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:86 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:86"],
        (
            T(
                (7200, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2.4199485778808594e-05,
                high=0.9140625,
                mean=0.25,
                std=0.1437,
            ),
            ttnn.Shape([1, 900, 32]),
        ),
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_86_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:548 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:548"],
        (
            T(
                (1, 900, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2.4199485778808594e-05,
                high=0.9140625,
                mean=0.25,
                std=0.1437,
            ),
            (
                1,
                900,
                8,
                4,
            ),
        ),
        {},
        None,
        id="tt_ms_deformable_attention_548",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:100 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:100"],
        (
            T(
                (1, 900, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.3125,
                high=20.0,
                mean=0.02531,
                std=2.743,
            ),
            (
                1,
                900,
                8,
                8,
            ),
        ),
        {},
        None,
        id="tt_ms_deformable_attention_100_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:274 x2
    pytest.param(
        ["tt_nms_free_coder.py:274"],
        (
            T(
                (1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
            ),
            (
                1,
                1,
                1,
                9000,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_274",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:202 x2
    pytest.param(
        ["tt_nms_free_coder.py:202"],
        (
            T(
                (1, 1, 1, 9216),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
                specials=[float("-inf")],
                special_share=0.02344,
            ),
            (
                1,
                1,
                288,
                32,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_202",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:217 x10
    pytest.param(
        ["tt_nms_free_coder.py:217"],
        (
            T((1, 32, 1, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            (
                1,
                1,
                1,
                32,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_217",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:282 x2
    pytest.param(
        ["tt_nms_free_coder.py:282"],
        (
            T(
                (1, 1, 1, 9000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
            ),
            (
                1,
                9000,
                1,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_282",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:72 x2
    pytest.param(
        ["tt_nms_free_coder.py:72"],
        (
            T(
                (1, 9000, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
            ),
            (
                1,
                1,
                9000,
                1,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_72",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:101 x2
    pytest.param(
        ["tt_nms_free_coder.py:101"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.74609375,
                high=1.2861328125,
                mean=0.8626,
                std=0.1005,
            ),
            (
                1,
                300,
                1,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_101",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:285 x2
    pytest.param(
        ["tt_nms_free_coder.py:285"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.74609375,
                high=1.2861328125,
                mean=0.8626,
                std=0.1005,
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
        id="tt_nms_free_coder_285",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:72 x2
    pytest.param(
        ["tt_nms_free_coder.py:72"],
        (
            T(
                (1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=-0.2387,
                std=12.0,
            ),
            (
                1,
                1,
                900,
                10,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_72_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:101 x2
    pytest.param(
        ["tt_nms_free_coder.py:101"],
        (
            T(
                (1, 300, 64),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=0.01801,
                std=4.723,
            ),
            (
                1,
                300,
                64,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_101_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:293 x2
    pytest.param(
        ["tt_nms_free_coder.py:293"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.6783269643783569,
                high=0.7834919095039368,
                mean=0.7028,
                std=0.0204,
            ),
            (
                1,
                300,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_293",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:293 x4
    pytest.param(
        ["tt_nms_free_coder.py:293"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0, 1, 2, 3, 4, 5, 6, 9],
            ),
            (
                1,
                300,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_293_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:321 x2
    pytest.param(
        ["tt_nms_free_coder.py:321"],
        (
            T((1, 300, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.L1_MEMORY_CONFIG, choices=[1.0]),
            (
                1,
                300,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_321",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:212 x1
    pytest.param(
        ["tt_perception_transformer.py:212"],
        (
            T(
                (1, 2, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.71875,
                high=8.75,
                mean=0.0002942,
                std=1.217,
            ),
            (
                2,
                -1,
                256,
            ),
        ),
        {},
        None,
        id="tt_perception_transformer_212",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:213 x1
    pytest.param(
        ["tt_temporal_self_attention.py:213"],
        (
            T(
                (2, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.9375,
                high=6.59375,
                mean=-0.03686,
                std=1.246,
            ),
            (
                1,
                80000,
                256,
            ),
        ),
        {},
        None,
        id="tt_temporal_self_attention_213",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reshape(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "reshape" in HOST_OPS or all(f"reshape@{site}" in HOST_OPS for site in sites):
        pytest.skip("reshape or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("reshape", device, args, kwargs, device_error)
