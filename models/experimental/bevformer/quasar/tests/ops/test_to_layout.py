# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_layout`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_to_layout.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:255 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:255"],
        (
            T(
                (6, 1, 1250, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6717440.0,
                high=4980736.0,
                mean=-618600.0,
                std=1407000.0,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_255",
    ),
    # models/experimental/bevformer/quasar/tt/tt_point_sampling_3d_2d.py:255 x2
    pytest.param(
        ["tt_point_sampling_3d_2d.py:255"],
        (
            T((6, 1, 1250, 128), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_point_sampling_3d_2d_255_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:235 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:235"],
        (
            T(
                (6, 1, 40000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0],
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_235",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:1161 x12
    pytest.param(
        ["tt_resnet.py:1161"],
        (
            T(
                (1, 1, 3, 1484800),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-81.5,
                high=83.5,
                mean=0.3357,
                std=19.42,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        "Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 190167040 B which is beyond max L1 size of 1572864 B",
        id="tt_resnet_1161",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:907 x24
    pytest.param(
        ["tt_resnet.py:907"],
        (
            T(
                (1, 1, 92800, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.09375,
                mean=0.2667,
                std=0.4306,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_resnet_907",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x12
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:579 x12
    pytest.param(
        ["tt_common.py:579"],
        (
            T(
                (1, 1, 92800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.5,
                mean=0.1691,
                std=0.2317,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_common_579",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:899 x12
    pytest.param(
        ["tt_resnet.py:899"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.484375,
                mean=0.169,
                std=0.2316,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_resnet_899",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:907 x24
    pytest.param(
        ["tt_resnet.py:907"],
        (
            T(
                (1, 1, 23200, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.9375,
                mean=0.1898,
                std=0.3165,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_resnet_907_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:579 x12
    pytest.param(
        ["tt_common.py:579"],
        (
            T(
                (1, 1, 23200, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.234375,
                mean=0.1807,
                std=0.2346,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_common_579_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:899 x12
    pytest.param(
        ["tt_resnet.py:899"],
        (
            T(
                (1, 1, 5800, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.09375,
                mean=0.1805,
                std=0.2344,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_resnet_899_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:206 x12, models/experimental/bevformer/quasar/tt/tt_resnet.py:122 x24
    pytest.param(
        ["tt_fpn.py:206", "tt_resnet.py:122"],
        (
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.140625,
                mean=0.25,
                std=0.4062,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_fpn_206",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:130 x24
    pytest.param(
        ["tt_resnet.py:130"],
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
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_resnet_130",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_8",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_9",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:579 x12
    pytest.param(
        ["tt_common.py:579"],
        (
            T(
                (1, 1, 5800, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.390625,
                mean=0.1731,
                std=0.2298,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_common_579_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:899 x12
    pytest.param(
        ["tt_resnet.py:899"],
        (
            T(
                (1, 1, 1450, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=2.265625,
                mean=0.1728,
                std=0.2295,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_resnet_899_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_10",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:122 x24
    pytest.param(
        ["tt_resnet.py:122"],
        (
            T(
                (1, 1, 1450, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.109375,
                mean=0.2581,
                std=0.3906,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_resnet_122",
    ),
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:130 x24
    pytest.param(
        ["tt_resnet.py:130"],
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
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_resnet_130_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_11",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:604 x24
    pytest.param(
        ["tt_common.py:604"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_common_604_12",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:182 x12
    pytest.param(
        ["tt_fpn.py:182"],
        (
            T(
                (1, 1, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.734375,
                high=3.8125,
                mean=0.01021,
                std=1.104,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_fpn_182",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:182 x12, models/experimental/bevformer/quasar/tt/tt_fpn.py:212 x12
    pytest.param(
        ["tt_fpn.py:182", "tt_fpn.py:212"],
        (
            T(
                (1, 1, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.5625,
                high=4.3125,
                mean=-0.05644,
                std=1.237,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_fpn_182_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:206 x12
    pytest.param(
        ["tt_fpn.py:206"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.203125,
                high=2.5625,
                mean=-0.03503,
                std=0.5977,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_fpn_206_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:212 x12
    pytest.param(
        ["tt_fpn.py:212"],
        (
            T(
                (1, 1, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.0,
                high=5.1875,
                mean=-0.09152,
                std=1.415,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_fpn_212",
    ),
    # models/experimental/bevformer/quasar/tt/tt_fpn.py:212 x12
    pytest.param(
        ["tt_fpn.py:212"],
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
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_fpn_212_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:176 x2
    pytest.param(
        ["tt_perception_transformer.py:176"],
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
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_perception_transformer_176",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:179 x2
    pytest.param(
        ["tt_perception_transformer.py:179"],
        (
            T(
                (1, 6, 23200, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.40625,
                high=7.8125,
                mean=0.0521,
                std=2.034,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_perception_transformer_179",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:176 x2
    pytest.param(
        ["tt_perception_transformer.py:176"],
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
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_perception_transformer_176_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:179 x2
    pytest.param(
        ["tt_perception_transformer.py:179"],
        (
            T(
                (1, 6, 5800, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.96875,
                high=6.53125,
                mean=0.01859,
                std=1.782,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_perception_transformer_179_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:176 x2
    pytest.param(
        ["tt_perception_transformer.py:176"],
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
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_perception_transformer_176_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:179 x2
    pytest.param(
        ["tt_perception_transformer.py:179"],
        (
            T(
                (1, 6, 1450, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.4375,
                high=4.8125,
                mean=-0.009579,
                std=1.477,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_perception_transformer_179_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:176 x2
    pytest.param(
        ["tt_perception_transformer.py:176"],
        (
            T(
                (1, 1, 2250, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.125,
                high=6.4375,
                mean=-0.1016,
                std=1.982,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_perception_transformer_176_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:179 x2
    pytest.param(
        ["tt_perception_transformer.py:179"],
        (
            T(
                (1, 6, 375, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.125,
                high=6.4375,
                mean=-0.1016,
                std=1.982,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_perception_transformer_179_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:321 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:321"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=10015,
                unique=False,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_321",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:323 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:323"],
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
            ttnn.Layout.TILE,
        ),
        {},
        "Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 2676736 B which is beyond max L1 size of 1572864 B",
        id="tt_spatial_cross_attention_323",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:47 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:47"],
        (
            T(
                (1, 1, 6, 10016),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=39999,
                unique=False,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_47",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:335 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:335"],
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
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_335",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:47 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:47"],
        (
            T(
                (1, 1, 1, 40000),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=60095,
                unique=True,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_47_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:368 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:368"],
        (
            T(
                (1, 6),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[6316, 7194, 7245, 7657, 7676, 9885],
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_368",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:248 x2
    pytest.param(
        ["tt_temporal_self_attention.py:248"],
        (
            T(
                (1, 40000, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.375,
                high=7.59375,
                mean=0.04333,
                std=2.457,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_temporal_self_attention_248",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:252 x2
    pytest.param(
        ["tt_temporal_self_attention.py:252"],
        (
            T(
                (1, 40000, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.2931877790833823e-12,
                high=1.0,
                mean=0.25,
                std=0.3565,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_temporal_self_attention_252",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:201 x1, models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:261 x1
    pytest.param(
        ["tt_ms_deformable_attention.py:201", "tt_temporal_self_attention.py:261"],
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
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_201",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:200 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:200"],
        (
            T(
                (1, 40000, 8, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.2931877790833823e-12,
                high=1.0,
                mean=0.25,
                std=0.3565,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_200",
    ),
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:290 x2
    pytest.param(
        ["tt_temporal_self_attention.py:290"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-11.4375,
                high=9.5,
                mean=0.1992,
                std=2.242,
            ),
            ttnn.Layout.TILE,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_temporal_self_attention_290",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:558 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:558"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.9375,
                mean=-7.571e-06,
                std=0.9997,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_spatial_cross_attention_558",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:451 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:451"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_451",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:460 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:460"],
        (
            T(
                (6, 10016, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.34375,
                high=4.9375,
                mean=-7.63e-05,
                std=0.9996,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_460",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:541 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:541"],
        (
            T(
                (6, 80128, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=9.350478649139404e-07,
                high=0.96875,
                mean=0.03125,
                std=0.07102,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_541",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:575 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:575"],
        (
            T(
                (6, 10016, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-14.4375,
                high=14.375,
                mean=-0.02778,
                std=4.612,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_575",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:200 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:200"],
        (
            T(
                (6, 10016, 8, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=9.350478649139404e-07,
                high=0.96875,
                mean=0.03125,
                std=0.07102,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_200_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:201 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:201"],
        (
            T(
                (6, 10016, 4, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=8.5,
                mean=-0.3737,
                std=3.013,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_201_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:451 x2, models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:624 x4
    pytest.param(
        ["tt_ms_deformable_attention.py:451", "tt_spatial_cross_attention.py:624"],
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
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_451_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:180 x2
    pytest.param(
        ["tt_decoder.py:180"],
        (
            T(
                (1, 900, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.007540086749941111,
                high=0.9877384901046753,
                mean=0.4968,
                std=0.2613,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_decoder_180",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:460 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:460"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.3125,
                high=6.3125,
                mean=-0.0008721,
                std=1.417,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_460_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:549 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:549"],
        (
            T(
                (1, 900, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=2.4199485778808594e-05,
                high=0.9140625,
                mean=0.25,
                std=0.1437,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_549",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:575 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:575"],
        (
            T(
                (1, 900, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-8.3125,
                high=20.0,
                mean=0.02531,
                std=2.743,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_575_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:200 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:200"],
        (
            T(
                (1, 900, 8, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2.4199485778808594e-05,
                high=0.9140625,
                mean=0.25,
                std=0.1437,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_200_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:201 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:201"],
        (
            T(
                (1, 900, 1, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.007540086749941111,
                high=0.9877384901046753,
                mean=0.4968,
                std=0.2613,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_201_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:483 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:483"],
        (
            T(
                (1, 900, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.1875,
                high=3.484375,
                mean=0.05445,
                std=0.8922,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_483",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:238 x2, models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:241 x2, models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:76 x2
    pytest.param(
        ["tt_nms_free_coder.py:238", "tt_nms_free_coder.py:241", "tt_nms_free_coder.py:76"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=15,
                high=8996,
                unique=True,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_nms_free_coder_76",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:86 x6
    pytest.param(
        ["tt_nms_free_coder.py:86"],
        (
            T(
                (1, 1, 9024, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.328125,
                high=1.2890625,
                mean=0.00354,
                std=0.07297,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_nms_free_coder_86",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:87 x12
    pytest.param(
        ["tt_nms_free_coder.py:87"],
        (
            T(
                (1, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.2890625,
                mean=0.02696,
                std=0.1512,
            ),
            ttnn.Layout.TILE,
        ),
        {},
        None,
        id="tt_nms_free_coder_87",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:241 x2
    pytest.param(
        ["tt_nms_free_coder.py:241"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.74609375,
                high=1.2861328125,
                mean=0.8626,
                std=0.1005,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_nms_free_coder_241",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:76 x2
    pytest.param(
        ["tt_nms_free_coder.py:76"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.INT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1,
                high=899,
                unique=False,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_nms_free_coder_76_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:86 x6
    pytest.param(
        ["tt_nms_free_coder.py:86"],
        (
            T(
                (1, 1, 928, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.5,
                high=50.0,
                mean=-0.07249,
                std=6.607,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_nms_free_coder_86_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:186 x1
    pytest.param(
        ["tt_perception_transformer.py:186"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.59375,
                high=4.5625,
                mean=-2.503e-06,
                std=0.9999,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_perception_transformer_186",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:201 x1, models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:261 x1
    pytest.param(
        ["tt_ms_deformable_attention.py:201", "tt_temporal_self_attention.py:261"],
        (
            T(
                (1, 40000, 2, 2),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0024999999441206455,
                high=1.0139186382293701,
                mean=0.5077,
                std=0.2888,
            ),
            ttnn.Layout.ROW_MAJOR,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_201_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_layout(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "to_layout" in HOST_OPS or all(f"to_layout@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_layout or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("to_layout", device, args, kwargs, device_error)
