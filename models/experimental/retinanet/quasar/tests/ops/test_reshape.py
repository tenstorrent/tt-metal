# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``reshape`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_reshape.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/utils.py:371 x2
    pytest.param(
        ["utils.py:371"],
        (
            T(
                (1, 1, 65536, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=134.0,
                mean=5.851,
                std=8.452,
            ),
            (
                1,
                256,
                256,
                64,
            ),
        ),
        {},
        None,
        id="utils_371",
    ),
    # models/experimental/retinanet/quasar/tt/tt_stem.py:79 x2
    pytest.param(
        ["tt_stem.py:79"],
        (
            T(
                (1, 128, 128, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=134.0,
                mean=16.3,
                std=12.54,
            ),
            (
                1,
                128,
                128,
                64,
            ),
        ),
        {},
        None,
        id="tt_stem_79",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x8
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 128, 128, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=134.0,
                mean=16.3,
                std=12.54,
            ),
            (
                1,
                1,
                16384,
                64,
            ),
        ),
        {},
        None,
        id="utils_271",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x4, models/experimental/retinanet/quasar/tt/utils.py:371 x4
    pytest.param(
        ["utils.py:288", "utils.py:371"],
        (
            T(
                (1, 1, 16384, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=32.25,
                mean=1.79,
                std=4.484,
            ),
            (
                1,
                128,
                128,
                64,
            ),
        ),
        {},
        None,
        id="utils_288",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x6
    pytest.param(
        ["utils.py:288"],
        (
            T(
                (1, 1, 16384, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.75,
                high=49.25,
                mean=-0.6625,
                std=3.98,
            ),
            (
                1,
                128,
                128,
                256,
            ),
        ),
        {},
        None,
        id="utils_288_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x4
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 128, 128, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=64.5,
                mean=1.597,
                std=4.357,
            ),
            (
                1,
                1,
                16384,
                256,
            ),
        ),
        {},
        None,
        id="utils_271_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x2
    pytest.param(
        ["utils.py:288"],
        (
            T(
                (1, 1, 16384, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=39.5,
                mean=0.5134,
                std=1.738,
            ),
            (
                1,
                128,
                128,
                128,
            ),
        ),
        {},
        None,
        id="utils_288_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x2, models/experimental/retinanet/quasar/tt/utils.py:371 x4
    pytest.param(
        ["utils.py:288", "utils.py:371"],
        (
            T(
                (1, 1, 4096, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=16.125,
                mean=1.607,
                std=2.112,
            ),
            (
                1,
                64,
                64,
                128,
            ),
        ),
        {},
        None,
        id="utils_288_4",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x4
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 64, 64, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=16.125,
                mean=1.607,
                std=2.112,
            ),
            (
                1,
                1,
                4096,
                128,
            ),
        ),
        {},
        None,
        id="utils_271_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x6
    pytest.param(
        ["utils.py:288"],
        (
            T(
                (1, 1, 4096, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-25.25,
                high=22.875,
                mean=-0.2128,
                std=2.622,
            ),
            (
                1,
                64,
                64,
                512,
            ),
        ),
        {},
        None,
        id="utils_288_5",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:260 x2
    pytest.param(
        ["utils.py:260"],
        (
            T(
                (1, 128, 128, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=75.0,
                mean=2.221,
                std=4.845,
            ),
            (
                1,
                128,
                128,
                256,
            ),
        ),
        {},
        None,
        id="utils_260",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x2
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 64, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=66.5,
                mean=2.218,
                std=4.835,
            ),
            (
                1,
                1,
                4096,
                256,
            ),
        ),
        {},
        None,
        id="utils_271_4",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x6
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 64, 64, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=39.75,
                mean=1.233,
                std=2.593,
            ),
            (
                1,
                1,
                4096,
                512,
            ),
        ),
        {},
        None,
        id="utils_271_5",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x4, models/experimental/retinanet/quasar/tt/utils.py:371 x2, models/experimental/retinanet/quasar/tt/utils.py:570 x4
    pytest.param(
        ["utils.py:288", "utils.py:371", "utils.py:570"],
        (
            T(
                (1, 1, 4096, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=22.0,
                mean=0.3529,
                std=1.101,
            ),
            (
                1,
                64,
                64,
                256,
            ),
        ),
        {},
        None,
        id="utils_288_6",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x4, models/experimental/retinanet/quasar/tt/utils.py:371 x6, models/experimental/retinanet/quasar/tt/utils.py:570 x4
    pytest.param(
        ["utils.py:288", "utils.py:371", "utils.py:570"],
        (
            T(
                (1, 1, 1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=12.4375,
                mean=1.534,
                std=1.679,
            ),
            (
                1,
                32,
                32,
                256,
            ),
        ),
        {},
        None,
        id="utils_288_7",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x4
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=12.4375,
                mean=1.534,
                std=1.679,
            ),
            (
                1,
                1,
                1024,
                256,
            ),
        ),
        {},
        None,
        id="utils_271_6",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x6
    pytest.param(
        ["utils.py:288"],
        (
            T(
                (1, 1, 1024, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-15.0625,
                high=23.75,
                mean=-0.7716,
                std=2.476,
            ),
            (
                1,
                32,
                32,
                1024,
            ),
        ),
        {},
        None,
        id="utils_288_8",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:260 x2
    pytest.param(
        ["utils.py:260"],
        (
            T(
                (1, 64, 64, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=33.0,
                mean=1.026,
                std=2.134,
            ),
            (
                1,
                64,
                64,
                512,
            ),
        ),
        {},
        None,
        id="utils_260_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x2
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 32, 32, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=32.0,
                mean=1.022,
                std=2.129,
            ),
            (
                1,
                1,
                1024,
                512,
            ),
        ),
        {},
        None,
        id="utils_271_7",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x6
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 32, 32, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=25.125,
                mean=0.7358,
                std=1.653,
            ),
            (
                1,
                1,
                1024,
                1024,
            ),
        ),
        {},
        None,
        id="utils_271_8",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x2
    pytest.param(
        ["utils.py:288"],
        (
            T(
                (1, 1, 1024, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=18.625,
                mean=0.2151,
                std=0.799,
            ),
            (
                1,
                32,
                32,
                512,
            ),
        ),
        {},
        None,
        id="utils_288_9",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x2, models/experimental/retinanet/quasar/tt/utils.py:371 x4
    pytest.param(
        ["utils.py:288", "utils.py:371"],
        (
            T(
                (1, 1, 256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=10.125,
                mean=0.8306,
                std=1.411,
            ),
            (
                1,
                16,
                16,
                512,
            ),
        ),
        {},
        None,
        id="utils_288_10",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x4
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 16, 16, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=10.125,
                mean=0.8306,
                std=1.411,
            ),
            (
                1,
                1,
                256,
                512,
            ),
        ),
        {},
        None,
        id="utils_271_9",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x6
    pytest.param(
        ["utils.py:288"],
        (
            T(
                (1, 1, 256, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-34.25,
                high=22.625,
                mean=-5.449,
                std=4.871,
            ),
            (
                1,
                16,
                16,
                2048,
            ),
        ),
        {},
        None,
        id="utils_288_11",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:260 x2
    pytest.param(
        ["utils.py:260"],
        (
            T(
                (1, 32, 32, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=20.875,
                mean=0.6526,
                std=1.457,
            ),
            (
                1,
                32,
                32,
                1024,
            ),
        ),
        {},
        None,
        id="utils_260_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x2
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 16, 16, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=19.375,
                mean=0.652,
                std=1.454,
            ),
            (
                1,
                1,
                256,
                1024,
            ),
        ),
        {},
        None,
        id="utils_271_10",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:271 x4
    pytest.param(
        ["utils.py:271"],
        (
            T(
                (1, 16, 16, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=24.375,
                mean=0.2509,
                std=1.226,
            ),
            (
                1,
                1,
                256,
                2048,
            ),
        ),
        {},
        None,
        id="utils_271_11",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:288 x2, models/experimental/retinanet/quasar/tt/utils.py:371 x2, models/experimental/retinanet/quasar/tt/utils.py:570 x4
    pytest.param(
        ["utils.py:288", "utils.py:371", "utils.py:570"],
        (
            T(
                (1, 1, 256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.46875,
                high=5.9375,
                mean=-0.03413,
                std=1.7,
            ),
            (
                1,
                16,
                16,
                256,
            ),
        ),
        {},
        None,
        id="utils_288_12",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:414 x2
    pytest.param(
        ["utils.py:414"],
        (
            T(
                (1, 16, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.46875,
                high=5.9375,
                mean=-0.03413,
                std=1.7,
            ),
            ttnn.Shape([1, 16, 16, 256]),
        ),
        {},
        None,
        id="utils_414",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:414 x2
    pytest.param(
        ["utils.py:414"],
        (
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.8125,
                high=8.875,
                mean=-0.04143,
                std=2.503,
            ),
            ttnn.Shape([1, 32, 32, 256]),
        ),
        {},
        None,
        id="utils_414_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:371 x2, models/experimental/retinanet/quasar/tt/utils.py:570 x4
    pytest.param(
        ["utils.py:371", "utils.py:570"],
        (
            T(
                (1, 1, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-30.625,
                high=19.375,
                mean=-4.728,
                std=7.128,
            ),
            (
                1,
                8,
                8,
                256,
            ),
        ),
        {},
        None,
        id="utils_371_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:371 x2, models/experimental/retinanet/quasar/tt/utils.py:570 x4
    pytest.param(
        ["utils.py:371", "utils.py:570"],
        (
            T(
                (1, 1, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-30.25,
                high=29.0,
                mean=-0.4282,
                std=8.204,
            ),
            (
                1,
                4,
                4,
                256,
            ),
        ),
        {},
        None,
        id="utils_371_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:548 x4
    pytest.param(
        ["utils.py:548"],
        (
            T(
                (1, 1, 4096, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-118.0,
                high=114.5,
                mean=-8.727,
                std=29.17,
            ),
            (
                1,
                1,
                4096,
                256,
            ),
        ),
        {},
        None,
        id="utils_548",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:212 x2
    pytest.param(
        ["tt_regression_head.py:212"],
        (
            T(
                (1, 1, 4096, 36),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=4.8125,
                mean=0.1806,
                std=1.023,
            ),
            (
                1,
                1,
                4096,
                9,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_212",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:213 x2
    pytest.param(
        ["tt_regression_head.py:213"],
        (
            T(
                (1, 1, 4096, 9, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=4.8125,
                mean=0.1806,
                std=1.023,
            ),
            (
                1,
                36864,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_213",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:548 x4
    pytest.param(
        ["utils.py:548"],
        (
            T(
                (1, 1, 1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-114.0,
                high=73.0,
                mean=-9.858,
                std=23.93,
            ),
            (
                1,
                1,
                1024,
                256,
            ),
        ),
        {},
        None,
        id="utils_548_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:212 x2
    pytest.param(
        ["tt_regression_head.py:212"],
        (
            T(
                (1, 1, 1024, 36),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.3125,
                mean=0.0275,
                std=1.035,
            ),
            (
                1,
                1,
                1024,
                9,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_212_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:213 x2
    pytest.param(
        ["tt_regression_head.py:213"],
        (
            T(
                (1, 1, 1024, 9, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.3125,
                mean=0.0275,
                std=1.035,
            ),
            (
                1,
                9216,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_213_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:548 x4
    pytest.param(
        ["utils.py:548"],
        (
            T(
                (1, 1, 256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-53.5,
                high=99.5,
                mean=2.009,
                std=15.42,
            ),
            (
                1,
                1,
                256,
                256,
            ),
        ),
        {},
        None,
        id="utils_548_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:212 x2
    pytest.param(
        ["tt_regression_head.py:212"],
        (
            T(
                (1, 1, 256, 36),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=4.5625,
                mean=-0.0167,
                std=1.256,
            ),
            (
                1,
                1,
                256,
                9,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_212_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:213 x2
    pytest.param(
        ["tt_regression_head.py:213"],
        (
            T(
                (1, 1, 256, 9, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=4.5625,
                mean=-0.0167,
                std=1.256,
            ),
            (
                1,
                2304,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_213_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:548 x4
    pytest.param(
        ["utils.py:548"],
        (
            T(
                (1, 1, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-65.5,
                high=61.5,
                mean=-8.404,
                std=16.76,
            ),
            (
                1,
                1,
                64,
                256,
            ),
        ),
        {},
        None,
        id="utils_548_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:212 x2
    pytest.param(
        ["tt_regression_head.py:212"],
        (
            T(
                (1, 1, 64, 36),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.703125,
                high=4.25,
                mean=0.3601,
                std=1.034,
            ),
            (
                1,
                1,
                64,
                9,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_212_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:213 x2
    pytest.param(
        ["tt_regression_head.py:213"],
        (
            T(
                (1, 1, 64, 9, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.703125,
                high=4.25,
                mean=0.3601,
                std=1.034,
            ),
            (
                1,
                576,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_213_4",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:548 x4
    pytest.param(
        ["utils.py:548"],
        (
            T(
                (1, 1, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-114.5,
                high=99.0,
                mean=-7.724,
                std=21.48,
            ),
            (
                1,
                1,
                16,
                256,
            ),
        ),
        {},
        None,
        id="utils_548_5",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:212 x2
    pytest.param(
        ["tt_regression_head.py:212"],
        (
            T(
                (1, 1, 16, 36),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.90625,
                high=4.8125,
                mean=0.268,
                std=1.015,
            ),
            (
                1,
                1,
                16,
                9,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_212_5",
    ),
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:213 x2
    pytest.param(
        ["tt_regression_head.py:213"],
        (
            T(
                (1, 1, 16, 9, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.90625,
                high=4.8125,
                mean=0.268,
                std=1.015,
            ),
            (
                1,
                144,
                4,
            ),
        ),
        {},
        None,
        id="tt_regression_head_213_5",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:194 x2
    pytest.param(
        ["tt_classification_head.py:194"],
        (
            T(
                (1, 1, 4096, 819),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-59.25,
                high=-4.84375,
                mean=-25.32,
                std=7.053,
            ),
            (
                1,
                1,
                4096,
                9,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_194",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:196 x2
    pytest.param(
        ["tt_classification_head.py:196"],
        (
            T(
                (1, 1, 4096, 9, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-59.25,
                high=-4.84375,
                mean=-25.32,
                std=7.053,
            ),
            (
                1,
                36864,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_196",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:194 x2
    pytest.param(
        ["tt_classification_head.py:194"],
        (
            T(
                (1, 1, 1024, 819),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-53.5,
                high=-4.375,
                mean=-22.91,
                std=7.023,
            ),
            (
                1,
                1,
                1024,
                9,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_194_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:196 x2
    pytest.param(
        ["tt_classification_head.py:196"],
        (
            T(
                (1, 1, 1024, 9, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-53.5,
                high=-4.375,
                mean=-22.91,
                std=7.023,
            ),
            (
                1,
                9216,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_196_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:194 x2
    pytest.param(
        ["tt_classification_head.py:194"],
        (
            T(
                (1, 1, 256, 819),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-58.5,
                high=-3.40625,
                mean=-23.86,
                std=8.384,
            ),
            (
                1,
                1,
                256,
                9,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_194_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:196 x2
    pytest.param(
        ["tt_classification_head.py:196"],
        (
            T(
                (1, 1, 256, 9, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-58.5,
                high=-3.40625,
                mean=-23.86,
                std=8.384,
            ),
            (
                1,
                2304,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_196_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:194 x2
    pytest.param(
        ["tt_classification_head.py:194"],
        (
            T(
                (1, 1, 64, 819),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-54.5,
                high=-4.59375,
                mean=-21.26,
                std=6.901,
            ),
            (
                1,
                1,
                64,
                9,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_194_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:196 x2
    pytest.param(
        ["tt_classification_head.py:196"],
        (
            T(
                (1, 1, 64, 9, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-54.5,
                high=-4.59375,
                mean=-21.26,
                std=6.901,
            ),
            (
                1,
                576,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_196_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:194 x2
    pytest.param(
        ["tt_classification_head.py:194"],
        (
            T(
                (1, 1, 16, 819),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-51.5,
                high=-4.09375,
                mean=-16.37,
                std=5.97,
            ),
            (
                1,
                1,
                16,
                9,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_194_5",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:196 x2
    pytest.param(
        ["tt_classification_head.py:196"],
        (
            T(
                (1, 1, 16, 9, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-51.5,
                high=-4.09375,
                mean=-16.37,
                std=5.97,
            ),
            (
                1,
                144,
                91,
            ),
        ),
        {},
        None,
        id="tt_classification_head_196_5",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:149 x2
    pytest.param(
        ["tt_postprocess.py:149"],
        (
            T(
                (1, 36864, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-59.25,
                high=-4.84375,
                mean=-25.32,
                std=7.053,
            ),
            (
                1,
                1,
                7,
                479232,
            ),
        ),
        {},
        None,
        id="tt_postprocess_149",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:155 x2
    pytest.param(
        ["tt_postprocess.py:155"],
        (
            T(
                (1, 1, 7, 1000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.8125,
                high=-4.84375,
                mean=-8.775,
                std=0.9245,
            ),
            (
                1,
                1,
                1,
                7000,
            ),
        ),
        {},
        None,
        id="tt_postprocess_155",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:156 x2
    pytest.param(
        ["tt_postprocess.py:156"],
        (
            T(
                (1, 1, 7, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3354616.0,
                mean=1656000.0,
                std=1007000.0,
                integral=True,
            ),
            (
                1,
                1,
                1,
                7000,
            ),
        ),
        {},
        None,
        id="tt_postprocess_156",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 36864, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=4.8125,
                mean=0.1806,
                std=1.023,
            ),
            (
                1,
                1,
                36864,
                4,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:149 x2
    pytest.param(
        ["tt_postprocess.py:149"],
        (
            T(
                (1, 9216, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-53.5,
                high=-4.375,
                mean=-22.91,
                std=7.023,
            ),
            (
                1,
                1,
                2,
                419328,
            ),
        ),
        {},
        None,
        id="tt_postprocess_149_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:155 x2
    pytest.param(
        ["tt_postprocess.py:155"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.5,
                high=-4.375,
                mean=-7.63,
                std=0.6361,
            ),
            (
                1,
                1,
                1,
                2000,
            ),
        ),
        {},
        None,
        id="tt_postprocess_155_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:156 x2
    pytest.param(
        ["tt_postprocess.py:156"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=838648.0,
                mean=423000.0,
                std=354400.0,
                integral=True,
            ),
            (
                1,
                1,
                1,
                2000,
            ),
        ),
        {},
        None,
        id="tt_postprocess_156_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 9216, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.3125,
                mean=0.0275,
                std=1.035,
            ),
            (
                1,
                1,
                9216,
                4,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:149 x2
    pytest.param(
        ["tt_postprocess.py:149"],
        (
            T(
                (1, 2304, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-58.5,
                high=-3.40625,
                mean=-23.86,
                std=8.384,
            ),
            (
                1,
                1,
                1,
                209664,
            ),
        ),
        {},
        None,
        id="tt_postprocess_149_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 2304, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=4.5625,
                mean=-0.0167,
                std=1.256,
            ),
            (
                1,
                1,
                2304,
                4,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:149 x2
    pytest.param(
        ["tt_postprocess.py:149"],
        (
            T(
                (1, 576, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-54.5,
                high=-4.59375,
                mean=-21.26,
                std=6.901,
            ),
            (
                1,
                1,
                1,
                52416,
            ),
        ),
        {},
        None,
        id="tt_postprocess_149_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 576, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.703125,
                high=4.25,
                mean=0.3601,
                std=1.034,
            ),
            (
                1,
                1,
                576,
                4,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:149 x2
    pytest.param(
        ["tt_postprocess.py:149"],
        (
            T(
                (1, 144, 91),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-51.5,
                high=-4.09375,
                mean=-16.37,
                std=5.97,
            ),
            (
                1,
                1,
                1,
                13104,
            ),
        ),
        {},
        None,
        id="tt_postprocess_149_5",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 144, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.90625,
                high=4.8125,
                mean=0.268,
                std=1.015,
            ),
            (
                1,
                1,
                144,
                4,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_reshape(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "reshape" in HOST_OPS or all(f"reshape@{site}" in HOST_OPS for site in sites):
        pytest.skip("reshape or all its call sites are in RETINANET_HOST_OPS")
    check_call("reshape", device, args, kwargs, device_error)
