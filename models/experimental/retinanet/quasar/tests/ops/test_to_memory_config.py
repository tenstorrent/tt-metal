# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_memory_config`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_to_memory_config.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/utils.py:367 x2
    pytest.param(
        ["utils.py:367"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:284 x2
    pytest.param(
        ["tt_bottleneck.py:284"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bottleneck_284",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:291 x2
    pytest.param(
        ["tt_bottleneck.py:291"],
        (
            T(
                (1, 128, 128, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=32.25,
                mean=1.79,
                std=4.484,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bottleneck_291",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:367 x4
    pytest.param(
        ["utils.py:367"],
        (
            T(
                (1, 1, 16384, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=24.375,
                mean=2.829,
                std=3.294,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:284 x4
    pytest.param(
        ["tt_bottleneck.py:284"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bottleneck_284_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:291 x2
    pytest.param(
        ["tt_bottleneck.py:291"],
        (
            T(
                (1, 128, 128, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=39.5,
                mean=0.5134,
                std=1.738,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bottleneck_291_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:367 x4
    pytest.param(
        ["utils.py:367"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_backbone.py:134 x2, models/experimental/retinanet/quasar/tt/tt_bottleneck.py:284 x4
    pytest.param(
        ["tt_backbone.py:134", "tt_bottleneck.py:284"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_backbone_134",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:291 x2, models/experimental/retinanet/quasar/tt/tt_classification_head.py:170 x2, models/experimental/retinanet/quasar/tt/tt_regression_head.py:186 x2
    pytest.param(
        ["tt_bottleneck.py:291", "tt_classification_head.py:170", "tt_regression_head.py:186"],
        (
            T(
                (1, 64, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=22.0,
                mean=0.3529,
                std=1.101,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bottleneck_291_3",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:367 x6
    pytest.param(
        ["utils.py:367"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_backbone.py:140 x2, models/experimental/retinanet/quasar/tt/tt_bottleneck.py:284 x4
    pytest.param(
        ["tt_backbone.py:140", "tt_bottleneck.py:284"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_backbone_140",
    ),
    # models/experimental/retinanet/quasar/tt/tt_bottleneck.py:291 x2
    pytest.param(
        ["tt_bottleneck.py:291"],
        (
            T(
                (1, 32, 32, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=18.625,
                mean=0.2151,
                std=0.799,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_bottleneck_291_4",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:367 x4
    pytest.param(
        ["utils.py:367"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367_5",
    ),
    # models/experimental/retinanet/quasar/tt/tt_backbone.py:146 x2, models/experimental/retinanet/quasar/tt/tt_bottleneck.py:284 x2
    pytest.param(
        ["tt_backbone.py:146", "tt_bottleneck.py:284"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_backbone_146",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:170 x2, models/experimental/retinanet/quasar/tt/tt_regression_head.py:186 x2, models/experimental/retinanet/quasar/tt/utils.py:409 x2
    pytest.param(
        ["tt_classification_head.py:170", "tt_regression_head.py:186", "utils.py:409"],
        (
            T(
                (1, 16, 16, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.46875,
                high=5.9375,
                mean=-0.03413,
                std=1.7,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_170",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:170 x2, models/experimental/retinanet/quasar/tt/tt_regression_head.py:186 x2, models/experimental/retinanet/quasar/tt/utils.py:409 x2
    pytest.param(
        ["tt_classification_head.py:170", "tt_regression_head.py:186", "utils.py:409"],
        (
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.8125,
                high=8.875,
                mean=-0.04143,
                std=2.503,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_170_2",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:367 x2
    pytest.param(
        ["utils.py:367"],
        (
            T(
                (1, 1, 4096, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-65.0,
                high=102.5,
                mean=-0.8361,
                std=13.05,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367_6",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:367 x2
    pytest.param(
        ["utils.py:367"],
        (
            T(
                (1, 1, 256, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-23.0,
                high=37.5,
                mean=-0.253,
                std=6.18,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367_7",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:367 x2
    pytest.param(
        ["utils.py:367"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367_8",
    ),
    # models/experimental/retinanet/quasar/tt/utils.py:367 x2
    pytest.param(
        ["utils.py:367"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="utils_367_9",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:170 x2, models/experimental/retinanet/quasar/tt/tt_regression_head.py:186 x2
    pytest.param(
        ["tt_classification_head.py:170", "tt_regression_head.py:186"],
        (
            T(
                (1, 8, 8, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-30.625,
                high=19.375,
                mean=-4.728,
                std=7.128,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_170_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:170 x2, models/experimental/retinanet/quasar/tt/tt_regression_head.py:186 x2
    pytest.param(
        ["tt_classification_head.py:170", "tt_regression_head.py:186"],
        (
            T(
                (1, 4, 4, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-30.25,
                high=29.0,
                mean=-0.4282,
                std=8.204,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_170_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:193 x2
    pytest.param(
        ["tt_classification_head.py:193"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_193",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:193 x2
    pytest.param(
        ["tt_classification_head.py:193"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_193_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:193 x2
    pytest.param(
        ["tt_classification_head.py:193"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_193_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:193 x2
    pytest.param(
        ["tt_classification_head.py:193"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_193_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:193 x2
    pytest.param(
        ["tt_classification_head.py:193"],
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
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_classification_head_193_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_memory_config(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "to_memory_config" in HOST_OPS or all(f"to_memory_config@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_memory_config or all its call sites are in RETINANET_HOST_OPS")
    check_call("to_memory_config", device, args, kwargs, device_error)
