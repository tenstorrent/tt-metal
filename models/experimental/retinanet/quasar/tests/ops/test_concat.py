# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``concat`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_concat.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_regression_head.py:217 x2
    pytest.param(
        ["tt_regression_head.py:217"],
        (
            [
                T(
                    (1, 36864, 4),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-4.15625,
                    high=4.8125,
                    mean=0.1806,
                    std=1.023,
                ),
                T(
                    (1, 9216, 4),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-5.1875,
                    high=5.3125,
                    mean=0.0275,
                    std=1.035,
                ),
                T(
                    (1, 2304, 4),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-6.71875,
                    high=4.5625,
                    mean=-0.0167,
                    std=1.256,
                ),
                T(
                    (1, 576, 4),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-3.703125,
                    high=4.25,
                    mean=0.3601,
                    std=1.034,
                ),
                T(
                    (1, 144, 4),
                    ttnn.DataType.BFLOAT16,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=-2.90625,
                    high=4.8125,
                    mean=0.268,
                    std=1.015,
                ),
            ],
        ),
        {"dim": 1},
        None,
        id="tt_regression_head_217",
    ),
    # models/experimental/retinanet/quasar/tt/tt_classification_head.py:200 x2
    pytest.param(
        ["tt_classification_head.py:200"],
        (
            [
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
            ],
        ),
        {"dim": 1},
        None,
        id="tt_classification_head_200",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:205 x10
    pytest.param(
        ["tt_postprocess.py:205"],
        (
            [
                T(
                    (1, 1, 2, 1000),
                    ttnn.DataType.FLOAT32,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.0,
                    high=512.0,
                    mean=214.6,
                    std=203.1,
                ),
                T(
                    (1, 1, 2, 1000),
                    ttnn.DataType.FLOAT32,
                    ttnn.Layout.TILE,
                    ttnn.DRAM_MEMORY_CONFIG,
                    low=0.0,
                    high=512.0,
                    mean=276.3,
                    std=202.6,
                ),
            ],
        ),
        {"dim": 2},
        None,
        id="tt_postprocess_205",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_concat(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "concat" in HOST_OPS or all(f"concat@{site}" in HOST_OPS for site in sites):
        pytest.skip("concat or all its call sites are in RETINANET_HOST_OPS")
    check_call("concat", device, args, kwargs, device_error)
