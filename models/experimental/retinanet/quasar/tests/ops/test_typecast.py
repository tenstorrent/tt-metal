# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``typecast`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_typecast.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:154 x2
    pytest.param(
        ["tt_postprocess.py:154"],
        (
            T(
                (1, 1, 7, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=479224,
                unique=False,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_postprocess_154",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:154 x2
    pytest.param(
        ["tt_postprocess.py:154"],
        (
            T(
                (1, 1, 7, 1000),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=479224,
                unique=False,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_postprocess_154_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:158 x4
    pytest.param(
        ["tt_postprocess.py:158"],
        (
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.UINT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=6058,
                unique=True,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_postprocess_158",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:159 x4
    pytest.param(
        ["tt_postprocess.py:159"],
        (
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3354352.0,
                mean=919300.0,
                std=1037000.0,
                integral=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_postprocess_159",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:187 x10
    pytest.param(
        ["tt_postprocess.py:187"],
        (
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.65625,
                high=-4.84375,
                mean=-6.994,
                std=0.5858,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_postprocess_187",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:192 x10
    pytest.param(
        ["tt_postprocess.py:192"],
        (
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=36861,
                unique=False,
            ),
            ttnn.DataType.UINT32,
        ),
        {},
        None,
        id="tt_postprocess_192",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:193 x2
    pytest.param(
        ["tt_postprocess.py:193"],
        (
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
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_postprocess_193",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:154 x2
    pytest.param(
        ["tt_postprocess.py:154"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=419320,
                unique=False,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_postprocess_154_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:154 x2
    pytest.param(
        ["tt_postprocess.py:154"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=419320,
                unique=False,
            ),
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_postprocess_154_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:193 x2
    pytest.param(
        ["tt_postprocess.py:193"],
        (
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
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_postprocess_193_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:152 x2
    pytest.param(
        ["tt_postprocess.py:152"],
        (
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=209656,
                unique=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_postprocess_152",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:193 x2
    pytest.param(
        ["tt_postprocess.py:193"],
        (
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
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_postprocess_193_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:152 x4
    pytest.param(
        ["tt_postprocess.py:152"],
        (
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.UINT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=52387,
                unique=True,
            ),
            ttnn.DataType.INT32,
        ),
        {},
        None,
        id="tt_postprocess_152_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:193 x2
    pytest.param(
        ["tt_postprocess.py:193"],
        (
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
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_postprocess_193_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:193 x2
    pytest.param(
        ["tt_postprocess.py:193"],
        (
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
            ttnn.DataType.FLOAT32,
        ),
        {},
        None,
        id="tt_postprocess_193_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_typecast(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "typecast" in HOST_OPS or all(f"typecast@{site}" in HOST_OPS for site in sites):
        pytest.skip("typecast or all its call sites are in RETINANET_HOST_OPS")
    check_call("typecast", device, args, kwargs, device_error)
