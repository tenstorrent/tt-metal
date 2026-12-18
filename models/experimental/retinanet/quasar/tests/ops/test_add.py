# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``add`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_add.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_fpn.py:208 x2
    pytest.param(
        ["tt_fpn.py:208"],
        (
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.8125,
                high=7.40625,
                mean=-0.007242,
                std=1.57,
            ),
            T(
                (1, 32, 32, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.46875,
                high=5.9375,
                mean=-0.03413,
                std=1.7,
            ),
        ),
        {},
        None,
        id="tt_fpn_208",
    ),
    # models/experimental/retinanet/quasar/tt/tt_fpn.py:211 x2
    pytest.param(
        ["tt_fpn.py:211"],
        (
            T(
                (1, 64, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.625,
                high=9.9375,
                mean=0.006706,
                std=1.73,
            ),
            T(
                (1, 64, 64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.8125,
                high=8.875,
                mean=-0.04143,
                std=2.503,
            ),
        ),
        {},
        None,
        id="tt_fpn_211",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:154 x2
    pytest.param(
        ["tt_postprocess.py:154"],
        (
            T(
                (1, 1, 7, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=479224.0,
                mean=218200.0,
                std=147700.0,
                integral=True,
            ),
            T(
                (1, 1, 7, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 479232.0, 958464.0, 1437696.0, 1916928.0, 2396160.0, 2875392.0],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B",
        id="tt_postprocess_154",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:200 x10, models/experimental/retinanet/quasar/tt/tt_postprocess.py:204 x10
    pytest.param(
        ["tt_postprocess.py:200", "tt_postprocess.py:204"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-72.8125,
                high=75.46875,
                mean=-4.676,
                std=22.47,
            ),
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=504.0,
                mean=243.8,
                std=212.3,
                integral=True,
            ),
        ),
        {},
        None,
        id="tt_postprocess_200",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:154 x2
    pytest.param(
        ["tt_postprocess.py:154"],
        (
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=419320.0,
                mean=213300.0,
                std=172900.0,
                integral=True,
            ),
            T((1, 1, 2, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 419328.0]),
        ),
        {},
        "ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B",
        id="tt_postprocess_154_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_add(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "add" in HOST_OPS or all(f"add@{site}" in HOST_OPS for site in sites):
        pytest.skip("add or all its call sites are in RETINANET_HOST_OPS")
    check_call("add", device, args, kwargs, device_error)
