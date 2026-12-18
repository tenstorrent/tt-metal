# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``gather`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_gather.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:158 x2
    pytest.param(
        ["tt_postprocess.py:158"],
        (
            T(
                (1, 1, 1, 7000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3354616.0,
                mean=1656000.0,
                std=1007000.0,
                integral=True,
            ),
            -1,
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=6058,
                unique=True,
            ),
        ),
        {},
        None,
        id="tt_postprocess_158",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:197 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:198 x2
    pytest.param(
        ["tt_postprocess.py:195", "tt_postprocess.py:196", "tt_postprocess.py:197", "tt_postprocess.py:198"],
        (
            T(
                (1, 1, 2, 36864),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.078125,
                high=2.46875,
                mean=0.03107,
                std=0.6968,
            ),
            -1,
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=36861,
                unique=False,
            ),
        ),
        {},
        None,
        id="tt_postprocess_195",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:158 x2
    pytest.param(
        ["tt_postprocess.py:158"],
        (
            T(
                (1, 1, 1, 2000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=838648.0,
                mean=423000.0,
                std=354400.0,
                integral=True,
            ),
            -1,
            T(
                (1, 1, 1, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=1459,
                unique=True,
            ),
        ),
        {},
        None,
        id="tt_postprocess_158_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:197 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:198 x2
    pytest.param(
        ["tt_postprocess.py:195", "tt_postprocess.py:196", "tt_postprocess.py:197", "tt_postprocess.py:198"],
        (
            T(
                (1, 1, 2, 9216),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.8125,
                high=1.875,
                mean=-0.1064,
                std=0.6221,
            ),
            -1,
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=9215,
                unique=False,
            ),
        ),
        {},
        None,
        id="tt_postprocess_195_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:197 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:198 x2
    pytest.param(
        ["tt_postprocess.py:195", "tt_postprocess.py:196", "tt_postprocess.py:197", "tt_postprocess.py:198"],
        (
            T(
                (1, 1, 2, 2304),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.8046875,
                high=2.515625,
                mean=-0.03578,
                std=0.6683,
            ),
            -1,
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=2303,
                unique=False,
            ),
        ),
        {},
        None,
        id="tt_postprocess_195_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:197 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:198 x2
    pytest.param(
        ["tt_postprocess.py:195", "tt_postprocess.py:196", "tt_postprocess.py:197", "tt_postprocess.py:198"],
        (
            T(
                (1, 1, 2, 576),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.8984375,
                high=1.609375,
                mean=0.0978,
                std=0.5669,
            ),
            -1,
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=575,
                unique=False,
            ),
        ),
        {},
        None,
        id="tt_postprocess_195_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:195 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:196 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:197 x2, models/experimental/retinanet/quasar/tt/tt_postprocess.py:198 x2
    pytest.param(
        ["tt_postprocess.py:195", "tt_postprocess.py:196", "tt_postprocess.py:197", "tt_postprocess.py:198"],
        (
            T(
                (1, 1, 2, 144),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.7109375,
                high=1.8359375,
                mean=0.09814,
                std=0.5657,
            ),
            -1,
            T(
                (1, 1, 2, 1000),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=143,
                unique=False,
            ),
        ),
        {},
        None,
        id="tt_postprocess_195_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_gather(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "gather" in HOST_OPS or all(f"gather@{site}" in HOST_OPS for site in sites):
        pytest.skip("gather or all its call sites are in RETINANET_HOST_OPS")
    check_call("gather", device, args, kwargs, device_error)
