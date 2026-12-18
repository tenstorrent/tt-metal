# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``permute`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_permute.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 1, 36864, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.15625,
                high=4.8125,
                mean=0.1806,
                std=1.023,
            ),
            (
                0,
                1,
                3,
                2,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 1, 9216, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.1875,
                high=5.3125,
                mean=0.0275,
                std=1.035,
            ),
            (
                0,
                1,
                3,
                2,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 1, 2304, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.71875,
                high=4.5625,
                mean=-0.0167,
                std=1.256,
            ),
            (
                0,
                1,
                3,
                2,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 1, 576, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.703125,
                high=4.25,
                mean=0.3601,
                std=1.034,
            ),
            (
                0,
                1,
                3,
                2,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:194 x2
    pytest.param(
        ["tt_postprocess.py:194"],
        (
            T(
                (1, 1, 144, 4),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.90625,
                high=4.8125,
                mean=0.268,
                std=1.015,
            ),
            (
                0,
                1,
                3,
                2,
            ),
        ),
        {},
        None,
        id="tt_postprocess_194_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_permute(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "permute" in HOST_OPS or all(f"permute@{site}" in HOST_OPS for site in sites):
        pytest.skip("permute or all its call sites are in RETINANET_HOST_OPS")
    check_call("permute", device, args, kwargs, device_error)
