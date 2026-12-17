# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``max`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_max.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:230 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:230"],
        (
            T(
                (1, 1, 1, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_230",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:859 x2, models/experimental/vad/quasar/tt/tt_head.py:861 x2
    pytest.param(
        ["tt_head.py:859", "tt_head.py:861"],
        (
            T(
                (1, 100, 20),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.4907,
                std=0.186,
            ),
        ),
        {"dim": 2, "keepdim": True},
        None,
        id="tt_head_859",
    ),
    # models/experimental/vad/quasar/tt/tt_lanenet.py:27 x12
    pytest.param(
        ["tt_lanenet.py:27"],
        (
            T(
                (1, 100, 20, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=4.15625,
                mean=0.4,
                std=0.5822,
            ),
            -2,
        ),
        {},
        None,
        id="tt_lanenet_27",
    ),
    # models/experimental/vad/quasar/tt/tt_lanenet.py:33 x4
    pytest.param(
        ["tt_lanenet.py:33"],
        (
            T(
                (1, 100, 20, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3.359375,
                mean=0.4633,
                std=0.6272,
            ),
            -2,
        ),
        {},
        None,
        id="tt_lanenet_33",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:949 x2
    pytest.param(
        ["tt_head.py:949"],
        (
            T(
                (1, 100, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.25,
                high=0.62109375,
                mean=0.4338,
                std=0.07246,
            ),
        ),
        {"dim": -1},
        None,
        id="tt_head_949",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1045 x2
    pytest.param(
        ["tt_head.py:1045"],
        (
            T(
                (1, 300, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.21484375,
                high=0.80859375,
                mean=0.5271,
                std=0.1065,
            ),
        ),
        {"dim": -1},
        None,
        id="tt_head_1045",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1045 x2
    pytest.param(
        ["tt_head.py:1045"],
        (
            T(
                (1, 100, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.25,
                high=0.62109375,
                mean=0.4338,
                std=0.07246,
            ),
        ),
        {"dim": -1},
        None,
        id="tt_head_1045_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_max(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "max" in HOST_OPS or all(f"max@{site}" in HOST_OPS for site in sites):
        pytest.skip("max or all its call sites are in VAD_HOST_OPS")
    check_call("max", device, args, kwargs, device_error)
