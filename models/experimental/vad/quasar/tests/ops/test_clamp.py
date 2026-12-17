# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``clamp`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_clamp.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:314 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:314"],
        (
            T(
                (6, 1, 10000, 4, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2981888.0,
                high=2473984.0,
                mean=-269300.0,
                std=663700.0,
            ),
            -10.0,
            10.0,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_314",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:355 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:355"],
        (
            T(
                (1, 1, 10000, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
        ),
        {"min": 1.0},
        None,
        id="tt_sca_rebatch_plan_355",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:110 x2
    pytest.param(
        ["tt_utils.py:110"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
        ),
        {"min": 0, "max": 1},
        None,
        id="tt_utils_110",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:111 x2, models/experimental/vad/quasar/tt/tt_utils.py:116 x2
    pytest.param(
        ["tt_utils.py:111", "tt_utils.py:116"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
        ),
        {"min": 1e-05},
        None,
        id="tt_utils_111",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:110 x2
    pytest.param(
        ["tt_utils.py:110"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.2236328125,
                high=0.84765625,
                mean=0.516,
                std=0.1294,
            ),
        ),
        {"min": 0, "max": 1},
        None,
        id="tt_utils_110_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:111 x2, models/experimental/vad/quasar/tt/tt_utils.py:116 x2
    pytest.param(
        ["tt_utils.py:111", "tt_utils.py:116"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.2236328125,
                high=0.84765625,
                mean=0.516,
                std=0.1294,
            ),
        ),
        {"min": 1e-05},
        None,
        id="tt_utils_111_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:110 x4
    pytest.param(
        ["tt_utils.py:110"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
        ),
        {"min": 0, "max": 1},
        None,
        id="tt_utils_110_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:111 x4, models/experimental/vad/quasar/tt/tt_utils.py:116 x4
    pytest.param(
        ["tt_utils.py:111", "tt_utils.py:116"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
        ),
        {"min": 1e-05},
        None,
        id="tt_utils_111_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:110 x2
    pytest.param(
        ["tt_utils.py:110"],
        (
            T(
                (1, 300, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.84765625,
                mean=0.5052,
                std=0.1331,
            ),
        ),
        {"min": 0, "max": 1},
        None,
        id="tt_utils_110_4",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:111 x2, models/experimental/vad/quasar/tt/tt_utils.py:116 x2
    pytest.param(
        ["tt_utils.py:111", "tt_utils.py:116"],
        (
            T(
                (1, 300, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.84765625,
                mean=0.5052,
                std=0.1331,
            ),
        ),
        {"min": 1e-05},
        None,
        id="tt_utils_111_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_clamp(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "clamp" in HOST_OPS or all(f"clamp@{site}" in HOST_OPS for site in sites):
        pytest.skip("clamp or all its call sites are in VAD_HOST_OPS")
    check_call("clamp", device, args, kwargs, device_error)
