# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``subtract`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_subtract.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:304 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:304"],
        (
            T(
                (1, 1, 6, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=3040.0,
                mean=840.5,
                std=976.8,
                integral=True,
            ),
            1.0,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_304",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:340 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:340"],
        (
            T(
                (1, 1, 6, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            T((1, 1, 6, 10000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_340",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:341 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:341"],
        (
            T(
                (1, 1, 6, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=16313.0,
                mean=8520.0,
                std=5462.0,
                integral=True,
            ),
            T(
                (1, 1, 1, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[3071.0, 6143.0, 9215.0, 12287.0, 15359.0, 18431.0],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op SUB is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_sca_rebatch_plan_341",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:127 x2, models/experimental/vad/quasar/tt/tt_utils.py:128 x2
    pytest.param(
        ["tt_utils.py:127", "tt_utils.py:128"],
        (
            T(
                (1, 100, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=0.46484375,
                high=0.96484375,
                mean=0.7151,
                std=0.1108,
            ),
            T(
                (1, 100, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.55859375,
                mean=0.1239,
                std=0.07346,
            ),
        ),
        {},
        None,
        id="tt_utils_127",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:995 x2, models/experimental/vad/quasar/tt/tt_head.py:997 x2
    pytest.param(
        ["tt_head.py:995", "tt_head.py:997"],
        (
            T(
                (1, 1800, 100, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.09814453125,
                high=0.8046875,
                mean=0.3432,
                std=0.1567,
            ),
            T(
                (1, 1800, 1, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5107,
                std=0.1343,
            ),
        ),
        {},
        None,
        id="tt_head_995",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:91 x2
    pytest.param(
        ["tt_nms_free_coder.py:91"],
        (
            T(
                (1, 100, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.984375,
                high=1.265625,
                mean=0.07289,
                std=0.4907,
            ),
            T(
                (1, 100, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.4599473476409912,
                high=0.6728235483169556,
                mean=0.5563,
                std=0.03398,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_91",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:125 x2, models/experimental/vad/quasar/tt/tt_nms_free_coder.py:126 x2
    pytest.param(
        ["tt_nms_free_coder.py:125", "tt_nms_free_coder.py:126"],
        (
            T(
                (1, 50, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.263671875,
                high=0.578125,
                mean=0.4271,
                std=0.0676,
            ),
            T(
                (1, 50, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.2236328125,
                high=0.328125,
                mean=0.3038,
                std=0.02342,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_125",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_subtract(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "subtract" in HOST_OPS or all(f"subtract@{site}" in HOST_OPS for site in sites):
        pytest.skip("subtract or all its call sites are in VAD_HOST_OPS")
    check_call("subtract", device, args, kwargs, device_error)
