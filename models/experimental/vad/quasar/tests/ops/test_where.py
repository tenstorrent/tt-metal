# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``where`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_where.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:305 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:305"],
        (
            T((1, 1, 6, 10000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T(
                (1, 1, 6, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=3039.0,
                mean=839.5,
                std=976.8,
                integral=True,
            ),
            3071.0,
        ),
        {},
        "ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE",
        id="tt_sca_rebatch_plan_305",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:345 x4
    pytest.param(
        ["tt_sca_rebatch_plan.py:345"],
        (
            T((1, 1, 6, 10000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T(
                (1, 1, 6, 10000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-18432.0,
                high=13242.0,
                mean=-2230.0,
                std=7574.0,
                integral=True,
            ),
            0.0,
        ),
        {},
        "ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE",
        id="tt_sca_rebatch_plan_345",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_where(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "where" in HOST_OPS or all(f"where@{site}" in HOST_OPS for site in sites):
        pytest.skip("where or all its call sites are in VAD_HOST_OPS")
    check_call("where", device, args, kwargs, device_error)
