# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``min`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_min.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:858 x2, models/experimental/vad/quasar/tt/tt_head.py:860 x2
    pytest.param(
        ["tt_head.py:858", "tt_head.py:860"],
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
        id="tt_head_858",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_min(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "min" in HOST_OPS or all(f"min@{site}" in HOST_OPS for site in sites):
        pytest.skip("min or all its call sites are in VAD_HOST_OPS")
    check_call("min", device, args, kwargs, device_error)
