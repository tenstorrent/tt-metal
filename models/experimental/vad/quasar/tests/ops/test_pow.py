# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``pow`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_pow.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:746 x2, models/experimental/vad/quasar/tt/tt_head.py:747 x2, models/experimental/vad/quasar/tt/tt_head.py:929 x2, models/experimental/vad/quasar/tt/tt_head.py:930 x2
    pytest.param(
        ["tt_head.py:746", "tt_head.py:747", "tt_head.py:929", "tt_head.py:930"],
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
            2,
        ),
        {},
        None,
        id="tt_head_746",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1002 x2, models/experimental/vad/quasar/tt/tt_head.py:1003 x2
    pytest.param(
        ["tt_head.py:1002", "tt_head.py:1003"],
        (
            T(
                (1, 1800, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.71875,
                high=0.392578125,
                mean=-0.271,
                std=0.1644,
            ),
            2,
        ),
        {},
        None,
        id="tt_head_1002",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_pow(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "pow" in HOST_OPS or all(f"pow@{site}" in HOST_OPS for site in sites):
        pytest.skip("pow or all its call sites are in VAD_HOST_OPS")
    check_call("pow", device, args, kwargs, device_error)
