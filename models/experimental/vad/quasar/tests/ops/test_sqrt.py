# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``sqrt`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_sqrt.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:749 x2, models/experimental/vad/quasar/tt/tt_head.py:932 x2
    pytest.param(
        ["tt_head.py:749", "tt_head.py:932"],
        (
            T(
                (1, 100, 20),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.068359375,
                high=1.5546875,
                mean=0.5679,
                std=0.2465,
            ),
        ),
        {},
        None,
        id="tt_head_749",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1005 x2
    pytest.param(
        ["tt_head.py:1005"],
        (
            T(
                (1, 1800, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=3.814697265625e-06,
                high=0.8046875,
                mean=0.138,
                std=0.1068,
            ),
        ),
        {},
        None,
        id="tt_head_1005",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_sqrt(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "sqrt" in HOST_OPS or all(f"sqrt@{site}" in HOST_OPS for site in sites):
        pytest.skip("sqrt or all its call sites are in VAD_HOST_OPS")
    check_call("sqrt", device, args, kwargs, device_error)
