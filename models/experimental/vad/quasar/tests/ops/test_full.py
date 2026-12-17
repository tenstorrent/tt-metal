# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``full`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_full.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import DEVICE, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_utils.py:102 x1
    pytest.param(
        ["tt_utils.py:102"],
        (
            (1,),
            10000,
        ),
        {"dtype": ttnn.DataType.UINT32, "layout": ttnn.Layout.ROW_MAJOR, "device": DEVICE},
        None,
        id="tt_utils_102",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:102 x1
    pytest.param(
        ["tt_utils.py:102"],
        (
            (1,),
            300,
        ),
        {"dtype": ttnn.DataType.UINT32, "layout": ttnn.Layout.ROW_MAJOR, "device": DEVICE},
        None,
        id="tt_utils_102_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:102 x1
    pytest.param(
        ["tt_utils.py:102"],
        (
            (1,),
            2000,
        ),
        {"dtype": ttnn.DataType.UINT32, "layout": ttnn.Layout.ROW_MAJOR, "device": DEVICE},
        None,
        id="tt_utils_102_3",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_full(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "full" in HOST_OPS or all(f"full@{site}" in HOST_OPS for site in sites):
        pytest.skip("full or all its call sites are in VAD_HOST_OPS")
    check_call("full", device, args, kwargs, device_error)
