# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``zeros`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_zeros.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import DEVICE, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:235 x1
    pytest.param(
        ["tt_head.py:235"],
        (
            (
                1,
                100,
                100,
            ),
        ),
        {"device": DEVICE, "dtype": ttnn.DataType.BFLOAT16},
        None,
        id="tt_head_235",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:275 x1
    pytest.param(
        ["tt_head.py:275"],
        (
            (
                1,
                1800,
                2,
            ),
        ),
        {"device": DEVICE, "layout": ttnn.Layout.TILE},
        None,
        id="tt_head_275",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:275 x1
    pytest.param(
        ["tt_head.py:275"],
        (
            (
                1800,
                1,
                256,
            ),
        ),
        {"device": DEVICE, "layout": ttnn.Layout.TILE},
        None,
        id="tt_head_275_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:275 x1
    pytest.param(
        ["tt_head.py:275"],
        (
            (
                1800,
                1,
            ),
        ),
        {"device": DEVICE, "dtype": ttnn.DataType.BFLOAT16, "layout": ttnn.Layout.TILE},
        None,
        id="tt_head_275_3",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:275 x1
    pytest.param(
        ["tt_head.py:275"],
        (
            (
                1,
                1,
                2,
            ),
        ),
        {"device": DEVICE, "layout": ttnn.Layout.TILE},
        None,
        id="tt_head_275_4",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:169 x1
    pytest.param(
        ["tt_vad.py:169"],
        (
            (
                1,
                6,
                3,
                384,
                640,
            ),
        ),
        {"dtype": ttnn.DataType.BFLOAT16, "layout": ttnn.Layout.ROW_MAJOR, "device": DEVICE},
        None,
        id="tt_vad_169",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_zeros(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "zeros" in HOST_OPS or all(f"zeros@{site}" in HOST_OPS for site in sites):
        pytest.skip("zeros or all its call sites are in VAD_HOST_OPS")
    check_call("zeros", device, args, kwargs, device_error)
