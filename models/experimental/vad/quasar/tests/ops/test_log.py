# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``log`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_log.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_utils.py:117 x2
    pytest.param(
        ["tt_utils.py:117"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1806640625,
                high=4.4375,
                mean=1.175,
                std=0.7048,
            ),
        ),
        {},
        None,
        id="tt_utils_117",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:117 x2
    pytest.param(
        ["tt_utils.py:117"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.287109375,
                high=5.5625,
                mean=1.256,
                std=0.7895,
            ),
        ),
        {},
        None,
        id="tt_utils_117_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:117 x4
    pytest.param(
        ["tt_utils.py:117"],
        (
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0419921875,
                high=27.5,
                mean=1.494,
                std=1.429,
            ),
        ),
        {},
        None,
        id="tt_utils_117_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:117 x2
    pytest.param(
        ["tt_utils.py:117"],
        (
            T(
                (1, 300, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1806640625,
                high=5.5625,
                mean=1.202,
                std=0.7346,
            ),
        ),
        {},
        None,
        id="tt_utils_117_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_log(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "log" in HOST_OPS or all(f"log@{site}" in HOST_OPS for site in sites):
        pytest.skip("log or all its call sites are in VAD_HOST_OPS")
    check_call("log", device, args, kwargs, device_error)
