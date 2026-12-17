# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``gather`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_gather.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:44 x2
    pytest.param(
        ["tt_nms_free_coder.py:44"],
        (
            T(
                (300, 10),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-18.0,
                high=19.0,
                mean=0.1031,
                std=2.839,
            ),
            0,
            T(
                (100, 10),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=290,
                unique=False,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_44",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:44 x2
    pytest.param(
        ["tt_nms_free_coder.py:44"],
        (
            T(
                (300, 72),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.322265625,
                high=0.263671875,
                mean=-0.01207,
                std=0.08393,
            ),
            0,
            T(
                (100, 72),
                ttnn.DataType.UINT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=290,
                unique=False,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_44_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:44 x2
    pytest.param(
        ["tt_nms_free_coder.py:44"],
        (
            T(
                (100, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.234375,
                high=0.79296875,
                mean=0.4746,
                std=0.1224,
            ),
            0,
            T((50, 4), ttnn.DataType.UINT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, low=0, high=99, unique=False),
        ),
        {},
        None,
        id="tt_nms_free_coder_44_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:44 x2
    pytest.param(
        ["tt_nms_free_coder.py:44"],
        (
            T(
                (100, 40),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.5045,
                std=0.1725,
            ),
            0,
            T((50, 40), ttnn.DataType.UINT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, low=0, high=99, unique=False),
        ),
        {},
        None,
        id="tt_nms_free_coder_44_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_gather(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "gather" in HOST_OPS or all(f"gather@{site}" in HOST_OPS for site in sites):
        pytest.skip("gather or all its call sites are in VAD_HOST_OPS")
    check_call("gather", device, args, kwargs, device_error)
