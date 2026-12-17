# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``le`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_le.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:954 x2
    pytest.param(
        ["tt_head.py:954"],
        (
            T(
                (1, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.369140625,
                high=0.62109375,
                mean=0.5001,
                std=0.05348,
            ),
            0.5,
        ),
        {},
        None,
        id="tt_head_954",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1006 x2
    pytest.param(
        ["tt_head.py:1006"],
        (
            T(
                (1, 1800, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.001953125,
                high=0.8984375,
                mean=0.3418,
                std=0.1454,
            ),
            0.2,
        ),
        {},
        None,
        id="tt_head_1006",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1048 x2
    pytest.param(
        ["tt_head.py:1048"],
        (
            T(
                (1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.58984375,
                high=0.80859375,
                mean=0.6881,
                std=0.04364,
            ),
            0.0,
        ),
        {},
        None,
        id="tt_head_1048",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:1048 x2
    pytest.param(
        ["tt_head.py:1048"],
        (
            T(
                (1, 100),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.369140625,
                high=0.62109375,
                mean=0.5001,
                std=0.05348,
            ),
            0.0,
        ),
        {},
        None,
        id="tt_head_1048_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:55 x2
    pytest.param(
        ["tt_nms_free_coder.py:55"],
        (
            T(
                (1, 100, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0625,
                high=9.5,
                mean=0.275,
                std=4.171,
            ),
            20,
        ),
        {},
        None,
        id="tt_nms_free_coder_55",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:55 x2
    pytest.param(
        ["tt_nms_free_coder.py:55"],
        (
            T(
                (1, 100, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-16.875,
                high=15.75,
                mean=0.2044,
                std=7.57,
            ),
            35,
        ),
        {},
        None,
        id="tt_nms_free_coder_55_2",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:55 x2
    pytest.param(
        ["tt_nms_free_coder.py:55"],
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
            10.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_55_3",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:55 x4
    pytest.param(
        ["tt_nms_free_coder.py:55"],
        (
            T(
                (1, 50, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-13.798828125,
                high=-6.9140625,
                mean=-11.3,
                std=1.444,
            ),
            20,
        ),
        {},
        None,
        id="tt_nms_free_coder_55_4",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:55 x4
    pytest.param(
        ["tt_nms_free_coder.py:55"],
        (
            T(
                (1, 50, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-22.32421875,
                high=4.8046875,
                mean=-10.39,
                std=6.659,
            ),
            35,
        ),
        {},
        None,
        id="tt_nms_free_coder_55_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_le(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "le" in HOST_OPS or all(f"le@{site}" in HOST_OPS for site in sites):
        pytest.skip("le or all its call sites are in VAD_HOST_OPS")
    check_call("le", device, args, kwargs, device_error)
