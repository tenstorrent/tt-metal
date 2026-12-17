# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``div`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_div.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:154 x2
    pytest.param(
        ["tt_point_sampling.py:154"],
        (
            T(
                (1, 6, 400, 200),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-19130.916015625,
                high=19130.916015625,
                mean=-1.442e-06,
                std=6038.0,
            ),
            T(
                (1, 6, 400, 200),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=9.999999747378752e-06,
                high=29.700000762939453,
                mean=5.56,
                std=7.798,
            ),
        ),
        {},
        None,
        id="tt_point_sampling_154",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:154 x2
    pytest.param(
        ["tt_point_sampling.py:154"],
        (
            T(
                (1, 6, 400, 200),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1913091584.0,
                high=1578487296.0,
                mean=-139000000.0,
                std=403700000.0,
            ),
            T((1, 6, 1, 200), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[384.0, 640.0]),
        ),
        {},
        "ttnn.experimental.quasar binary op DIV is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_point_sampling_154_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:117 x2
    pytest.param(
        ["tt_utils.py:117"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.1533203125,
                high=0.81640625,
                mean=0.4999,
                std=0.1347,
            ),
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.18359375,
                high=0.84765625,
                mean=0.5006,
                std=0.1351,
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
                low=0.2236328125,
                high=0.84765625,
                mean=0.516,
                std=0.1294,
            ),
            T(
                (1, 300, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.15234375,
                high=0.77734375,
                mean=0.4844,
                std=0.1297,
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
                low=0.040283203125,
                high=0.96484375,
                mean=0.5216,
                std=0.1732,
            ),
            T(
                (1, 2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.03515625,
                high=0.9609375,
                mean=0.4788,
                std=0.1735,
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
                low=0.1533203125,
                high=0.84765625,
                mean=0.5052,
                std=0.1331,
            ),
            T(
                (1, 300, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.15234375,
                high=0.84765625,
                mean=0.4952,
                std=0.1335,
            ),
        ),
        {},
        None,
        id="tt_utils_117_4",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:125 x2, models/experimental/vad/quasar/tt/tt_utils.py:126 x2
    pytest.param(
        ["tt_utils.py:125", "tt_utils.py:126"],
        (
            T(
                (1, 100, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=0.50390625,
                high=1.5234375,
                mean=0.8396,
                std=0.1777,
            ),
            2,
        ),
        {},
        None,
        id="tt_utils_125",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:30 x2
    pytest.param(
        ["tt_nms_free_coder.py:30"],
        (
            T(
                (1, 1, 1, 100),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=20,
                high=2900,
                unique=True,
            ),
            10,
        ),
        {"rounding_mode": "floor"},
        "ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE",
        id="tt_nms_free_coder_30",
    ),
    # models/experimental/vad/quasar/tt/tt_nms_free_coder.py:30 x2
    pytest.param(
        ["tt_nms_free_coder.py:30"],
        (
            T(
                (1, 1, 1, 50),
                ttnn.DataType.INT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2,
                high=299,
                unique=True,
            ),
            3,
        ),
        {"rounding_mode": "floor"},
        "ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE",
        id="tt_nms_free_coder_30_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_div(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "div" in HOST_OPS or all(f"div@{site}" in HOST_OPS for site in sites):
        pytest.skip("div or all its call sites are in VAD_HOST_OPS")
    check_call("div", device, args, kwargs, device_error)
