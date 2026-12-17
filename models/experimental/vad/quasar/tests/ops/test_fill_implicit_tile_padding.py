# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``fill_implicit_tile_padding`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_fill_implicit_tile_padding.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_utils.py:17 x2
    pytest.param(
        ["tt_utils.py:17"],
        (
            T(
                (160000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=3.921875,
                mean=0.03021,
                std=0.8814,
            ),
            0.0,
        ),
        {},
        None,
        id="tt_utils_17",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:17 x2
    pytest.param(
        ["tt_utils.py:17"],
        (
            T(
                (147456, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.34375,
                high=2.46875,
                mean=0.02603,
                std=0.5367,
            ),
            0.0,
        ),
        {},
        None,
        id="tt_utils_17_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:17 x2
    pytest.param(
        ["tt_utils.py:17"],
        (
            T(
                (2400, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.078125,
                high=3.609375,
                mean=0.01937,
                std=0.8163,
            ),
            0.0,
        ),
        {},
        None,
        id="tt_utils_17_3",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:17 x2
    pytest.param(
        ["tt_utils.py:17"],
        (
            T(
                (16000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.59375,
                high=5.0,
                mean=0.03903,
                std=0.9926,
            ),
            0.0,
        ),
        {},
        None,
        id="tt_utils_17_4",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_fill_implicit_tile_padding(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "fill_implicit_tile_padding" in HOST_OPS or all(
        f"fill_implicit_tile_padding@{site}" in HOST_OPS for site in sites
    ):
        pytest.skip("fill_implicit_tile_padding or all its call sites are in VAD_HOST_OPS")
    check_call("fill_implicit_tile_padding", device, args, kwargs, device_error)
