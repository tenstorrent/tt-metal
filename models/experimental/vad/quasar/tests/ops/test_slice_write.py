# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``slice_write`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_slice_write.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:99 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:99"],
        (
            T((1, 6, 1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            T(
                (1, 6, 3072, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.875,
                high=4.34375,
                mean=0.0392,
                std=0.7012,
            ),
            [0, 0, 3071, 0],
            [1, 6, 3072, 256],
            [1, 1, 1, 1],
        ),
        {},
        None,
        id="tt_spatial_cross_attention_99",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_slice_write(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "slice_write" in HOST_OPS or all(f"slice_write@{site}" in HOST_OPS for site in sites):
        pytest.skip("slice_write or all its call sites are in VAD_HOST_OPS")
    check_call("slice_write", device, args, kwargs, device_error)
