# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``fill`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_fill.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:128 x1
    pytest.param(
        ["tt_ms_deformable_attention.py:128"],
        (
            T((1,), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[1170563072]),
            40000,
        ),
        {
            "output_tensor": T(
                (1,), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[1170563072]
            )
        },
        None,
        id="tt_ms_deformable_attention_128",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:128 x1
    pytest.param(
        ["tt_ms_deformable_attention.py:128"],
        (
            T((1,), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[1066614727]),
            900,
        ),
        {
            "output_tensor": T(
                (1,), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, ttnn.DRAM_MEMORY_CONFIG, choices=[1066614727]
            )
        },
        None,
        id="tt_ms_deformable_attention_128_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_fill(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "fill" in HOST_OPS or all(f"fill@{site}" in HOST_OPS for site in sites):
        pytest.skip("fill or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("fill", device, args, kwargs, device_error)
