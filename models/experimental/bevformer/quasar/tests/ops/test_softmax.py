# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``softmax`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_softmax.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:85 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:85"],
        (
            T(
                (640000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-20.25,
                high=19.625,
                mean=-0.07482,
                std=4.043,
            ),
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_ms_deformable_attention_85",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:539 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:539"],
        (
            T(
                (6, 80128, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.75,
                high=8.125,
                mean=-0.1617,
                std=1.824,
            ),
        ),
        {"dim": -1},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_ms_deformable_attention_539",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:85 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:85"],
        (
            T(
                (7200, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.734375,
                high=9.375,
                mean=2.845e-05,
                std=0.7544,
            ),
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_ms_deformable_attention_85_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_softmax(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "softmax" in HOST_OPS or all(f"softmax@{site}" in HOST_OPS for site in sites):
        pytest.skip("softmax or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("softmax", device, args, kwargs, device_error)
