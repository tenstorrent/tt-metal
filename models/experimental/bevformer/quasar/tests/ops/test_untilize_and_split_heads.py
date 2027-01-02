# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``untilize_and_split_heads`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_untilize_and_split_heads.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_temporal_self_attention.py:218 x2
    pytest.param(
        ["tt_temporal_self_attention.py:218"],
        (
            T(
                (1, 80000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.25,
                high=6.875,
                mean=0.1021,
                std=1.449,
            ),
            8,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_temporal_self_attention_218",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:248 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:248"],
        (
            T(
                (6, 30825, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.25,
                high=10.3125,
                mean=0.1239,
                std=2.416,
            ),
            8,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_248",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:248 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:248"],
        (
            T(
                (1, 40000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.625,
                high=4.90625,
                mean=0.05484,
                std=0.9885,
            ),
            8,
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_ms_deformable_attention_248_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_untilize_and_split_heads(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "untilize_and_split_heads" in HOST_OPS or all(f"untilize_and_split_heads@{site}" in HOST_OPS for site in sites):
        pytest.skip("untilize_and_split_heads or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("untilize_and_split_heads", device, args, kwargs, device_error)
