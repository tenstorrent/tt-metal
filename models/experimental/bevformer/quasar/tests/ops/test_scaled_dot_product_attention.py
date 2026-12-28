# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``scaled_dot_product_attention`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_scaled_dot_product_attention.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:76 x2
    pytest.param(
        ["tt_decoder.py:76"],
        (
            T(
                (1, 8, 900, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.4921875,
                high=4.3125,
                mean=0.003414,
                std=0.3281,
            ),
            T(
                (1, 8, 900, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.59375,
                high=26.625,
                mean=0.0205,
                std=1.865,
            ),
            T(
                (1, 8, 900, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.78125,
                high=3.0,
                mean=-0.0003712,
                std=0.7157,
            ),
        ),
        {
            "is_causal": False,
            "scale": 1.0,
            "program_config": ttnn.SDPAProgramConfig(
                ccl_row_sdpa_start_x=None,
                compute_with_storage_grid_size=ttnn.CoreCoord.from_json('{"x":2,"y":1}'),
                exp_approx_mode=False,
                k_chunk_size=256,
                k_splits=1,
                matmul_math_fidelity=None,
                max_cores_per_head_batch=16,
                min_blocked_pack_tiles=None,
                q_chunk_size=128,
                segmented_accumulation=False,
                streaming_fp32_dest=False,
                sub_core_grids=None,
            ),
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        None,
        id="tt_decoder_76",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_scaled_dot_product_attention(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "scaled_dot_product_attention" in HOST_OPS or all(
        f"scaled_dot_product_attention@{site}" in HOST_OPS for site in sites
    ):
        pytest.skip("scaled_dot_product_attention or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("scaled_dot_product_attention", device, args, kwargs, device_error)
