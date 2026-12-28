# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``split_query_key_value_and_split_heads`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_split_query_key_value_and_split_heads.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_decoder.py:69 x2
    pytest.param(
        ["tt_decoder.py:69"],
        (
            T(
                (1, 900, 768),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-7.59375,
                high=26.625,
                mean=0.007849,
                std=1.169,
            ),
        ),
        {"num_heads": 8, "transpose_key": False, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_decoder_69",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_split_query_key_value_and_split_heads(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "split_query_key_value_and_split_heads" in HOST_OPS or all(
        f"split_query_key_value_and_split_heads@{site}" in HOST_OPS for site in sites
    ):
        pytest.skip("split_query_key_value_and_split_heads or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("split_query_key_value_and_split_heads", device, args, kwargs, device_error)
