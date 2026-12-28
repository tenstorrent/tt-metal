# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``fill_implicit_tile_padding`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_fill_implicit_tile_padding.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:84 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:84"],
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
            0.0,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_84",
    ),
    # models/experimental/bevformer/quasar/tt/tt_ms_deformable_attention.py:84 x2
    pytest.param(
        ["tt_ms_deformable_attention.py:84"],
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
            0.0,
        ),
        {},
        None,
        id="tt_ms_deformable_attention_84_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_fill_implicit_tile_padding(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "fill_implicit_tile_padding" in HOST_OPS or all(
        f"fill_implicit_tile_padding@{site}" in HOST_OPS for site in sites
    ):
        pytest.skip("fill_implicit_tile_padding or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("fill_implicit_tile_padding", device, args, kwargs, device_error)
