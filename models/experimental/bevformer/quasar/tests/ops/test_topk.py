# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``topk`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_topk.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:190 x2, models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:280 x2
    pytest.param(
        ["tt_nms_free_coder.py:190", "tt_nms_free_coder.py:280"],
        (
            T(
                (1, 1, 1, 9000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.328125,
                high=1.2890625,
                mean=0.1136,
                std=0.398,
            ),
        ),
        {"k": 300, "dim": -1},
        None,
        id="tt_nms_free_coder_190",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_topk(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "topk" in HOST_OPS or all(f"topk@{site}" in HOST_OPS for site in sites):
        pytest.skip("topk or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("topk", device, args, kwargs, device_error)
