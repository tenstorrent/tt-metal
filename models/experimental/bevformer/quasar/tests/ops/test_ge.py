# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``ge`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_ge.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:209 x10
    pytest.param(
        ["tt_nms_free_coder.py:209"],
        (
            T(
                (1, 1, 288, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
                specials=[float("-inf")],
                special_share=0.02344,
            ),
            T(
                (1, 32, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.7351646423339844,
                high=0.75775146484375,
                mean=0.7465,
                std=0.006835,
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op GE is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B",
        id="tt_nms_free_coder_209",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:217 x10
    pytest.param(
        ["tt_nms_free_coder.py:217"],
        (
            T(
                (1, 32, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=275.0,
                high=337.0,
                mean=304.5,
                std=19.01,
                integral=True,
            ),
            300.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_217",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:317 x4
    pytest.param(
        ["tt_nms_free_coder.py:317"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.32194900512695,
                mean=5.007,
                std=25.4,
            ),
            -61.2,
        ),
        {},
        None,
        id="tt_nms_free_coder_317",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:317 x2
    pytest.param(
        ["tt_nms_free_coder.py:317"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-4.705511093139648,
                high=2.858583450317383,
                mean=-0.8945,
                std=2.009,
            ),
            -10.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_317_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_ge(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "ge" in HOST_OPS or all(f"ge@{site}" in HOST_OPS for site in sites):
        pytest.skip("ge or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("ge", device, args, kwargs, device_error)
