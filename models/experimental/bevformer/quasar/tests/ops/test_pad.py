# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``pad`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_pad.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_resnet.py:1165 x12
    pytest.param(
        ["tt_resnet.py:1165"],
        (
            T(
                (1, 1, 1484800, 3),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-81.5,
                high=83.5,
                mean=0.3357,
                std=19.42,
            ),
            [
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    5,
                ),
            ],
            0.0,
        ),
        {},
        None,
        id="tt_resnet_1165",
    ),
    # models/experimental/bevformer/quasar/tt/tt_head.py:105 x2
    pytest.param(
        ["tt_head.py:105"],
        (
            T(
                (1, 1, 900, 3),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=-0.4515,
                std=21.88,
            ),
            [
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    7,
                ),
            ],
            0.0,
        ),
        {},
        None,
        id="tt_head_105",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:201 x2
    pytest.param(
        ["tt_nms_free_coder.py:201"],
        (
            T(
                (1, 1, 1, 9000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
            ),
            [
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    216,
                ),
            ],
            float("-inf"),
        ),
        {},
        None,
        id="tt_nms_free_coder_201",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:71 x2
    pytest.param(
        ["tt_nms_free_coder.py:71"],
        (
            T(
                (1, 1, 9000, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.3291015625,
                high=1.2861328125,
                mean=0.1136,
                std=0.3979,
            ),
            [
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    24,
                ),
                (
                    0,
                    31,
                ),
            ],
            0.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_71",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:230 x2
    pytest.param(
        ["tt_nms_free_coder.py:230"],
        (
            T(
                (1, 1, 1, 300),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.74609375,
                high=1.2861328125,
                mean=0.8626,
                std=0.1005,
            ),
            [
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    20,
                ),
            ],
            float("-inf"),
        ),
        {},
        None,
        id="tt_nms_free_coder_230",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:71 x2
    pytest.param(
        ["tt_nms_free_coder.py:71"],
        (
            T(
                (1, 1, 900, 10),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.41107940673828,
                high=49.915035247802734,
                mean=-0.2387,
                std=12.0,
            ),
            [
                (
                    0,
                    0,
                ),
                (
                    0,
                    0,
                ),
                (
                    0,
                    28,
                ),
                (
                    0,
                    22,
                ),
            ],
            0.0,
        ),
        {},
        None,
        id="tt_nms_free_coder_71_2",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_pad(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "pad" in HOST_OPS or all(f"pad@{site}" in HOST_OPS for site in sites):
        pytest.skip("pad or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("pad", device, args, kwargs, device_error)
