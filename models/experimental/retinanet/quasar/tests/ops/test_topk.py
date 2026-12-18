# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``topk`` call of RetinaNet (RetinaNet 1x3x512x512, RETINANET_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/retinanet/quasar/tests/ops/test_topk.py
"""

import pytest

import ttnn
from models.experimental.retinanet.quasar.tests.ops.op_check import T, check_call
from models.experimental.retinanet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:150 x2
    pytest.param(
        ["tt_postprocess.py:150"],
        (
            T(
                (1, 1, 7, 479232),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-59.25,
                high=-4.84375,
                mean=-25.32,
                std=7.053,
            ),
            1000,
        ),
        {"dim": -1, "largest": True, "sorted": True},
        None,
        id="tt_postprocess_150",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:157 x2
    pytest.param(
        ["tt_postprocess.py:157"],
        (
            T(
                (1, 1, 1, 7000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-9.8125,
                high=-4.84375,
                mean=-8.775,
                std=0.9245,
            ),
            1000,
        ),
        {"dim": -1, "largest": True, "sorted": True},
        None,
        id="tt_postprocess_157",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:150 x2
    pytest.param(
        ["tt_postprocess.py:150"],
        (
            T(
                (1, 1, 2, 419328),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-53.5,
                high=-4.375,
                mean=-22.91,
                std=7.023,
            ),
            1000,
        ),
        {"dim": -1, "largest": True, "sorted": True},
        None,
        id="tt_postprocess_150_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:157 x2
    pytest.param(
        ["tt_postprocess.py:157"],
        (
            T(
                (1, 1, 1, 2000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-8.5,
                high=-4.375,
                mean=-7.63,
                std=0.6361,
            ),
            1000,
        ),
        {"dim": -1, "largest": True, "sorted": True},
        None,
        id="tt_postprocess_157_2",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:150 x2
    pytest.param(
        ["tt_postprocess.py:150"],
        (
            T(
                (1, 1, 1, 209664),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-58.5,
                high=-3.40625,
                mean=-23.86,
                std=8.384,
            ),
            1000,
        ),
        {"dim": -1, "largest": True, "sorted": True},
        None,
        id="tt_postprocess_150_3",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:150 x2
    pytest.param(
        ["tt_postprocess.py:150"],
        (
            T(
                (1, 1, 1, 52416),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-54.5,
                high=-4.59375,
                mean=-21.26,
                std=6.901,
            ),
            1000,
        ),
        {"dim": -1, "largest": True, "sorted": True},
        None,
        id="tt_postprocess_150_4",
    ),
    # models/experimental/retinanet/quasar/tt/tt_postprocess.py:150 x2
    pytest.param(
        ["tt_postprocess.py:150"],
        (
            T(
                (1, 1, 1, 13104),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-51.5,
                high=-4.09375,
                mean=-16.37,
                std=5.97,
            ),
            1000,
        ),
        {"dim": -1, "largest": True, "sorted": True},
        None,
        id="tt_postprocess_150_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_topk(device, sites, args, kwargs, device_error):
    # A call with a site not in RETINANET_HOST_OPS still runs on the device in the model.
    if "topk" in HOST_OPS or all(f"topk@{site}" in HOST_OPS for site in sites):
        pytest.skip("topk or all its call sites are in RETINANET_HOST_OPS")
    check_call("topk", device, args, kwargs, device_error)
