# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``split`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_split.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_transformer.py:359 x2
    pytest.param(
        ["tt_transformer.py:359"],
        (
            T(
                (300, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.40625,
                high=4.5,
                mean=-0.0007483,
                std=0.9975,
            ),
            256,
        ),
        {"dim": 1},
        None,
        id="tt_transformer_359",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:372 x2
    pytest.param(
        ["tt_transformer.py:372"],
        (
            T(
                (2000, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.8125,
                high=7.25,
                mean=-0.01371,
                std=1.41,
            ),
            256,
        ),
        {"dim": 1},
        None,
        id="tt_transformer_372",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:123 x2
    pytest.param(
        ["tt_utils.py:123"],
        (
            T(
                (1, 100, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.4762,
                std=0.271,
            ),
            (
                1,
                1,
                1,
                1,
            ),
            2,
        ),
        {},
        None,
        id="tt_utils_123",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_split(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "split" in HOST_OPS or all(f"split@{site}" in HOST_OPS for site in sites):
        pytest.skip("split or all its call sites are in VAD_HOST_OPS")
    check_call("split", device, args, kwargs, device_error)
