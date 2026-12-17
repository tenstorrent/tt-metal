# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``expand`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_expand.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_transformer.py:361 x2, models/experimental/vad/quasar/tt/tt_transformer.py:364 x2
    pytest.param(
        ["tt_transformer.py:361", "tt_transformer.py:364"],
        (
            T(
                (1, 300, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=4.09375,
                mean=0.0004469,
                std=0.9976,
            ),
            (
                1,
                -1,
                -1,
            ),
        ),
        {},
        None,
        id="tt_transformer_361",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:374 x2, models/experimental/vad/quasar/tt/tt_transformer.py:378 x2
    pytest.param(
        ["tt_transformer.py:374", "tt_transformer.py:378"],
        (
            T(
                (1, 2000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.65625,
                high=7.25,
                mean=-0.01248,
                std=1.416,
            ),
            (
                1,
                -1,
                -1,
            ),
        ),
        {},
        None,
        id="tt_transformer_374",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_expand(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "expand" in HOST_OPS or all(f"expand@{site}" in HOST_OPS for site in sites):
        pytest.skip("expand or all its call sites are in VAD_HOST_OPS")
    check_call("expand", device, args, kwargs, device_error)
