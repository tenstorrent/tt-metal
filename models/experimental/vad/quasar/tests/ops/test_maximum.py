# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``maximum`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_maximum.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:154 x2
    pytest.param(
        ["tt_point_sampling.py:154"],
        (
            T(
                (1, 6, 400, 200),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-29.700000762939453,
                high=29.700000762939453,
                mean=1.168e-08,
                std=13.54,
            ),
            1e-05,
        ),
        {},
        None,
        id="tt_point_sampling_154",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_maximum(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "maximum" in HOST_OPS or all(f"maximum@{site}" in HOST_OPS for site in sites):
        pytest.skip("maximum or all its call sites are in VAD_HOST_OPS")
    check_call("maximum", device, args, kwargs, device_error)
