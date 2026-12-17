# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``sharded_to_interleaved`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_sharded_to_interleaved.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_backbone.py:55 x3
    pytest.param(
        ["tt_backbone.py:55"],
        (
            T(
                (1, 1, 368640, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=0.298828125,
                mean=0.05599,
                std=0.08299,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_backbone_55",
    ),
    # models/experimental/vad/quasar/tt/tt_vad.py:202 x3
    pytest.param(
        ["tt_vad.py:202"],
        (
            T(
                (1, 1, 1440, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.765625,
                high=4.40625,
                mean=-0.05426,
                std=1.382,
            ),
            ttnn.DRAM_MEMORY_CONFIG,
        ),
        {},
        None,
        id="tt_vad_202",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_sharded_to_interleaved(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "sharded_to_interleaved" in HOST_OPS or all(f"sharded_to_interleaved@{site}" in HOST_OPS for site in sites):
        pytest.skip("sharded_to_interleaved or all its call sites are in VAD_HOST_OPS")
    check_call("sharded_to_interleaved", device, args, kwargs, device_error)
