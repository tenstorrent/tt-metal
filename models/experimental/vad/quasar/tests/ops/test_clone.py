# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``clone`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_clone.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:277 x3
    pytest.param(
        ["tt_head.py:277"],
        (T((1, 1800, 2), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),),
        {},
        None,
        id="tt_head_277",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:277 x3
    pytest.param(
        ["tt_head.py:277"],
        (T((1800, 1, 256), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),),
        {},
        None,
        id="tt_head_277_2",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:277 x3
    pytest.param(
        ["tt_head.py:277"],
        (T((1800, 1, 2), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[1.0]),),
        {},
        None,
        id="tt_head_277_3",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:277 x3
    pytest.param(
        ["tt_head.py:277"],
        (T((1800, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),),
        {},
        None,
        id="tt_head_277_4",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:277 x5
    pytest.param(
        ["tt_head.py:277"],
        (T((1, 1, 2), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),),
        {},
        None,
        id="tt_head_277_5",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:248 x2
    pytest.param(
        ["tt_transformer.py:248"],
        (
            T(
                (1, 18),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.171875,
                high=1.5390625,
                mean=-0.03147,
                std=0.8836,
            ),
        ),
        {},
        None,
        id="tt_transformer_248",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:416 x2
    pytest.param(
        ["tt_head.py:416"],
        (
            T(
                (1, 300, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.166015625,
                high=0.81640625,
                mean=0.5107,
                std=0.1344,
            ),
        ),
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        None,
        id="tt_head_416",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:491 x2
    pytest.param(
        ["tt_head.py:491"],
        (
            T(
                (1, 100, 20, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.5045,
                std=0.1725,
            ),
        ),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        None,
        id="tt_head_491",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_clone(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "clone" in HOST_OPS or all(f"clone@{site}" in HOST_OPS for site in sites):
        pytest.skip("clone or all its call sites are in VAD_HOST_OPS")
    check_call("clone", device, args, kwargs, device_error)
