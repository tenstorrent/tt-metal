# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``gt`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_gt.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:152 x2
    pytest.param(
        ["tt_point_sampling.py:152"],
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
        id="tt_point_sampling_152",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:155 x2
    pytest.param(
        ["tt_point_sampling.py:155"],
        (
            T(
                (1, 6, 400, 200),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2989205.5,
                high=2466386.5,
                mean=-269300.0,
                std=663700.0,
            ),
            0.0,
        ),
        {},
        None,
        id="tt_point_sampling_155",
    ),
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:159 x2
    pytest.param(
        ["tt_point_sampling.py:159"],
        (
            T(
                (1, 6, 400, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            1.5,
        ),
        {},
        None,
        id="tt_point_sampling_159",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:223 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:223"],
        (
            T(
                (6, 1, 10000, 1),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0, 3.0, 4.0],
            ),
            0.0,
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_223",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:162 x2
    pytest.param(
        ["tt_mha.py:162"],
        (
            T((1, 181800), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0, 2.0]),
            0.0,
        ),
        {},
        None,
        id="tt_mha_162",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:162 x2
    pytest.param(
        ["tt_mha.py:162"],
        (
            T((1, 300), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            0.0,
        ),
        {},
        None,
        id="tt_mha_162_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:162 x2
    pytest.param(
        ["tt_mha.py:162"],
        (
            T((1, 100), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0]),
            0.0,
        ),
        {},
        None,
        id="tt_mha_162_3",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_gt(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "gt" in HOST_OPS or all(f"gt@{site}" in HOST_OPS for site in sites):
        pytest.skip("gt or all its call sites are in VAD_HOST_OPS")
    check_call("gt", device, args, kwargs, device_error)
