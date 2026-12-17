# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``embedding`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_embedding.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_head.py:46 x1, models/experimental/vad/quasar/tt/tt_head.py:51 x1
    pytest.param(
        ["tt_head.py:46", "tt_head.py:51"],
        (
            T(
                (100,),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.L1_MEMORY_CONFIG,
                low=0.0,
                high=99.0,
                mean=49.5,
                std=29.01,
                integral=True,
            ),
        ),
        {
            "weight": T(
                (100, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.875,
                high=3.71875,
                mean=-0.004816,
                std=0.9979,
            ),
            "layout": ttnn.Layout.TILE,
        },
        None,
        id="tt_head_46",
    ),
    # models/experimental/vad/quasar/tt/tt_sca_rebatch_plan.py:329 x2
    pytest.param(
        ["tt_sca_rebatch_plan.py:329"],
        (
            T(
                (1, 1, 1, 18432),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=5247,
                high=59999,
                unique=False,
            ),
            T(
                (1, 1, 60000, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-10.0,
                high=10.0,
                mean=-2.8,
                std=6.723,
            ),
        ),
        {},
        None,
        id="tt_sca_rebatch_plan_329",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:80 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:80"],
        (
            T(
                (1, 1, 1, 18432),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=9999,
                unique=False,
            ),
            T(
                (1, 1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.0,
                high=5.625,
                mean=-4.56e-07,
                std=0.9998,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_spatial_cross_attention_80",
    ),
    # models/experimental/vad/quasar/tt/tt_spatial_cross_attention.py:112 x4
    pytest.param(
        ["tt_spatial_cross_attention.py:112"],
        (
            T(
                (1, 1, 1, 10000),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=18431,
                unique=False,
            ),
            T(
                (1, 1, 18432, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.875,
                high=4.34375,
                mean=0.0392,
                std=0.7012,
            ),
        ),
        {"layout": ttnn.Layout.ROW_MAJOR},
        None,
        id="tt_spatial_cross_attention_112",
    ),
    # models/experimental/vad/quasar/tt/tt_head.py:764 x2, models/experimental/vad/quasar/tt/tt_head.py:945 x2
    pytest.param(
        ["tt_head.py:764", "tt_head.py:945"],
        (
            T(
                (100,),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=3,
                high=1986,
                unique=True,
            ),
            T(
                (2000, 2),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.037841796875,
                high=0.96484375,
                mean=0.5045,
                std=0.1725,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_head_764",
    ),
    # models/experimental/vad/quasar/tt/tt_transformer.py:209 x1
    pytest.param(
        ["tt_transformer.py:209"],
        (
            T(
                (1, 1, 1, 10000),
                ttnn.DataType.UINT32,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0,
                high=9999,
                unique=False,
            ),
            T(
                (1, 1, 10000, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.28125,
                high=5.03125,
                mean=2.682e-06,
                std=0.9999,
            ),
        ),
        {"layout": ttnn.Layout.TILE},
        None,
        id="tt_transformer_209",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_embedding(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "embedding" in HOST_OPS or all(f"embedding@{site}" in HOST_OPS for site in sites):
        pytest.skip("embedding or all its call sites are in VAD_HOST_OPS")
    check_call("embedding", device, args, kwargs, device_error)
