# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``subtract`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_subtract.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:319 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:319"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=9885.0,
                mean=3843.0,
                std=3229.0,
                integral=True,
            ),
            1.0,
        ),
        {},
        None,
        id="tt_spatial_cross_attention_319",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:355 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:355"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.0, 1.0, 2.0],
            ),
            T((1, 1, 6, 40000), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_spatial_cross_attention_355",
    ),
    # models/experimental/bevformer/quasar/tt/tt_spatial_cross_attention.py:356 x2
    pytest.param(
        ["tt_spatial_cross_attention.py:356"],
        (
            T(
                (1, 1, 6, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.0,
                high=57273.0,
                mean=28880.0,
                std=17560.0,
                integral=True,
            ),
            T(
                (1, 1, 1, 40000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[10015.0, 20031.0, 30047.0, 40063.0, 50079.0, 60095.0],
            ),
        ),
        {},
        "ttnn.experimental.quasar binary op SUB is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B",
        id="tt_spatial_cross_attention_356",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:194 x2
    pytest.param(
        ["tt_nms_free_coder.py:194"],
        (
            T((1, 1, 1, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.74609375]),
            T(
                (1, 1, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                choices=[0.01165771484375],
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_194",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:279 x2
    pytest.param(
        ["tt_nms_free_coder.py:279"],
        (
            T(
                (1, 1, 1, 9000),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.330078125,
                high=1.2880859375,
                mean=0.1134,
                std=0.3983,
            ),
            T((1, 1, 1, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.7470703125]),
        ),
        {},
        "ttnn.experimental.quasar binary op SUB is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B",
        id="tt_nms_free_coder_279",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:85 x4
    pytest.param(
        ["tt_nms_free_coder.py:85"],
        (
            T(
                (1, 1, 9024, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.330078125,
                high=1.2880859375,
                mean=0.003533,
                std=0.07302,
            ),
            T(
                (1, 1, 9024, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.328125,
                high=1.2890625,
                mean=0.003533,
                std=0.07301,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_85",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:85 x4
    pytest.param(
        ["tt_nms_free_coder.py:85"],
        (
            T(
                (1, 1, 928, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.41082763671875,
                high=49.91508102416992,
                mean=-0.0725,
                std=6.607,
            ),
            T(
                (1, 1, 928, 32),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-50.5,
                high=50.0,
                mean=-0.07267,
                std=6.607,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_85_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_nms_free_coder.py:344 x2
    pytest.param(
        ["tt_nms_free_coder.py:344"],
        (
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=-4.705520153045654,
                high=2.8585433959960938,
                mean=-0.8911,
                std=2.011,
            ),
            T(
                (1, 300, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                ttnn.L1_MEMORY_CONFIG,
                low=0.03855586051940918,
                high=0.522590160369873,
                mean=0.1989,
                std=0.08463,
            ),
        ),
        {},
        None,
        id="tt_nms_free_coder_344",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_subtract(device, sites, args, kwargs, device_error):
    if "subtract" in HOST_OPS or any(f"subtract@{site}" in HOST_OPS for site in sites):
        pytest.skip("subtract or its call site is in BEVFORMER_HOST_OPS")
    check_call("subtract", device, args, kwargs, device_error)
