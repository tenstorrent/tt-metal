# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B form for Refinement 6 (run under run_safe_pytest.sh --profile): g6_to_layout then stock
ttnn.to_layout on the same input, ROW_MAJOR bf16 -> TILE bfloat8_b, in one profiler session.
The CSV's rows alternate g6 (GenericOp) / stock (TilizeWithValPadding...)."""

import pytest
import torch
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 1, 1, 256), id="c16-panoptic"),
        pytest.param((1, 1, 32, 256), id="q3"),
        pytest.param((1, 1, 1024, 512), id="w16-h1024"),
        pytest.param((1, 2, 70, 208), id="w7-ragged"),
        pytest.param((4, 1, 96, 32), id="w1"),
    ],
)
def test_ab_row_major_to_bf8b(device, shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tt_x = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    g6 = g6_to_layout(tt_x, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    stock = ttnn.to_layout(tt_x, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    ttnn.synchronize_device(device)
    assert g6.dtype == stock.dtype and g6.padded_shape == stock.padded_shape
