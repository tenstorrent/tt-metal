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
    "shape, memory_config",
    [
        pytest.param((1, 1, 1, 256), ttnn.DRAM_MEMORY_CONFIG, id="c16-panoptic"),
        pytest.param((1, 1, 32, 256), ttnn.DRAM_MEMORY_CONFIG, id="q3"),
        pytest.param((1, 1, 1024, 512), ttnn.DRAM_MEMORY_CONFIG, id="w16-h1024"),
        pytest.param((1, 2, 70, 208), ttnn.DRAM_MEMORY_CONFIG, id="w7-ragged"),
        pytest.param((4, 1, 96, 32), ttnn.DRAM_MEMORY_CONFIG, id="w1"),
        pytest.param((3, 1, 1000, 200), ttnn.L1_MEMORY_CONFIG, id="w7-l1-ragged"),
    ],
)
def test_ab_row_major_to_bf8b(device, shape, memory_config):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tt_x = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    g6 = g6_to_layout(tt_x, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    stock = ttnn.to_layout(tt_x, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    ttnn.synchronize_device(device)
    assert g6.dtype == stock.dtype and g6.padded_shape == stock.padded_shape
