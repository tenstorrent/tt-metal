# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 6: forms that must give stock ttnn.to_layout's output exactly.

- Same-layout target: stock returns its input (same buffer, no program, dtype / memory_config
  ignored); so does g6_to_layout. Forms of Qwen3.8-27B ([1,128,5120] TILE -> TILE) and FLUX.2-dev
  ([1,1024,1024,3] TILE -> TILE) plus ROW_MAJOR -> ROW_MAJOR and the ignored keywords.
- ROW_MAJOR bf16 -> TILE bfloat8_b (Panoptic-DeepLab [1,1,1,256], DRAM interleaved): bit-identical to
  stock, padding included, for rows 1..32 tiles wide (bfp8_pack_precise_for).
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _device_ops(fn):
    """Names of the device operations `fn` dispatches."""
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    out = fn()
    graph = ttnn.graph.end_graph_capture()
    ops = [
        n["params"].get("name", "")
        for n in graph
        if n.get("node_type") == "function_start" and "DeviceOperation" in n["params"].get("name", "")
    ]
    return out, ops


@pytest.mark.parametrize(
    "shape, layout, dtype, kwargs",
    [
        pytest.param((1, 128, 5120), ttnn.TILE_LAYOUT, ttnn.bfloat16, {}, id="qwen-tile"),
        pytest.param((1, 1024, 1024, 3), ttnn.TILE_LAYOUT, ttnn.bfloat16, {}, id="flux-tile"),
        pytest.param((1, 1, 64, 70), ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, {}, id="row-major"),
        pytest.param((1, 2, 64, 96), ttnn.TILE_LAYOUT, ttnn.bfloat8_b, {}, id="bf8b-tile"),
        pytest.param((1, 1, 32, 64), ttnn.TILE_LAYOUT, ttnn.bfloat16, {"dtype": ttnn.bfloat8_b}, id="dtype-ignored"),
        pytest.param((1, 1, 32, 64), ttnn.TILE_LAYOUT, ttnn.bfloat16, {"memory_config": L1}, id="memcfg-ignored"),
    ],
)
def test_same_layout_returns_input(device, shape, layout, dtype, kwargs):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tt_x = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=DRAM)
    out, ops = _device_ops(lambda: g6_to_layout(tt_x, layout, **kwargs))
    assert ops == []
    stock = ttnn.to_layout(tt_x, layout, **kwargs)
    assert out.buffer_address() == stock.buffer_address() == tt_x.buffer_address()
    assert out.shape == stock.shape and out.padded_shape == stock.padded_shape
    assert out.dtype == stock.dtype and out.layout == stock.layout
    assert out.memory_config() == stock.memory_config()
    assert out.tensor_topology() == stock.tensor_topology()


@pytest.mark.parametrize(
    "shape, memory_config",
    [
        pytest.param((1, 1, 1, 256), DRAM, id="c16-panoptic"),
        pytest.param((1, 1, 1, 256), L1, id="c16-l1"),
        pytest.param((1, 1, 32, 256), DRAM, id="q3"),
        pytest.param((1, 1, 1, 32), DRAM, id="w1-h1"),
        pytest.param((4, 1, 96, 32), DRAM, id="w1-multi"),
        pytest.param((1, 1, 1, 33), DRAM, id="w2-ragged"),
        pytest.param((1, 1, 1, 185), DRAM, id="w6-ragged"),
        pytest.param((1, 2, 70, 208), DRAM, id="w7-h-ragged"),
        pytest.param((1, 1, 1024, 512), DRAM, id="w16-tall"),
        pytest.param((1, 32, 64, 256), L1, id="w8-l1"),
        pytest.param((1, 1, 64, 1024), DRAM, id="w32"),
        pytest.param((3, 1, 1000, 200), L1, id="w7-l1-pipelined"),
        pytest.param((1, 8, 70, 1000), L1, id="w32-l1-ragged"),
        pytest.param((2, 3, 250, 100), DRAM, id="w4-many-blocks"),
    ],
)
@pytest.mark.parametrize("values", ["randn", "all_ones_mantissa"])
def test_row_major_to_bf8b_matches_stock(device, shape, memory_config, values):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16) * 10
    if values == "all_ones_mantissa":
        # Every significand 0xFF: the group's largest datum rounds past its binade.
        x.view(torch.int16).bitwise_or_(0x007F)
    tt_x = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    out = g6_to_layout(tt_x, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    stock = ttnn.to_layout(tt_x, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    assert out.shape == stock.shape and out.padded_shape == stock.padded_shape
    assert out.dtype == stock.dtype and out.layout == stock.layout
    assert out.memory_config() == stock.memory_config()
    a = ttnn.to_torch(out).to(torch.bfloat16).view(torch.int16)
    b = ttnn.to_torch(stock).to(torch.bfloat16).view(torch.int16)
    assert torch.equal(a, b), f"{int((a != b).sum())} of {a.numel()} values differ"
    # Padding too: the whole padded tile image, through the host's bfp8 decoder.
    pa = out.cpu().to_torch_with_padded_shape().to(torch.bfloat16).view(torch.int16)
    pb = stock.cpu().to_torch_with_padded_shape().to(torch.bfloat16).view(torch.int16)
    assert torch.equal(pa, pb), f"{int((pa != pb).sum())} of {pa.numel()} padded values differ"
