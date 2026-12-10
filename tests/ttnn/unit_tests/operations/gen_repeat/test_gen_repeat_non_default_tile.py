# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: gen_repeat on TILE inputs whose tile is not the default 32x32.

Replays the two call forms of ttnn's test_repeat_non_default_tile_routes_to_native (16x16 tile and
transposed 32x32 tile, x (1, 1, 32, 64), reps (1, 1, 3, 1)) and widens them over tile shapes
(16x16, 8x32, 32x16, 16x32, transposed 16x16 / 32x32 / 32x16) and over both page paths: a repeat
that keeps whole tiles (page copy) and one across tile padding (element gather).

Reference: torch's x.repeat, bit-exact. ttnn.repeat is not a value reference for these tiles: black-box
probes (changelog, Refinement 3) show it returns a 32x32 tile with values that differ from torch and
from one call to the next. gen_repeat's out keeps x's tile (shape and transpose flags); its shape,
padded shape and memory config are compared with ttnn.repeat's.
"""

import pytest
import torch

import ttnn
from ttnn.operations.gen_repeat import gen_repeat
from ttnn.operations.gen_repeat.gen_repeat_program_descriptor import tile_key

TILES = {
    "16x16": lambda: ttnn.Tile([16, 16]),
    "8x32": lambda: ttnn.Tile([8, 32]),
    "32x16": lambda: ttnn.Tile([32, 16]),
    "16x32": lambda: ttnn.Tile([16, 32]),
    "transposed_32x32": lambda: ttnn.Tile([32, 32], transpose_tile=True),
    "transposed_16x16": lambda: ttnn.Tile([16, 16], transpose_tile=True),
    "transposed_32x16": lambda: ttnn.Tile([32, 16], transpose_tile=True),
}

CASES = [
    # The pinned ttnn test's form.
    ([1, 1, 32, 64], [1, 1, 3, 1]),
    # Whole tiles: outer and W repeats.
    ([1, 1, 32, 64], [2, 3, 1, 2]),
    ([2, 1, 64, 32], [1, 2, 2, 1]),
    # Across tile padding (element gather): H, W and both, with outer reps.
    ([1, 1, 20, 40], [1, 1, 2, 1]),
    ([1, 1, 20, 40], [1, 1, 1, 3]),
    ([2, 1, 7, 9], [1, 2, 3, 5]),
    ([1, 1, 1, 48], [1, 1, 5, 1]),
    ([3, 50], [2, 2]),
]


def _run(device, tile, shape, reps, dtype=ttnn.bfloat16, torch_dtype=torch.bfloat16):
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.float32).to(torch_dtype) * 100 - 50
    xt = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, tile=tile)
    out = gen_repeat(xt, reps)
    expected = x.repeat(*reps)
    got = ttnn.to_torch(out)
    assert list(out.shape) == list(expected.shape)
    assert tile_key(out.tile) == tile_key(xt.tile), f"out tile {out.tile} vs x tile {xt.tile}"
    assert torch.equal(got, expected), f"max diff {(got.float() - expected.float()).abs().max()}"
    return xt, out


@pytest.mark.parametrize("shape,reps", CASES, ids=[f"{s}x{r}" for s, r in CASES])
@pytest.mark.parametrize("tile_name", list(TILES))
def test_non_default_tile_bf16(device, tile_name, shape, reps):
    _run(device, TILES[tile_name](), shape, reps)


@pytest.mark.parametrize("tile_name", ["16x16", "transposed_32x32", "8x32"])
@pytest.mark.parametrize("shape,reps", [([1, 1, 32, 64], [1, 1, 3, 1]), ([2, 1, 7, 9], [1, 2, 3, 5])])
def test_non_default_tile_fp32(device, tile_name, shape, reps):
    _run(device, TILES[tile_name](), shape, reps, ttnn.float32, torch.float32)


@pytest.mark.parametrize("tile_name", ["shape_16x16", "transposed_32x32"])
def test_pinned_routing_form_matches_stock_spec(device, tile_name):
    """ttnn's test_repeat_non_default_tile_routes_to_native: x (1, 1, 32, 64), reps ttnn.Shape([1, 1, 3, 1])."""
    tile = TILES[tile_name.replace("shape_", "")]()
    xt, out = _run(device, tile, [1, 1, 32, 64], [1, 1, 3, 1])
    stock = ttnn.repeat(xt, ttnn.Shape([1, 1, 3, 1]))
    assert list(out.shape) == list(stock.shape)
    assert list(out.padded_shape) == list(stock.padded_shape)
    assert out.memory_config() == stock.memory_config()
    assert out.dtype == stock.dtype and out.layout == stock.layout


def test_optional_output_tile_must_match(device, expect_error):
    xt = ttnn.from_torch(
        torch.rand(1, 1, 32, 64, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        tile=ttnn.Tile([16, 16]),
    )
    wrong = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 96, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
    with expect_error(ValueError, "must have the input.s tile"):
        gen_repeat(xt, [1, 1, 3, 1], optional_output_tensor=wrong)
