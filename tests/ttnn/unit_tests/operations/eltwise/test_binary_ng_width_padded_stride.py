# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression test for issue 56707.

`binary_ng`'s no-broadcast interleaved reader advanced each operand's per-row
page id by the *output's* tile-row width (`Wt`) instead of the operand's own.
When an operand is padded wider than the output -- e.g. via
`ttnn.tilize_with_val_padding` with a caller-supplied padded shape -- every
tile-row past the first landed on the operand's own zero padding instead of
its real data, producing a silent wrong answer on the very first (cold-cache)
call.

The fix passes each operand's own tile-row width to the reader and uses it
for the per-row advance and the c-dimension shift. This test reproduces the
exact width-over-padding shape from the issue (`[64, 64]` padded to
`[64, 128]`, `aWt = 4` vs `cWt = 2`) and checks that rows past the first tile
row match the torch reference instead of the operand's padding.

These tests also cover the tensor broadcast readers and the Python scalar path.
"""

import pytest
import torch
import ttnn


def _tilize_with_width_padding(tensor, padded_shape, device):
    rm = ttnn.from_torch(
        tensor, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tiled = ttnn.tilize_with_val_padding(rm, list(padded_shape), 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert tuple(tiled.padded_shape) == padded_shape
    return tiled


def test_binary_ng_width_over_padded_operand(device):
    torch.manual_seed(0)
    ta = torch.rand([64, 64], dtype=torch.bfloat16)
    tb = torch.rand([64, 64], dtype=torch.bfloat16)

    a = _tilize_with_width_padding(ta, (64, 128), device)

    b = ttnn.from_torch(
        tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    out = ttnn.to_torch(ttnn.add(a, b))
    expected = ta + tb

    # bf16 rounding only; a wrong tile-row read (the pre-fix bug) shows up as the operand's
    # own zero padding leaking in, i.e. rows 32-63 becoming exactly `0 + b`.
    torch.testing.assert_close(out, expected, atol=0.01, rtol=0.01)


@pytest.mark.parametrize("swap", [False, True], ids=["ordered", "swapped"])
@pytest.mark.parametrize(
    "a_shape,b_shape,a_padded_shape,b_padded_shape",
    [
        pytest.param((64, 64), (1, 64), (64, 128), None, id="row"),
        pytest.param((64, 64), (64, 1), (64, 128), None, id="col"),
        pytest.param((64, 64), (1, 1), (64, 128), None, id="scalar"),
        pytest.param((2, 64, 64), (2, 1, 64), (2, 64, 128), None, id="row-channels"),
        pytest.param((2, 64, 64), (2, 64, 1), (2, 64, 128), (2, 64, 64), id="col-channels"),
        pytest.param((2, 64, 64), (2, 1, 1), (2, 64, 128), None, id="scalar-channels"),
        pytest.param((2, 1, 64), (2, 64, 1), (2, 32, 128), (2, 64, 64), id="row-col-channels"),
    ],
)
def test_binary_ng_width_over_padded_broadcast(device, a_shape, b_shape, a_padded_shape, b_padded_shape, swap):
    torch.manual_seed(0)
    ta = torch.rand(a_shape, dtype=torch.bfloat16)
    tb = torch.rand(b_shape, dtype=torch.bfloat16)
    a = _tilize_with_width_padding(ta, a_padded_shape, device)
    if b_padded_shape is None:
        b = ttnn.from_torch(
            tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    else:
        b = _tilize_with_width_padding(tb, b_padded_shape, device)
    if swap:
        a, b = b, a
        ta, tb = tb, ta

    # Put both channels on one core to exercise the transition between them.
    grid = None
    if len(a_shape) == 3:
        core = ttnn.CoreCoord(0, 0)
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(core, core)})
    result = ttnn.add(a, b, sub_core_grids=grid)
    assert result.padded_shape[-1] == 64
    torch.testing.assert_close(ttnn.to_torch(result), ta + tb, atol=0.01, rtol=0.01)


def test_binary_ng_width_over_padded_python_scalar(device):
    torch.manual_seed(0)
    ta = torch.rand([64, 64], dtype=torch.bfloat16)
    a = _tilize_with_width_padding(ta, (64, 128), device)
    out = ttnn.to_torch(ttnn.add(a, 0.5))
    torch.testing.assert_close(out, ta + 0.5, atol=0.01, rtol=0.01)
