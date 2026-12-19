# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A block pack call's golden packs N Dest tiles to N consecutive L1 tiles, as _llk_pack_(start, l1, shape, N) does."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_tests"))

from fuser.golden.pack.pack import pack_golden as tile_golden  # noqa: E402
from fuser.golden.state import DestBank, GoldenState  # noqa: E402
from fuser.quasar.packer.packer import pack_golden as block_golden  # noqa: E402
from helpers.llk_params import L1Accumulation, PackerReluType  # noqa: E402
from helpers.tile_shape import TileShape  # noqa: E402

FULL = TileShape(16, 16, 2, 2)
HALF = TileShape(16, 16, 2, 1)
TINY = TileShape(8, 16, 1, 2)


def _state(shape, tiles):
    dest = DestBank(tiles, shape.tile_dims, shape.total_num_faces(), torch.float32)
    for t in range(tiles):
        dest.set(
            t,
            torch.arange(shape.total_tile_size(), dtype=torch.float32).reshape(
                shape.tile_dims
            )
            + 1000 * t,
        )
    state = GoldenState(dest)
    state.output = {}
    return state


def _node(shape, block_call):
    return SimpleNamespace(
        output=SimpleNamespace(tile_shape=shape),
        pack_relu=PackerReluType.NoRelu,
        pack_l1_accumulation=L1Accumulation.No,
        packer=SimpleNamespace(block_call=block_call),
    )


def _layout(shape, tile):
    """Tile rows x cols to the L1 face order, written out per face."""
    faces = []
    for fr in range(shape.num_faces_r_dim):
        for fc in range(shape.num_faces_c_dim):
            r, c = fr * shape.face_r_dim, fc * shape.face_c_dim
            faces.append(
                tile[r : r + shape.face_r_dim, c : c + shape.face_c_dim].flatten()
            )
    return torch.cat(faces)


@pytest.mark.parametrize("shape", [FULL, HALF, TINY], ids=["32x32", "32x16", "8rows"])
@pytest.mark.parametrize("block", [(1, 1), (1, 4), (2, 2), (3, 2), (4, 4)])
@pytest.mark.parametrize("start", [(0, 0), (2, 5)])
def test_block_golden_equals_per_tile_golden(shape, block, start):
    cols, rows = block
    n, (d0, l0) = cols * rows, start
    block_state, tile_state = _state(shape, d0 + n), _state(shape, d0 + n)
    block_state.dest.block_tiles_x, block_state.dest.block_tiles_y = cols, rows
    operation = SimpleNamespace(reduce_dim=None)

    call = SimpleNamespace(dest=d0, out=l0)
    block_golden(call, block_state, _node(shape, True), operation, None)
    for i in range(n):
        tile_golden(
            SimpleNamespace(dest=d0 + i, out=l0 + i),
            tile_state,
            _node(shape, False),
            operation,
            None,
        )

    assert (
        sorted(block_state.output)
        == sorted(tile_state.output)
        == [(l0 + i) * shape.total_tile_size() for i in range(n)]
    )
    for offset, parts in block_state.output.items():
        assert len(parts) == len(tile_state.output[offset]) == 1
        assert torch.equal(parts[0], tile_state.output[offset][0])
    # the production semantics, written out: Dest tile d0+i lands at L1 tile l0+i in face order
    for i in range(n):
        got = block_state.output[(l0 + i) * shape.total_tile_size()][0]
        assert torch.equal(got, _layout(shape, block_state.dest.get(d0 + i)))


def test_non_block_call_packs_one_tile():
    state = _state(FULL, 4)
    state.dest.block_tiles_x, state.dest.block_tiles_y = 2, 2
    block_golden(
        SimpleNamespace(dest=1, out=3),
        state,
        _node(FULL, False),
        SimpleNamespace(reduce_dim=None),
        None,
    )
    assert list(state.output) == [3 * FULL.total_tile_size()]
