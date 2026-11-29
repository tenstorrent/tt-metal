# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""On Quasar a same-format unpack to Dest keeps subnormals; the Src route (A2D datacopy) flushes them.

Quasar's Src zero flags are set from the exponent alone where the unpacker writes SrcA/SrcB, which
clamps a subnormal to zero; Dest has no per-datum zero flag ("Src Reg Zero Flags", Tensix NEO spec).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_tests"))

from fuser.golden.fpu.datacopy import datacopy_golden  # noqa: E402
from fuser.golden.state import DestBank, GoldenState  # noqa: E402
from helpers.chip_architecture import ChipArchitecture  # noqa: E402
from helpers.format_config import DataFormat  # noqa: E402
from helpers.llk_params import BroadcastType, UnpackToDest  # noqa: E402
from helpers.tile_shape import TileShape  # noqa: E402

TILE = TileShape(16, 16, 2, 2)
DTYPE = {DataFormat.Float16_b: torch.bfloat16, DataFormat.Float32: torch.float32}


def _source(fmt):
    tile = torch.linspace(-4, 4, TILE.total_tile_size()).reshape(TILE.tile_dims)
    tile[0, :4] = torch.tensor([1e-40, -1e-40, 0.0, 1.0])
    return tile.to(DTYPE[fmt])


def _copy(arch, unpack_to_dest, src_fmt, dest_fmt):
    source = _source(src_fmt)
    state = GoldenState(
        DestBank(1, TILE.tile_dims, TILE.total_num_faces(), DTYPE[dest_fmt])
    )
    state.source_registers.push(source, None)
    node = SimpleNamespace(
        broadcast_type=BroadcastType.None_,
        unpack_to_dest=unpack_to_dest,
        src_a=SimpleNamespace(data_format=src_fmt),
    )
    config = SimpleNamespace(
        architecture=arch, sentinel=SimpleNamespace(golden_math_format=dest_fmt)
    )
    call = SimpleNamespace(tiles=[SimpleNamespace(dest=0)])
    datacopy_golden(call, state, node, SimpleNamespace(tile_shape=TILE), config)
    return source, state.dest.get(0)


@pytest.mark.parametrize("fmt", [DataFormat.Float16_b, DataFormat.Float32])
def test_quasar_unpack_to_dest_keeps_subnormals(fmt):
    source, dest = _copy(ChipArchitecture.QUASAR, UnpackToDest.Yes, fmt, fmt)
    assert torch.equal(dest, source)
    # an op on Dest sees the unflushed values: sign(1e-40) is 1, as production computes it
    assert torch.equal(
        torch.sign(dest[0, :4].float()), torch.tensor([1.0, -1.0, 0.0, 1.0])
    )


@pytest.mark.parametrize(
    "arch, unpack_to_dest, src_fmt, dest_fmt",
    [
        # the A2D datacopy reads SrcA, whose zero flags clamp the subnormal
        (
            ChipArchitecture.QUASAR,
            UnpackToDest.No,
            DataFormat.Float16_b,
            DataFormat.Float16_b,
        ),
        (
            ChipArchitecture.QUASAR,
            UnpackToDest.No,
            DataFormat.Float32,
            DataFormat.Float32,
        ),
        # a converting copy and the other architectures keep the flushing golden
        (
            ChipArchitecture.QUASAR,
            UnpackToDest.Yes,
            DataFormat.Float16_b,
            DataFormat.Float32,
        ),
        (
            ChipArchitecture.BLACKHOLE,
            UnpackToDest.Yes,
            DataFormat.Float16_b,
            DataFormat.Float16_b,
        ),
        (
            ChipArchitecture.WORMHOLE,
            UnpackToDest.Yes,
            DataFormat.Float32,
            DataFormat.Float32,
        ),
    ],
)
def test_other_routes_flush_subnormals(arch, unpack_to_dest, src_fmt, dest_fmt):
    source, dest = _copy(arch, unpack_to_dest, src_fmt, dest_fmt)
    assert dest[0, 0].item() == 0.0 and dest[0, 1].item() == 0.0
    assert torch.equal(
        torch.sign(dest[0, :4].float()), torch.tensor([0.0, 0.0, 0.0, 1.0])
    )
    rest = torch.ones_like(source, dtype=torch.bool)
    rest[0, :2] = False
    assert torch.equal(dest[rest].float(), source[rest].float())
