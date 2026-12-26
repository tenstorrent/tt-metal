# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the LLK 2.0 vec (SFPU) and Dest-op tests share on top of llk2_common: the kernel runner for one to three
L1 operands, VectorMode region masks, the bf16 narrowing rules of the LLK1 SFPU stores, and condition stimuli.

Int32 operands are written to L1 in two's complement (StimuliConfig twos_complement=True): tt-metal tensors are
two's complement and the LLK1 entry points reproduced here (add_int_tile, where_tile) run with
SIGN_MAGNITUDE_FORMAT = false.
"""

from __future__ import annotations

import enum

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from llk2_common import (
    CPP_CONSTS,
    LLK2_TEST_IMPL,
    TILE_DIM,
    Operand,
    result_tensor,
    tilize,
    untilize,
)
from llk2_paths import cpp_source, include_dirs

F = DataFormat
DEST_TILES = {
    DestAccumulation.No: 8,
    DestAccumulation.Yes: 4,
}  # tiles in one half-sync Dest section


class Region(enum.Enum):
    """CONTRACT.md VecRegion = LLK1 VectorMode (value = the test source's REGION constant)."""

    All = 0  # VectorMode::RC
    TopFaces = 1  # VectorMode::R: faces 0, 1
    LeftFaces = 2  # VectorMode::C: faces 0, 2


class Thread(enum.Enum):
    Math = 0
    Pack = 1


def region_mask(rows: int, cols: int, region: Region) -> torch.Tensor:
    """Row-major bool mask of the datums an SFPU call on `region` writes (every 32x32 tile alike)."""
    r = torch.arange(rows).remainder(TILE_DIM).unsqueeze(1)
    c = torch.arange(cols).remainder(TILE_DIM).unsqueeze(0)
    if region is Region.All:
        return torch.ones(rows, cols, dtype=torch.bool)
    if region is Region.TopFaces:
        return (r < 16).expand(rows, cols)
    return (c < 16).expand(rows, cols)


def unpack_to_dest(fmt: DataFormat, dest_acc: DestAccumulation) -> bool:
    """32-bit data in a 32-bit Dest is unpacked straight to Dest (as tt-metal's copy_tile does)."""
    return fmt in (F.Float32, F.Int32, F.UInt32) and dest_acc == DestAccumulation.Yes


def to_fp32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32)


def bf16_truncate(x32: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 by dropping the low 16 bits (SFPSTORE's default narrowing), as float64. NaN stays NaN."""
    bits = x32.contiguous().view(torch.int32) & ~0xFFFF
    out = bits.view(torch.float32).double()
    return torch.where(torch.isnan(x32), torch.full_like(out, float("nan")), out)


def bf16_rne(x32: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 round to nearest even, as float64."""
    return x32.to(torch.bfloat16).double()


def ftz32(x: torch.Tensor) -> torch.Tensor:
    """Flush fp32 subnormals to (signed) zero, as the SFPU / Dest do."""
    tiny = torch.finfo(torch.float32).tiny
    return torch.where(x.abs() < tiny, torch.zeros_like(x) * torch.sign(x), x)


def wrap_int(x: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
    """Integer results modulo the format's width (two's complement for Int32), as float64."""
    v = x.to(torch.int64)
    if fmt == F.Int32:
        v = ((v + 2**31) % 2**32) - 2**31
    elif fmt == F.UInt32:
        v = v % 2**32
    elif fmt == F.UInt16:
        v = v % 2**16
    return v.double()


def with_zeros(op: Operand, frac: float = 0.5, seed: int = 7) -> Operand:
    """op with a seeded fraction of its datums set to 0 (a where condition); -0.0 stays where op has it."""
    gen = torch.Generator().manual_seed(seed)
    keep = torch.rand(op.rm.shape, generator=gen, dtype=torch.float64) >= frac
    rm = torch.where(keep, op.rm, torch.zeros_like(op.rm))
    return Operand(
        rm=rm,
        tiled=tilize(rm, op.rows, op.cols),
        fmt=op.fmt,
        rows=op.rows,
        cols=op.cols,
    )


def replace_nan(op: Operand, value: float) -> Operand:
    """op with every NaN replaced by value (for tests that keep NaN in a separate case)."""
    rm = torch.where(torch.isnan(op.rm), torch.full_like(op.rm, value), op.rm)
    return Operand(
        rm=rm,
        tiled=tilize(rm, op.rows, op.cols),
        fmt=op.fmt,
        rows=op.rows,
        cols=op.cols,
    )


def run_vec_kernel(
    source: str,
    impl,
    operands: list[Operand],
    out_fmt: DataFormat,
    dest_acc: DestAccumulation,
    consts: dict,
    unpack_to_dest_: bool | None = None,
) -> torch.Tensor:
    """Build and run `source` with 1..3 L1 operands (buffer_A/B/C) of one format; returns the result in L1 tile
    order (float64)."""
    a = operands[0]
    b = operands[1] if len(operands) > 1 else operands[0]
    fmt = a.fmt
    extra = {}
    if len(operands) > 2:
        extra = {
            "buffer_C": operands[2].device(),
            "stimuli_C_format": fmt,
            "tile_count_C": operands[2].tiles,
        }
    if fmt == F.Int32:
        extra["twos_complement"] = True
    cfg = TestConfig(
        cpp_source(source),
        InputOutputFormat(fmt, out_fmt),
        templates=[LLK2_TEST_IMPL(impl), CPP_CONSTS(consts)],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            a.device(),
            fmt,
            b.device(),
            fmt,
            out_fmt,
            tile_count_A=a.tiles,
            tile_count_B=b.tiles,
            tile_count_res=a.tiles,
            **extra,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=(
            unpack_to_dest(fmt, dest_acc)
            if unpack_to_dest_ is None
            else unpack_to_dest_
        ),
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    return result_tensor(cfg.run().result, out_fmt)


__all__ = [
    "DEST_TILES",
    "Region",
    "Thread",
    "region_mask",
    "unpack_to_dest",
    "to_fp32",
    "bf16_truncate",
    "bf16_rne",
    "ftz32",
    "wrap_int",
    "with_zeros",
    "replace_nan",
    "run_vec_kernel",
    "untilize",
]
