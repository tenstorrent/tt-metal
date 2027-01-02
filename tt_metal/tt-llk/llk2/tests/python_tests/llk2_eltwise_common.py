# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Shared goldens for the eltwise-group tests (eltwise binary, copy bcast, dest reuse, unpack)."""

from __future__ import annotations

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation
from llk2_common import TILE_DIM

F = DataFormat

# ckernel::BroadcastType values (llk_defs.h): NONE 0, COL 1, ROW 2, SCALAR 3.
BCAST = {"none": 0, "col": 1, "row": 2, "scalar": 3}
OPS = {"add": 0, "sub": 1, "mul": 2}


def in1_shape(bcast: str, rows: int, cols: int) -> tuple[int, int]:
    """in1's [rows, cols] for an in0 of [rows, cols] (CONTRACT.md OP-MATH-ELTWISE-BINARY shapes)."""
    return {
        "none": (rows, cols),
        "row": (TILE_DIM, cols),
        "col": (rows, TILE_DIM),
        "scalar": (TILE_DIM, TILE_DIM),
    }[bcast]


def spread(b_rm: torch.Tensor, bcast: str, rows: int, cols: int) -> torch.Tensor:
    """in1 as the FPU sees it for each in0 datum (LLK1 broadcast semantics): Row = datum row 0 of each tile down
    every row; Col = datum column 0 of each tile across every column; Scalar = datum (0, 0) everywhere.
    """
    if bcast == "none":
        return b_rm
    if bcast == "row":
        return b_rm[0:1, :].expand(rows, cols).clone()
    if bcast == "col":
        return b_rm[:, 0:1].expand(rows, cols).clone()
    return torch.full((rows, cols), float(b_rm[0, 0]), dtype=b_rm.dtype)


def to_src(x: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
    """A Float32 operand as the 19-bit Src register holds it (TF32: 10 mantissa bits, round to nearest even); other
    float formats fit Src exactly."""
    if fmt != F.Float32:
        return x
    bits = x.to(torch.float32).view(torch.int32)
    lsb = (bits >> 13) & 1
    bits = ((bits + 0xFFF + lsb) >> 13) << 13
    return bits.view(torch.float32).double()


def dest_format(in_fmt: DataFormat, dest_acc: DestAccumulation) -> DataFormat:
    if dest_acc == DestAccumulation.Yes:
        return F.Float32
    return F.Float16 if in_fmt == F.Float16 else F.Float16_b


def apply_op(op: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return {"add": a + b, "sub": a - b, "mul": a * b}[op]


def flush_subnormals(x: torch.Tensor) -> torch.Tensor:
    """The FPU writes a subnormal result as zero (sign kept)."""
    tiny = 2.0**-126
    return torch.where(x.abs() < tiny, torch.copysign(torch.zeros_like(x), x), x)
