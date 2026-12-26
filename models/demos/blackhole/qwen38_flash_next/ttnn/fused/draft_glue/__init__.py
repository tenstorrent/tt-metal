# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``draft_glue``: the two ends of the MTP draft body, each one single-core data-movement program instead of a chain of small
ops: the raw key history after the verify's accepted rows, and the next pass's token row, draft lanes and pass row."""

from __future__ import annotations

import struct
from typing import Sequence

import ttnn

from .. import program as fp
from ..registry import BITWISE, FusedKernel, enabled, register

NAME = "draft_glue"
CB = 0
ROWS_MAX = 8
LANES = 32
CORE = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
KERNELS = {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("history", "assemble")}


def _run(name: str, tensors, compile_args, runtime_args, accessors, bytes_: int) -> None:
    args = [CB, *compile_args] + [a for t in accessors for a in fp.accessor_args(t)]
    kernel = fp.reader_kernel(KERNELS[name], CORE, args, [(ttnn.CoreCoord(0, 0), runtime_args)])
    cb = fp.cb_descriptor(CB, ttnn.bfloat16, -(-bytes_ // 64) * 64, 1, CORE)
    fp.run_program(tensors, fp.program_descriptor([kernel], cbs=[cb]))


def history(accepted, raw_history, raw_rows, out, *, rows: int) -> None:
    """``out`` rows 0-2 <- rows ``a + 1 .. a + 3`` of ``[raw_history rows 0-2 | raw_rows]``; ``a``: the fp32 scalar tile
    ``accepted``. bf16 tiles ``[1, 1, 32, W]``."""

    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"{NAME}.history takes 1..{ROWS_MAX} rows, got {rows}")
    tiles = int(raw_history.shape[3]) // fp.TILE
    tensors = [accepted, raw_history, raw_rows, out]
    size = 64 + 2 * tiles * (128 + 64 * ((rows + 1) // 2)) + tiles * 2048
    _run("history", tensors, [rows, tiles], [t.buffer_address() for t in tensors], tensors, size)


def assemble(readback, drafts: Sequence, pass_row, token_row, draft_lanes) -> None:
    """``readback``: the verify's ``[a, t', d_1, argmaxes]``; ``drafts``: ``d_2 .. d_k``, one fp32 lane each. Fills the
    pass row, the token tile and the draft lanes in place."""

    width, sentinel = int(readback.shape[3]), struct.unpack("<I", struct.pack("<f", -1.0))[0]
    outputs = [pass_row, token_row, draft_lanes]
    addresses = [t.buffer_address() for t in (readback, *outputs, *drafts)]
    size = 4 * (width + LANES) + 64 + 64 * len(drafts) + 4096 + 4 * LANES
    accessors = [readback, drafts[0], *outputs]
    _run("assemble", [readback, *drafts, *outputs], [len(drafts), width, sentinel], addresses, accessors, size)


def serves() -> bool:
    return enabled(NAME)


def composed(*_, **__):
    raise RuntimeError(f"{NAME}'s chain is mtp_v2's forward_draft_history and the end of its forward_draft")


register(
    FusedKernel(
        name=NAME,
        replaces="the draft body's row selectors, window matmul, lane slices, concats and copies",
        tolerance=BITWISE,
        fused=history,
        composed=composed,
    )
)
