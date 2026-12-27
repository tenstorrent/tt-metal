# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``draft_glue``: the two ends of the MTP draft body and the end of the verify body in front of it, each one single-core data-movement program instead of a chain of small
ops: the raw key history after the verify's accepted rows, and the next pass's token row, draft lanes and pass row; and the
commit of every layer's histories, a core each."""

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
HISTORY_CORE = (0, 9)  # apart from what runs beside it (lane_ids, mtp_mix)
KERNELS = {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("history", "finish", "assemble", "shift")}
BRANCHES = 4  # the rows of a token of the PLE history


def _run(name: str, tensors, compile_args, runtime_args, accessors, bytes_: int, core: tuple = (0, 0)) -> None:
    args = [CB, *compile_args] + [a for t in accessors for a in fp.accessor_args(t)]
    core = ttnn.CoreCoord(*core)
    one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    kernel = fp.reader_kernel(KERNELS[name], one, args, [(core, runtime_args)])
    cb = fp.cb_descriptor(CB, ttnn.bfloat16, -(-bytes_ // 64) * 64, 1, one)
    fp.run_program(tensors, fp.program_descriptor([kernel], cbs=[cb]))


def history(accepted, raw_history, raw_rows, out, *, rows: int) -> None:
    """``out`` rows 0-2 <- rows ``a + 1 .. a + 3`` of ``[raw_history rows 0-2 | raw_rows]``; ``a``: the fp32 scalar tile
    ``accepted``. bf16 tiles ``[1, 1, 32, W]``."""

    tensors = [accepted, raw_history, raw_rows, out]
    tiles, size = _history_size(raw_history, rows)
    _run("history", tensors, [rows, tiles], [t.buffer_address() for t in tensors], tensors, size, HISTORY_CORE)


def _history_size(raw_history, rows: int) -> tuple[int, int]:
    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"{NAME}.history takes 1..{ROWS_MAX} rows, got {rows}")
    tiles = int(raw_history.shape[3]) // fp.TILE
    return tiles, 64 + 2 * tiles * (128 + 64 * ((rows + 1) // 2)) + tiles * 2048


def commit(accepted, raw: Sequence, ple: Sequence, *, rows: int) -> None:
    """The histories after the pass's accepted rows, in place and in one program: of every ``(raw_history, raw_rows)`` in
    ``raw`` as :func:`history` makes it, and of every ``(history, fresh)`` in ``ple`` (bf16 tiles ``[1, tokens, 4, W]``) the
    last ``history`` tokens of ``[history | fresh]`` up to the accepted ones."""

    grid = accepted.device().compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(int(grid.y)) for x in range(int(grid.x))]
    tiles, size = _history_size(raw[0][0], rows)
    columns = [(pair, w) for pair in ple for w in range(int(pair[0].shape[3]) // fp.TILE)]
    if len(raw) + len(columns) > len(cores):
        raise ValueError(f"{NAME}.commit has {len(raw)} + {len(columns)} parts for {len(cores)} cores")
    address = lambda *tensors: [t.buffer_address() for t in tensors]  # noqa: E731
    parts = [("history", raw[0], [rows, tiles], size, [address(accepted, h, r, h) for h, r in raw])]
    if ple:
        held, branches = int(ple[0][0].shape[1]), int(ple[0][0].shape[2])
        if branches != BRANCHES or any(int(h.shape[1]) != held for h, _ in ple):
            raise ValueError(f"{NAME}.commit takes PLE histories of one length with {BRANCHES} rows a token")
        width = int(ple[0][0].shape[3]) // fp.TILE
        runtime = [[*address(accepted, h, fresh), w] for (h, fresh), w in columns]
        parts.append(("shift", ple[0], [held, width], 64 + 2 * held * BRANCHES * 32, runtime))
    kernels, cbs = [], []
    for name, (held_rows, fresh_rows), compile_args, bytes_, runtime in parts:
        own, cores = cores[: len(runtime)], cores[len(runtime) :]
        own_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in own])
        accessors = [accepted, held_rows, fresh_rows] + ([held_rows] if name == "history" else [])
        args = [CB, *compile_args] + [a for t in accessors for a in fp.accessor_args(t)]
        kernels.append(fp.reader_kernel(KERNELS[name], own_set, args, list(zip(own, runtime))))
        cbs.append(fp.cb_descriptor(CB, ttnn.bfloat16, -(-bytes_ // 64) * 64, 1, own_set))
    written = [t for pair in (*raw, *ple) for t in pair]
    fp.run_program([accepted, *written], fp.program_descriptor(kernels, cbs=cbs))


def finish(accept_lane, next_token, first_draft, ids, accepted, position):
    """The verify's readback row (new, fp32 ROW_MAJOR ``[1, 1, 1, 3 + W]``): ``[a, t', d_1]`` from three fp32 lanes, then the
    ``W`` lanes of ``ids``. ``a`` also goes to the fp32 scalar tile ``accepted``, and ``position`` (a uint32 scalar) moves on by
    ``a + 1``."""

    lanes = int(ids.shape[3])
    readback = fp.allocate((1, 1, 1, 3 + lanes), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ids.device())
    tensors = [accept_lane, next_token, first_draft, ids, readback, accepted, position]
    size = 4 * 64 + 4 * lanes + 4 * (3 + lanes) + 64 + 4096
    _run("finish", tensors, [lanes], [t.buffer_address() for t in tensors], tensors, size)
    fp.stamp_topology(readback, ids)
    return readback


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
