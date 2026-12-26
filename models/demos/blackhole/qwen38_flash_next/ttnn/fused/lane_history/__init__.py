# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lane_history``: the lanes' history rows moved on by the rows each lane committed, as plain copies.

A history of H rows per lane becomes rows ``c .. c + H - 1`` of ``[history | the pass's rows]``, ``c`` the lane's
committed count. ``raw_keys`` serves every QSA layer's three raw key rows in one program (a core per layer),
``token_tiles`` the PLE's nine token tiles (a core per lane and column tile). Counts come from
``gdn_lanes.commit_counts``."""

from __future__ import annotations

from typing import Sequence

import ttnn

from .. import program as fp

NAME = "lane_history"
BF16, U32 = ttnn.bfloat16, ttnn.uint32
TILE_BYTES = fp.TILE_BYTES[BF16]


def _cores(mesh, count: int) -> list[ttnn.CoreCoord]:
    return [work.core for work in fp.split_work(count, mesh)]


def raw_keys(moves: Sequence[tuple], counts, *, lanes: int, rows: int, every: int = 0) -> None:
    """For each ``(history, raw_rows, target)`` of ``moves`` (one layout for all): lane u's rows 0 .. 2 of ``target``
    [1, lanes, 32, 128] become rows c .. c + 2 of [rows 0 .. 2 of ``history`` | rows 0 .. ``rows`` - 1 of lane u's tile
    row of ``raw_rows`` [1, 1, lanes * 32, 128]], c = ``counts[u]``, or ``every`` for all lanes without ``counts``."""

    history, raw_rows, target = moves[0]
    mesh = history.device()
    cores = _cores(mesh, len(moves))
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])
    tiles = int(history.shape[3]) // fp.TILE
    acc = fp.accessor_args
    kernel = fp.reader_kernel(
        fp.kernel_source(NAME, "raw_keys.cpp"),
        core_set,
        [lanes, rows, tiles, int(counts is not None), every]
        + [*acc(history), *acc(raw_rows), *acc(target), *acc(history if counts is None else counts)],
        [
            (core, [*(t.buffer_address() for t in move), 0 if counts is None else counts.buffer_address()])
            for core, move in zip(cores, moves)
        ],
    )
    cbs = [fp.cb_descriptor(0, BF16, TILE_BYTES, 1 + 3 * lanes * tiles, core_set)]
    io = [t for move in moves for t in move] + ([] if counts is None else [counts])
    fp.run_program(io, fp.program_descriptor([kernel], cbs))


def token_tiles(history, token_rows, counts, *, lanes: int, rows: int) -> None:
    """Lane u's token tiles of ``history`` [lanes, H, 4, W] become tiles c .. c + H - 1 of [``history`` | ``token_rows``
    [lanes, rows, 4, W]], c = ``counts[u]``."""

    mesh = history.device()
    kept, columns = int(history.shape[1]), int(history.shape[3]) // fp.TILE
    cores = _cores(mesh, lanes * columns)
    if len(cores) != lanes * columns:
        raise ValueError(f"{NAME}.token_tiles needs {lanes * columns} cores")
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])
    acc = fp.accessor_args
    addresses = [t.buffer_address() for t in (history, token_rows, counts)]
    kernel = fp.reader_kernel(
        fp.kernel_source(NAME, "token_tiles.cpp"),
        core_set,
        [kept, rows, columns, int(history.shape[2]), *acc(history), *acc(token_rows), *acc(counts)],
        [(core, [*addresses, *divmod(i, columns)]) for i, core in enumerate(cores)],
    )
    cbs = [fp.cb_descriptor(0, BF16, TILE_BYTES, 1 + kept, core_set)]
    fp.run_program([history, token_rows, counts], fp.program_descriptor([kernel], cbs))
