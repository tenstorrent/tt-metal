# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lane_move``: a request's state between the prefill chain and a lane, DRAM to DRAM in one program.

A move is a list of page runs (:class:`Pages`) and of history tiles (:class:`Rows`) over DRAM-interleaved tensors.  The
bytes are spread evenly over both data-movement processors of every worker core.  Buffers, pages and counts are runtime
arguments, so one compiled program serves every lane, position and direction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import ttnn

from .. import program as fp

NAME = "lane_move"
STAGE_BYTES = 32768
ROOM = 8  # the runs one processor takes
KEPT_ROWS = 3
SOURCE_ROWS = 4  # a history row comes from rows 0 .. 3 of its source tile


@dataclass(frozen=True)
class Pages:
    """``count`` pages of ``source`` from page ``first`` to ``target``'s from page ``to``."""

    source: Any
    target: Any
    first: int
    to: int
    count: int


@dataclass(frozen=True)
class Rows:
    """The ``tiles`` BF16 tiles of ``target`` from page ``to``: row i is row ``rows[i][1]`` of tile row 0 of
    ``rows[i][0]`` (three rows), the other rows are zero."""

    target: Any
    to: int
    tiles: int
    rows: tuple[tuple[Any, int], ...]


def page_bytes(tensor) -> int:
    if tensor.layout == ttnn.TILE_LAYOUT:
        return fp.TILE_BYTES[tensor.dtype]
    return int(tensor.shape[-1]) * fp.ELEMENT_BYTES[tensor.dtype]


def page_count(tensor) -> int:
    shape = [int(size) for size in tensor.padded_shape]
    if tensor.layout == ttnn.TILE_LAYOUT:
        return math.prod(shape) // (fp.TILE * fp.TILE)
    return math.prod(shape[:-1])


def _check(tensor, first: int, count: int) -> None:
    config = tensor.memory_config()
    if config.buffer_type != ttnn.BufferType.DRAM or config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"{NAME} takes DRAM-interleaved tensors, got {config}")
    if first < 0 or count < 1 or first + count > page_count(tensor):
        raise ValueError(f"{NAME}: pages [{first}, {first + count}) of a tensor of {page_count(tensor)}")


def _shares(pages: Sequence[Pages], workers: int) -> list[list[list[int]]]:
    """Every worker's runs (the kernel's six arguments each), in order: at each worker an even part of the bytes left."""

    todo = []
    for run in pages:
        size = page_bytes(run.source)
        if size != page_bytes(run.target) or size > STAGE_BYTES or size % 64:
            raise ValueError(f"{NAME}: pages of {size} bytes to pages of {page_bytes(run.target)}")
        _check(run.source, run.first, run.count)
        _check(run.target, run.to, run.count)
        todo.append([run.source.buffer_address(), run.target.buffer_address(), run.first, run.to, run.count, size])
    todo.sort(
        key=lambda run: -run[4] * run[5]
    )  # taken from the end: a worker full of small runs leaves its bytes to the rest
    left = sum(run[4] * run[5] for run in todo)
    shares: list[list[list[int]]] = []
    for worker in range(workers):
        mine: list[list[int]] = []
        room = -(-left // (workers - worker))
        while todo and room > 0 and len(mine) < ROOM:
            run = todo[-1]
            count = min(run[4], -(-room // run[5]))
            mine.append([*run[:4], count, run[5]])
            room -= count * run[5]
            left -= count * run[5]
            run[2], run[3], run[4] = run[2] + count, run[3] + count, run[4] - count
            if not run[4]:
                todo.pop()
        shares.append(mine)
    if todo:
        raise ValueError(f"{NAME}: {len(pages)} runs do not fit {workers} workers of {ROOM}")
    return shares


def move(anchor, pages: Sequence[Pages], rows: Sequence[Rows] = ()) -> None:
    """Queue the copies.  No run's target may overlap another run's source or target.  ``anchor``: a tensor of the mesh,
    the same kind for every call (the program is cached by its layout)."""

    mesh = anchor.device()
    grid = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(int(grid.y)) for x in range(int(grid.x))]
    if len(rows) > len(cores):
        raise ValueError(f"{NAME} takes a history tile row per core, got {len(rows)} for {len(cores)}")
    gathers = []
    for item in rows:
        if len(item.rows) != KEPT_ROWS or not all(0 <= row < SOURCE_ROWS for _, row in item.rows):
            raise ValueError(f"{NAME}: a history is {KEPT_ROWS} rows from tile rows 0 .. {SOURCE_ROWS - 1}")
        _check(item.target, item.to, item.tiles)
        if any(tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT for tensor, _ in item.rows):
            raise ValueError(f"{NAME}: the history rows come from BF16 tiles")
        for tensor, _ in item.rows:
            _check(tensor, 0, item.tiles)
        sources = [value for tensor, row in item.rows for value in (tensor.buffer_address(), row)]
        gathers.append([item.tiles, item.target.buffer_address(), item.to, *sources])
    none = [0] * (3 + 2 * KEPT_ROWS)
    shares = _shares(pages, 2 * len(cores))
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    kernels, cbs = [], []
    for processor in range(2):
        args = []
        for index, core in enumerate(cores):
            mine = shares[2 * index + processor]
            flat = [value for run in mine for value in run]
            gather = gathers[index] if processor == 0 and index < len(gathers) else none
            args.append((core, [len(mine), *flat, *([0] * (6 * ROOM - len(flat))), *gather]))
        kernels.append(
            fp.data_kernel(
                fp.kernel_source(NAME, "lane_move.cpp"),
                core_set,
                [processor, STAGE_BYTES, ROOM],
                args,
                processor=processor,
                noc=processor,
            )
        )
        cbs.append(fp.cb_descriptor(processor, ttnn.uint32, STAGE_BYTES + 64, 1, core_set))
    fp.run_program([anchor, anchor], fp.program_descriptor(kernels, cbs))
