# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``vocab_argmax``: the greedy ids of up to 16 rows of sharded logits, straight from the LM head's column chunks.

``local_argmax``: every scan core takes an equal run of this device's logits tiles, keeps the elementwise maximum of its
tiles on the compute engine, and from it each row's maximum and the lowest id that holds it; one core per row picks
among the scan cores. After one ``all_gather`` of the ``[value | id]`` rows, ``global_ids`` picks among the devices on
one core and writes the FP32 row of ids the chain's resolve gives. Ties go to the lowest id, on a device and across
devices."""

from __future__ import annotations

import ttnn

from .. import program as fp
from .. import started

NAME = "vocab_argmax"
ROWS_MAX = 16
SCAN_CORES = 110
ENTRY_WORDS = 16  # a row's page: the value's fp32 bits, the id, zeros up to the DRAM grain
ENTRY_BYTES = 4 * ENTRY_WORDS
PAIR_BYTES = 16  # a scan core's (value, id) in a row core's landing buffer
CB_TILES, CB_MAX, CB_LAND, CB_PAGE = 0, 1, 2, 3
SEM_PAIRS = 0
BF16, U32 = ttnn.bfloat16, ttnn.uint32


def _cores(mesh) -> list[ttnn.CoreCoord]:
    grid = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(int(grid.y)) for x in range(int(grid.x))][:SCAN_CORES]


def local_argmax(chunks, rows: int):
    """``[1, 1, rows, 16]`` uint32 ROW_MAJOR: per row of the logits ``chunks`` (bf16 TILE ``[1, 1, R, w]`` in DRAM,
    side by side along the vocabulary) the maximum's fp32 bits and its position among the device's columns."""

    mesh = chunks[0].device()
    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"{NAME} takes 1..{ROWS_MAX} rows, got {rows}")
    for chunk in chunks:
        shape = tuple(chunk.shape)
        if chunk.dtype != BF16 or chunk.layout != ttnn.TILE_LAYOUT or shape[:2] != (1, 1) or shape[2] < rows:
            raise ValueError(f"{NAME} takes bf16 TILE [1, 1, >= {rows}, w] logits, got {chunk.dtype} {shape}")
        if chunk.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            raise ValueError(f"{NAME} reads interleaved DRAM logits")
    widths = [int(chunk.shape[3]) // fp.TILE for chunk in chunks]
    tiles = sum(widths)
    cores = _cores(mesh)
    count = len(cores)
    if tiles < count or rows > count:
        raise ValueError(f"{NAME} splits at least one tile and at most one row per core, got {tiles} tiles")
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])
    out = fp.allocate((1, 1, rows, ENTRY_WORDS), U32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    most = -(-tiles // count)
    half = fp.TILE_BYTES[BF16] // 2
    cbs = [
        fp.cb_descriptor(CB_LAND, U32, PAIR_BYTES * count, 1, grid),  # first: one address on every core
        fp.cb_descriptor(CB_TILES, BF16, half, most, grid, tile=(16, 32)),
        fp.cb_descriptor(CB_MAX, BF16, half, 1, grid, tile=(16, 32)),
        fp.cb_descriptor(CB_PAGE, U32, ENTRY_BYTES, 1, grid),
    ]
    noc = [mesh.worker_core_from_logical_core(core) for core in cores]
    started_count = started.started_globals(mesh, (NAME, rows), grid)
    starts, edge = [], 0
    for width in widths:
        starts.append(edge)
        edge += width
    first = lambda i: i * tiles // count  # noqa: E731
    runtime = [(core, [i, first(i), first(i + 1) - first(i)]) for i, core in enumerate(cores)]
    addresses = [v for start, chunk in zip(starts, chunks) for v in (start, chunk.buffer_address())]
    reader = fp.reader_kernel(
        fp.kernel_source(NAME, "scan_reader.cpp"), grid, [len(chunks), *fp.accessor_args(chunks[0])], runtime
    )
    reader.common_runtime_args = addresses
    writer = fp.writer_kernel(
        fp.kernel_source(NAME, "scan_writer.cpp"), grid, [rows, count, *fp.accessor_args(out)], runtime
    )
    writer.common_runtime_args = [out.buffer_address(), *started_count, *(v for p in noc for v in (p.x, p.y))]
    compute = fp.compute_kernel(fp.kernel_source(NAME, "scan_compute.cpp"), grid, [rows], runtime)
    fp.run_program(
        [*chunks, out],
        fp.program_descriptor([reader, writer, compute], cbs, [fp.semaphore_descriptor(SEM_PAIRS, grid)]),
        meta=fp.program_meta(NAME, "local_argmax", outputs=((out, None),)),
    )
    return out


def global_ids(gathered, rows: int, starts, *, lanes: int, fill: int):
    """The FP32 ROW_MAJOR ``[1, 1, 1, lanes]`` row whose lane r < ``rows`` is row r's id over the devices' gathered
    ``local_argmax`` rows (device d's ids begin at ``starts[d]``); the other lanes hold ``fill``."""

    mesh = gathered.device()
    devices = len(starts)
    if tuple(gathered.shape) != (1, 1, rows, devices * ENTRY_WORDS) or gathered.dtype != U32:
        raise ValueError(f"{NAME} resolves gathered [1, 1, {rows}, {devices * ENTRY_WORDS}] uint32 rows")
    out = fp.allocate((1, 1, 1, lanes), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    core = _cores(mesh)[0]
    one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    cbs = [fp.cb_descriptor(CB_PAGE, U32, devices * ENTRY_BYTES, rows + 1, one)]
    kernel = fp.reader_kernel(
        fp.kernel_source(NAME, "resolve.cpp"),
        one,
        [rows, devices, lanes, *fp.accessor_args(gathered), *fp.accessor_args(out)],
        [(core, [gathered.buffer_address(), out.buffer_address(), fill & 0xFFFFFFFF, *starts])],
    )
    fp.run_program(
        [gathered, out],
        fp.program_descriptor([kernel], cbs),
        meta=fp.program_meta(NAME, "global_ids", outputs=((out, None),)),
    )
    return out
