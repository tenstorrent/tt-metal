# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``row_linear``: up to 16 rows times a DRAM-sharded BFP8 weight, one or two output columns per core.

With this many rows the products are cheap and the weight's bytes set the time, so each core streams its own columns
straight from their bank on both NoCs into L1 while the activation arrives, and no core waits for another. The
activation is read by every core: hand it in L1 interleaved."""

from __future__ import annotations

import ttnn

from .. import program as fp

NAME = "row_linear"
ROWS_MAX = 16
WIDE = 80  # above this many output tiles a core takes two neighbouring columns
CB_X, CB_LOW, CB_HIGH, CB_OUT = 0, 1, 2, 3
BF16 = ttnn.bfloat16


def _runs(columns: int, bank_columns: int, width: int) -> list[tuple[int, int, int, int]]:
    """(bank, first column in the bank, first output column, columns) of every core's run, bank after bank in turn."""

    runs = []
    for bank, first in enumerate(range(0, columns, bank_columns)):
        for at in range(0, min(bank_columns, columns - first), width):
            runs.append((at, bank, first + at, min(width, bank_columns - at, columns - first - at)))
    return [(bank, at, out, count) for at, bank, out, count in sorted(runs)]


_PLACES: dict[tuple, list] = {}


def _places(mesh, banks: tuple[int, ...]) -> list[ttnn.CoreCoord]:
    """A core for every run in turn, given the runs' banks. Every core reads its bank on both NoCs, and which links the
    streams share decides the rate (the same program took 34 to 80 us): a run goes to its bank's side of the grid, to
    the column nearest the bank, there to the free row nearest one of the bank's two ports."""

    grid = mesh.compute_with_storage_grid_size()
    height = int(grid.y)
    key = (id(mesh), banks)
    if key not in _PLACES:
        ports = [
            mesh.get_optimal_dram_bank_to_logical_worker_assignment(noc) for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
        ]
        homes = sorted({int(core.x) for core in ports[0]})
        side_of = lambda x: max(home for home in homes if home <= x)  # noqa: E731
        free = [(x, y) for x in range(int(grid.x)) for y in range(height)]
        places = []
        for bank in banks:
            home = int(ports[0][bank].x)
            rows = [int(port[bank].y) for port in ports]

            def distance(cell):
                x, y = cell
                row = min(min(abs(y - r), height - abs(y - r)) for r in rows)
                return row + 4 * abs(x - home) + (0 if side_of(x) == home else 12), cell

            cell = min(free, key=distance)
            free.remove(cell)
            places.append(ttnn.CoreCoord(*cell))
        _PLACES[key] = places
    return _PLACES[key]


def admits(x, weight, rows: int) -> bool:
    shape, config = tuple(weight.shape), weight.memory_config()
    return (
        1 <= rows <= ROWS_MAX
        and tuple(x.shape)[:2] == (1, 1)
        and x.dtype == BF16
        and x.layout == ttnn.TILE_LAYOUT
        and len(shape) == 4
        and shape[2] == int(x.shape[3])
        and weight.dtype == ttnn.bfloat8_b
        and config.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
        and config.buffer_type == ttnn.BufferType.DRAM
    )


def linear(x, weight, rows: int, *, fidelity, memory_config=ttnn.L1_MEMORY_CONFIG):
    """``x @ weight`` for the first ``rows`` <= 16 rows of ``x`` ``[1, 1, R, K]`` bf16 TILE: ``[1, 1, 32, N]`` bf16
    TILE, its rows from 16 on zero. fp32 accumulation over the whole of K, one rounding."""

    if not admits(x, weight, rows):
        raise ValueError(f"{NAME} takes 1..{ROWS_MAX} bf16 rows and a DRAM width-sharded bf8 weight")
    mesh = x.device()
    k_tiles, columns = int(weight.shape[2]) // fp.TILE, int(weight.shape[3]) // fp.TILE
    if k_tiles % 2:
        raise ValueError(f"{NAME} splits K over two readers, got {k_tiles} tiles")
    bank_columns = int(weight.memory_config().shard_spec.shape[1]) // fp.TILE
    grid = mesh.compute_with_storage_grid_size()
    width = 2 if columns > WIDE else 1
    runs = _runs(columns, bank_columns, width)
    if len(runs) > int(grid.x) * int(grid.y):
        raise ValueError(f"{NAME} needs {len(runs)} cores for {columns} output tiles")
    placed = list(zip(_places(mesh, tuple(run[0] for run in runs)), runs))
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core, _ in placed])
    out = fp.allocate((1, 1, fp.TILE, columns * fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    half, tile = fp.TILE_BYTES[BF16] // 2, fp.TILE_BYTES[weight.dtype]
    cbs = [
        fp.cb_descriptor(CB_X, BF16, half, k_tiles, cores, tile=(16, 32)),
        fp.cb_descriptor(CB_LOW, weight.dtype, tile, k_tiles // 2 * width, cores),
        fp.cb_descriptor(CB_HIGH, weight.dtype, tile, k_tiles // 2 * width, cores),
        fp.cb_descriptor(CB_OUT, BF16, half, 2 * width, cores, tile=(16, 32)),
    ]
    x_args = [x.buffer_address()]
    args = lambda run: [weight.buffer_address() + run[1] * tile, run[0], run[3]]  # noqa: E731
    common = [k_tiles, bank_columns * tile, tile, width]
    kernels = [
        fp.reader_kernel(
            fp.kernel_source(NAME, "reader.cpp"),
            cores,
            [*common, *fp.accessor_args(x)],
            [(core, [*args(run), i, *x_args]) for i, (core, run) in enumerate(placed)],
        ),
        fp.writer_kernel(
            fp.kernel_source(NAME, "writer.cpp"),
            cores,
            [*common, *fp.accessor_args(out)],
            [(core, [*args(run), out.buffer_address(), run[2]]) for core, run in placed],
        ),
        fp.compute_kernel(
            fp.kernel_source(NAME, "compute.cpp"),
            cores,
            [k_tiles, width],
            [(core, [run[3]]) for core, run in placed],
            fidelity=fidelity,
            fp32_dest=True,
        ),
    ]
    meta = fp.program_meta(NAME, "linear", outputs=((out, 3),))
    fp.run_program([x, weight, out], fp.program_descriptor(kernels, cbs), meta=meta)
    return out
