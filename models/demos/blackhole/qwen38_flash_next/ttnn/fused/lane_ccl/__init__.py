# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lane_ccl``: the hidden gather and the output reduce-scatter of a pass of up to 16 rows, over both links of the
line.

The rows fill at most faces 0 and 1 of each tile, so a tile travels as one 1 KB run (``kernels/lane_ccl.h`` states the
protocol). One hub core per link sends, one packet per group of tiles, and a group's packets land on the core that
finishes it: the gather's copies them into the output pages, the reduce-scatter's sums them in fp32 and rounds once.
``prepare`` creates each mesh's persistent landing buffers and counters before any trace capture; without it the
callers keep their other collectives."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import ttnn

from .. import gr_fold
from .. import program as fp

NAME = "lane_ccl"
ENV = "QWEN38_LANE_CCL"
TP_SIZE = gr_fold.TP_SIZE
BF16 = ttnn.bfloat16
HALF = fp.TILE_BYTES[BF16] // 2
ROWS_MAX = 16
SLICE = 20  # tiles of one device's hidden
LINKS = 2
HUBS = gr_fold.TRANSPORT["partials"]
LINK_TILES = SLICE // LINKS
GROUPS = 4  # per link: packets of 3, 3, 2 and 2 tiles
GROUP_TILES = 3
# the landing buffer has eight slots, of a group's tiles or (more rows) of a packet of qsa_lanes: 24 or 32 KB per core
SLOT_BYTES = {8: GROUP_TILES * HALF, ROWS_MAX: 4096}
LANDS = tuple(ttnn.CoreCoord(2 + i, 1) for i in range(LINKS * GROUPS))
PARITIES = 2
ALIGN = 64  # DRAM reads land at the address's offset in 64 bytes
CB_STAGE, CB_IN, CB_OUT = 0, 1, 2
SEM_READY, SEM_DONE = 0, 1


@dataclass
class _Mesh:
    landing: Any
    landing_address: int
    counters: tuple  # global semaphores: arrivals of even calls, of odd calls, calls made (of either collective)
    rows: int  # the most a pass has, a key of SLOT_BYTES

    @property
    def counter_addresses(self) -> list[int]:
        return [int(ttnn.get_global_semaphore_address(s)) for s in self.counters]


_STATE: dict[int, _Mesh] = {}


def _set(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def prepare(mesh, transient=None, *, rows: int = ROWS_MAX) -> bool:
    """The landing buffers and counters of ``mesh`` for passes of up to ``rows`` rows (once, before any trace capture; a
    later call may not ask for more: the L1 they take is the prefill's programs'); False when the mesh is not four
    devices with two links between neighbours. With ``transient`` (``transient_l1.TransientL1``) the landing buffers are that
    group's: there while it is allocated."""

    if (
        TP_SIZE != 4
        or os.environ.get(ENV, "1") == "0"
        or not isinstance(mesh, ttnn.MeshDevice)
        or tuple(int(v) for v in mesh.shape) != (1, TP_SIZE)
        or gr_fold.line(mesh).links < LINKS
    ):
        return False
    rows = min(most for most in SLOT_BYTES if min(rows, ROWS_MAX) <= most)
    if id(mesh) in _STATE:
        if _STATE[id(mesh)].rows < rows:
            raise RuntimeError(f"{NAME} is prepared for {_STATE[id(mesh)].rows} rows a pass, not {rows}")
    else:
        cores = _set(HUBS + LANDS)
        words = (PARITIES * TP_SIZE * SLOT_BYTES[rows] + ALIGN) // 4
        config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
        )
        make = lambda: fp.allocate(  # noqa: E731
            (1, 1, len(HUBS + LANDS), words), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, config
        )
        landing = make() if transient is None else None
        counters = tuple(ttnn.create_global_semaphore(mesh, cores, 0) for _ in range(3))
        state = _STATE[id(mesh)] = _Mesh(None, 0, counters, rows)

        def land(tensor):
            state.landing = tensor
            state.landing_address = 0 if tensor is None else -(-tensor.buffer_address() // ALIGN) * ALIGN

        if transient is None:
            land(landing)
        else:
            transient.add(make, land)
    return True


def release(mesh) -> None:
    state = _STATE.pop(id(mesh), None)
    if state is not None and state.landing is not None:
        ttnn.deallocate(state.landing)


def prepared(mesh) -> bool:
    return id(mesh) in _STATE


def serves(mesh, rows: int) -> bool:
    """Whether ``rows`` rows on ``mesh`` run here (a mesh ``prepare`` accepted, and its landing buffers are there)."""

    state = _STATE.get(id(mesh))
    return state is not None and state.landing is not None and 1 <= rows <= state.rows


def state(mesh) -> _Mesh:
    """The landing buffers and counters, for another program that exchanges one packet per peer and landing core."""

    return _STATE[id(mesh)]


def _admits(tensor, rows: int, tiles: int) -> bool:
    shape = tuple(tensor.shape)
    return (
        serves(tensor.device(), rows)
        and shape[:2] == (1, 1)
        and rows <= shape[2] <= fp.TILE
        and shape[3] == tiles * fp.TILE
        and tensor.dtype == BF16
        and tensor.layout == ttnn.TILE_LAYOUT
    )


def admits_gather(hidden, rows: int) -> bool:
    return _admits(hidden, rows, SLICE)


def admits_reduce_scatter(partial, rows: int) -> bool:
    return _admits(partial, rows, TP_SIZE * SLICE)


def route() -> list[tuple[str, str]]:
    return [("QWEN38_RING_ROUTE", "1")] if gr_fold.ring_route() else []


def slots(mesh) -> list[tuple[str, str]]:
    """The define of every kernel that includes kernels/lane_ccl.h."""

    return [("LANE_SLOT_BYTES", str(SLOT_BYTES[_STATE[id(mesh)].rows]))]


def _half_cb(index: int, pages: int, cores) -> ttnn.CBDescriptor:
    return fp.cb_descriptor(index, BF16, HALF, pages, cores, tile=(16, 32))


def _hub(make, file: str, source, rank: int, landing: int, counters, connections):
    """The hubs' sending kernel of one direction: each link's landing cores are the targets of its packets."""

    mesh, runtime = source.device(), []
    for link in range(LINKS):
        lands = map(mesh.worker_core_from_logical_core, LANDS[link * GROUPS : (link + 1) * GROUPS])
        targets = [v for p in lands for v in (p.x, p.y)]
        runtime.append(
            (HUBS[link], [rank, link, source.buffer_address(), landing, *counters, *targets, *connections[link]])
        )
    return make(
        fp.kernel_source(NAME, file), _set(HUBS), fp.accessor_args(source), runtime, defines=[*route(), *slots(mesh)]
    )


def mesh_program(mesh, kernels, cbs, semaphores) -> "ttnn.MeshProgramDescriptor":
    """``kernels(rank, backward, forward)`` per device, with every hub's fabric connection arguments."""

    geometry = gr_fold.line(mesh)
    empty = [[] for _ in range(LINKS)]
    program = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, node) in enumerate(geometry.ranks()):
        seed = fp.program_descriptor(kernels(rank, empty, empty), cbs=cbs, semaphores=semaphores)
        connect = lambda peer: [  # noqa: E731  (nothing past the ends of a line)
            (
                list(ttnn.setup_fabric_connection(mesh, node, geometry.nodes[peer % TP_SIZE], link, seed, HUBS[link]))
                if gr_fold.ring_route() or 0 <= peer < TP_SIZE
                else []
            )
            for link in range(LINKS)
        ]
        backward, forward = connect(rank - 1), connect(rank + 1)
        program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels(rank, backward, forward), semaphores=list(seed.semaphores), cbs=list(cbs)
        )
    return program


def gather(hidden, rows: int, memory_config, *, out_rows: int | None = None):
    """``ttnn.all_gather(hidden, dim=3)`` of the first ``rows`` rows of a ``[1, 1, R, 640]`` bf16 tile: bitwise those
    rows of ``[1, 1, out_rows, 2560]`` (default R rows). The rows from 16 on are zero."""

    if not admits_gather(hidden, rows):
        raise ValueError(f"{NAME}.gather takes 1..{ROWS_MAX} rows of a [1, 1, R, 640] bf16 tile after prepare")
    mesh = hidden.device()
    state = _STATE[id(mesh)]
    out_rows = int(hidden.shape[2]) if out_rows is None else out_rows
    out = fp.allocate((1, 1, out_rows, TP_SIZE * SLICE * fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    hubs, lands = _set(HUBS), _set(LANDS)
    source, target = fp.accessor_args(hidden), fp.accessor_args(out)
    counters = state.counter_addresses

    def kernels(rank, backward, forward):
        def land(make):
            args = [hidden.buffer_address(), out.buffer_address(), state.landing_address, *counters]
            runtime = [(core, [rank, group, *args]) for group, core in enumerate(LANDS)]
            return make(
                fp.kernel_source(NAME, "land.cpp"),
                lands,
                [int(out_rows > ROWS_MAX), *source, *target],
                runtime,
                defines=slots(mesh),
            )

        hub = lambda make, links: _hub(  # noqa: E731
            make, "gather.cpp", hidden, rank, state.landing_address, counters, links
        )
        return [hub(fp.reader_kernel, backward), hub(fp.writer_kernel, forward)] + [
            land(fp.reader_kernel),
            land(fp.writer_kernel),
        ]

    cbs = [_half_cb(CB_STAGE, LINK_TILES, hubs), _half_cb(CB_OUT, 3 * GROUP_TILES, lands)]
    semaphores = [fp.semaphore_descriptor(SEM_READY, hubs), fp.semaphore_descriptor(SEM_DONE, hubs)]
    meta = fp.program_meta(NAME, "gather", outputs=((out, None),))
    fp.run_program([hidden, out], mesh_program(mesh, kernels, cbs, semaphores), meta=meta)
    return out


def reduce_scatter(partial, rows: int, *, out_rows: int | None = None):
    """``ttnn.reduce_scatter(partial, dim=3)`` of the first ``rows`` rows of a ``[1, 1, R, 2560]`` bf16 tile, summed
    in fp32 and rounded once: ``[1, 1, out_rows, 640]`` bf16 in DRAM (default R rows). The rows from 16 on are not
    written."""

    if not admits_reduce_scatter(partial, rows):
        raise ValueError(f"{NAME}.reduce_scatter takes 1..{ROWS_MAX} rows of a [1, 1, R, 2560] bf16 tile after prepare")
    mesh = partial.device()
    state = _STATE[id(mesh)]
    out = fp.allocate((1, 1, out_rows or int(partial.shape[2]), SLICE * fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    hubs, sums = _set(HUBS), _set(LANDS)
    cbs = [
        _half_cb(CB_STAGE, 3 * LINK_TILES, hubs),
        _half_cb(CB_IN, TP_SIZE * GROUP_TILES, sums),
        _half_cb(CB_OUT, GROUP_TILES, sums),
    ]
    counters = state.counter_addresses
    source, target = fp.accessor_args(partial), fp.accessor_args(out)

    def kernels(rank, backward, forward):
        hub = lambda make, links: _hub(  # noqa: E731
            make, "scatter.cpp", partial, rank, state.landing_address, counters, links
        )

        def each(*args):
            return [(core, [rank, group, *args]) for group, core in enumerate(LANDS)]

        return [
            hub(fp.reader_kernel, backward),
            hub(fp.writer_kernel, forward),
            fp.reader_kernel(
                fp.kernel_source(NAME, "sum_reader.cpp"),
                sums,
                source,
                each(partial.buffer_address(), state.landing_address, *counters),
                defines=slots(mesh),
            ),
            fp.writer_kernel(
                fp.kernel_source(NAME, "sum_writer.cpp"), sums, target, each(out.buffer_address(), counters[2])
            ),
            fp.compute_kernel(fp.kernel_source(NAME, "sum_compute.cpp"), sums, [], each(), fp32_dest=True),
        ]

    semaphores = [fp.semaphore_descriptor(SEM_DONE, hubs)]
    meta = fp.program_meta(NAME, "reduce_scatter", outputs=((out, None),))
    fp.run_program([partial, out], mesh_program(mesh, kernels, cbs, semaphores), meta=meta)
    return out
