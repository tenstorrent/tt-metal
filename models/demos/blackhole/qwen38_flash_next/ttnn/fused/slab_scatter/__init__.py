# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The residual write of a prefill slab from the devices' partial sums over the four-device line, as one program.

A line reduce-scatter that adds in flight carries three quarters of the partial over its busiest hop, but stores and rounds it on every
device on the way.  Here the quarters go straight to their owners, into the L1 of the cores that add the four parts once and write
``residual + sum x coefficient`` while the rest is on its way: the busiest hop carries four quarters, but the links are the only thing
waited for (kernels/scatter_layout.h)."""

from __future__ import annotations

from dataclasses import dataclass

import ttnn

from ...contracts import TP_SIZE
from .. import gr_fold
from .. import program as fp

NAME = "slab_scatter"
SLICE = 20  # tiles of one device's hidden
LINKS, BANKS, BRANCHES, SLOTS = 2, 8, 4, 20
BF16, BFP8 = ttnn.bfloat16, ttnn.bfloat8_b
# (link, forward) of each hub; one address and one place on every device
HUBS = {(link, forward): ttnn.CoreCoord(2 * link + forward, 0) for link in range(LINKS) for forward in (0, 1)}


@dataclass
class _Counters:
    calls: object
    ready: list  # by parity
    landed: list  # on every core, by sender without the owner

    def addresses(self) -> list[int]:
        return [int(ttnn.get_global_semaphore_address(s)) for s in (self.calls, *self.ready, *self.landed)]


_COUNTERS: dict[int, _Counters] = {}


def _set(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def prepare(mesh) -> bool:
    """The counters of ``mesh`` (once, before any trace capture); False when it is not four devices with two links between neighbours."""

    if (
        TP_SIZE != 4
        or not isinstance(mesh, ttnn.MeshDevice)
        or tuple(int(v) for v in mesh.shape) != (1, TP_SIZE)
        or gr_fold.ring_route()
        or int(mesh.dram_grid_size().x) != BANKS
        or gr_fold.line(mesh).links < LINKS
    ):
        return False
    if id(mesh) not in _COUNTERS:
        grid = mesh.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        counter = lambda: ttnn.create_global_semaphore(mesh, cores, 0)
        _COUNTERS[id(mesh)] = _Counters(
            counter(), [counter() for _ in range(2)], [counter() for _ in range(TP_SIZE - 1)]
        )
    return True


def serves(mesh) -> bool:
    """Whether :func:`prepare` took ``mesh``."""

    return id(mesh) in _COUNTERS


def write_partial(residual, partial, coefficients, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """``[1, 4, T, 640]`` bf16: ``residual + rows x coefficient[branch]`` (``slab_gr.write``), where ``rows`` are this device's quarter of
    the columns of the devices' ``partial`` ``[1, 1, T, 2560]`` (bf16 or bfp8, interleaved in DRAM) summed."""

    mesh, dtype, tile_rows = partial.device(), partial.dtype, int(partial.shape[2]) // fp.TILE
    if (
        not serves(mesh)
        or tuple(partial.shape) != (1, 1, tile_rows * fp.TILE, TP_SIZE * SLICE * fp.TILE)
        or tile_rows * SLICE % BANKS
        or dtype not in (BF16, BFP8)
        or partial.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    ):
        raise ValueError(
            f"{NAME} takes [1, 1, T, 2560] tiles in the DRAM of a prepared mesh, got {partial.shape} {dtype}"
        )
    bytes_, bank_pages = fp.TILE_BYTES[dtype], tile_rows * SLICE // BANKS
    unit_tiles = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // bytes_
    units = -(-bank_pages // unit_tiles) * BANKS
    grid, taken = mesh.compute_with_storage_grid_size(), {(c.x, c.y) for c in HUBS.values()}
    writers = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
    writers = writers[: min(len(writers), units) // LINKS * LINKS]
    hub_set, write_set = _set(HUBS.values()), _set(writers)
    coef_rows = (SLICE - 1 + (unit_tiles - 1) * BANKS) // SLICE + 1

    # first: a slab whose residual stays in L1 needs it above the hole the landing buffer leaves
    out = fp.allocate((1, BRANCHES, tile_rows * fp.TILE, SLICE * fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    # cb_parts is the tensor the peers' packets land in: one address on every core and device
    part_tiles = -(-units // len(writers)) * TP_SIZE * unit_tiles
    shard = ttnn.ShardSpec(write_set, (part_tiles * fp.TILE, fp.TILE), ttnn.ShardOrientation.ROW_MAJOR)
    parts = fp.allocate(
        (1, 1, len(writers) * part_tiles * fp.TILE, fp.TILE), dtype, ttnn.TILE_LAYOUT, mesh,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard),
    )  # fmt: skip

    named = dict(
        devices=TP_SIZE, slice=SLICE, tile_rows=tile_rows, links=LINKS, banks=BANKS, branches=BRANCHES, unit_tiles=unit_tiles,
        writers=len(writers), tile_bytes=bytes_, slots=SLOTS,
    )  # fmt: skip
    source = lambda file: fp.kernel_source(NAME, file)
    counters = _COUNTERS[id(mesh)].addresses()
    landed = counters[-(TP_SIZE - 1) :]
    virtual = lambda c: mesh.worker_core_from_logical_core(c)
    write_xy = [int(v.x) | int(v.y) << 16 for v in map(virtual, writers)]
    at = lambda *tensors: [t.buffer_address() for t in tensors]
    accessors = lambda *tensors: [a for t in tensors for a in fp.accessor_args(t)]
    cb = lambda index, tiles: fp.cb_descriptor(index, BF16, fp.TILE_BYTES[BF16], tiles, write_set)
    cbs = [
        fp.cb_descriptor(0, ttnn.uint32, unit_tiles * bytes_, SLOTS, hub_set), ttnn.cb_descriptor_from_sharded_tensor(1, parts),
        cb(2, 2 * BRANCHES * unit_tiles), cb(3, 2 * BRANCHES * coef_rows), cb(4, unit_tiles), cb(16, BRANCHES * unit_tiles),
    ]  # fmt: skip
    inputs = (partial, residual, coefficients)

    def kernels(rank, connections):
        senders = []
        for (link, forward), core in HUBS.items():
            opposite = virtual(HUBS[link, 1 - forward])
            arguments = [rank, link, forward, *at(parts), int(opposite.x), int(opposite.y), *counters, *write_xy]
            senders.append((core, [*arguments, *connections.get((link, forward), [])]))
        each = lambda *arguments: [(c, [*arguments, i]) for i, c in enumerate(writers)]
        return [
            fp.data_kernel(
                source("hub_reader.cpp"), hub_set, accessors(partial),
                [(core, [rank, *hub, *at(partial)]) for hub, core in HUBS.items()], named=named, processor=1, noc=1,
            ),
            fp.data_kernel(  # over NoC 0 the way to the routers is short and a third more gets through than over NoC 1
                source("hub_sender.cpp"), hub_set, [], senders, named=named, processor=0, noc=0,
            ),
            fp.reader_kernel(
                source("write_reader.cpp"), write_set, accessors(*inputs),
                [(c, [*at(*inputs), rank, i, *landed]) for i, c in enumerate(writers)], named=named,
            ),
            fp.compute_kernel(source("write_compute.cpp"), write_set, [], each(), named=named, fp32_dest=True),
            fp.writer_kernel(source("write_writer.cpp"), write_set, accessors(out), each(*at(out)), named=named),
        ]  # fmt: skip

    geometry = gr_fold.line(mesh)
    program = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, node) in enumerate(geometry.ranks()):
        seed = fp.program_descriptor(kernels(rank, {}), cbs=cbs, semaphores=[])
        connections = {}
        for (link, forward), core in HUBS.items():
            peer = rank + (1 if forward else -1)
            if 0 <= peer < TP_SIZE:  # nothing past the ends of the line
                connections[link, forward] = list(
                    ttnn.setup_fabric_connection(mesh, node, geometry.nodes[peer], link, seed, core)
                )
        program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels(rank, connections), semaphores=list(seed.semaphores), cbs=list(cbs)
        )
    ttnn.generic_op([*inputs, parts, out], program)
    ttnn.deallocate(parts)
    return fp.stamp_topology(out, residual, 3)
