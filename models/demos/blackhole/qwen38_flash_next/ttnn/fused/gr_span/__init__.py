# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_span``: from one half's local block partial to the next half's gathered input rows, as ONE program: the row
reduce-scatter, the gated-residual write of that half, the gated-residual read of the next one, and the gather of its
output (four programs otherwise), for the MTP verify's four rows (and the draft's one, which runs
as four), two users' eight or four users' sixteen.

The residual is split over 20 workers by local hidden tile column, not by weight column: worker j holds tile column j of
the four branches, so the write, the statistics, the normalization, its K tiles of the down projection, its N tiles of
the up projection and the gate all run on tiles it already has. Only sums and gathers leave a core:

1. the hub (row_ccl's core, slots and counters) exchanges the block partial's slices; worker j pulls tile j of the four
   ranks' slices, sums them, adds ``block x inj_b`` to its residual tiles (written back in place) and posts its row sums
   of x^2;
2. the hub gathers the row sums, takes ``rsqrt(mean + eps)`` and multicasts it; worker j normalizes and multiplies its four
   K tiles with its 4 x 11 weight tiles; workers 0..10 each sum one partial column over the workers;
3. the hub gathers the partials; the reducers sum the ranks, apply silu and the hub multicasts the low-rank tiles (the last
   reducer writes the next injection); worker j multiplies them with its 10 x 4 up weights and sums the gated branches;
4. the hub gathers the hidden rows (unless the caller wants each device's own slice, which the workers write themselves)
   and hands them to the consumer: a tile tensor, or the ``stage`` region every core of the
   grid holds (``gdn_in``'s), with the consumer's own workers in this program (``consumer``).

A worker's weights are one contiguous run in each DRAM bank (:func:`block_weights`), read while round 1 is in flight.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from typing import Any

import torch

import ttnn

from ...contracts import TP_SIZE
from .. import gr_fold, halfprog, row_ccl, started, transient_l1
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, enabled, register

NAME = "gr_span"
LANES_ENV = "QWEN38_LANES_SPAN"
ROWS, BRANCHES, WORKERS, REDUCERS, RANK_TILES = 4, 4, 20, 11, 10
HIDDEN, LOCAL = 2560, 640
WEIGHT_TILES, BANKS = 88, 8
BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
T16, T32, T8 = 2048, 4096, 1088
SEMAPHORES = 4
CB_W = 3  # kernels/gr_span.h
SEM_FLAG, SEM_START = 0, 1  # on the consumer's cores: the rows are in the stage; the weights here have landed
LINKS = {ROWS: (row_ccl.LINK,), 2 * ROWS: (row_ccl.LINK,), 4 * ROWS: (0, 1)}  # the fabric links of the hub's exchanges
SPAN_ROWS = (ROWS, 2 * ROWS, 4 * ROWS)  # one user's rows, two users' and four users'


def _buffers(rows: int) -> tuple[dict, dict, dict]:
    """kernels/gr_span.h for ``rows`` x 32 tiles: index -> (dtype, page bytes, pages[, tile rows]) of the landing buffers
    (first on workers and hub alike), the workers' and the hub's."""

    s16, s32, recip = rows * 64, rows * 128, rows * BRANCHES * 4
    stat_tiles = -(-recip // 128)  # gr_span.h STAT_TILES
    land = {0: (FP32, recip, 1), 1: (BF16, s16, RANK_TILES, rows), 2: (FP32, s32, WORKERS, rows)}
    workers = {
        3: (BF8, T8, WEIGHT_TILES),
        4: (FP32, s32, BRANCHES, rows),
        5: (BF16, s16, BRANCHES, rows),
        6: (BF16, s16, BRANCHES, rows),
        7: (BF16, s16, TP_SIZE, rows),
        8: (BF16, T16, 1),
        9: (FP32, s32, BRANCHES, rows),
        10: (FP32, s32, TP_SIZE, rows),
        11: (BF16, s16, 1, rows),
        12: (BF16, s16, BRANCHES, rows),
        13: (BF16, 64, 1),
        14: (FP32, s32, BRANCHES, rows),
        15: (BF16, s16, BRANCHES, rows),
        16: (BF16, s16, BRANCHES, rows),
        17: (FP32, s32, 4, rows),
        18: (FP32, s32, 1, rows),
        19: (BF16, s16, 1, rows),
        20: (BF16, s16, BRANCHES, rows),
        21: (BF16, s16, 1, rows),
        22: (BF16, 1024 + 1024, 1),
        23: (FP32, s32, BRANCHES, rows),
    }
    hub = {
        3: (BF16, row_ccl.slot_bytes(rows), TP_SIZE),
        4: (FP32, T32, TP_SIZE * stat_tiles),
        5: (BF16, T16, 2),
        6: (FP32, T32, stat_tiles),
    }
    return land, workers, hub


KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("worker_reader", "worker_writer", "worker_compute", "hub", "hub_compute", "preload")
}


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def block_weights(down: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """One device's ``down`` [2560, 384] (rank | injection | 0 columns) and ``up`` [384, 2560] in the workers' layout,
    ``[WORKERS x 88 x 32, 32]``.

    Worker j's 88 tiles in L1 order: down [column group][branch][column in the group] (tile rows b x 20 + j), then up
    [rank tile][branch]. Tile i of them is page ``j x 88 + (i % 11) x 8 + i // 11`` of the interleaved tensor, so L1 tiles
    11 k .. 11 k + 10 are one contiguous run in bank k."""

    down_tiles = down.reshape(BRANCHES, WORKERS, 32, 12, 32).permute(0, 1, 3, 2, 4)  # [b][j][c]
    up_tiles = up[: RANK_TILES * 32].reshape(RANK_TILES, 32, BRANCHES, WORKERS, 32).permute(0, 2, 3, 1, 4)  # [k][b][j]
    out = torch.zeros(WORKERS, WEIGHT_TILES, 32, 32, dtype=down.dtype)
    run = WEIGHT_TILES // BANKS
    for i in range(WEIGHT_TILES):
        page = (i % run) * BANKS + i // run
        if i < 48:
            group, branch, column = i // 16, i // 4 % 4, i % 4
            out[:, page] = down_tiles[branch, :, 4 * group + column]
        else:
            rank, branch = divmod(i - 48, BRANCHES)
            out[:, page] = up_tiles[rank, branch]
    return out.reshape(WORKERS * WEIGHT_TILES * 32, 32)


def _constants() -> torch.Tensor:
    """kernels/gr_span.h PAGE_ONES: 32, 16 and WORKERS ones in rows 0 (the hub's column sums over the live rows of its
    stats tiles; the first, transposed, the workers' row sums)."""

    tiles = torch.zeros(3, 32, 32)
    for tile, ones in enumerate((32, 16, WORKERS)):
        tiles[tile, 0, :ones] = 1.0
    return tiles.reshape(1, 1, 3 * 32, 32)


class Resources:
    """The placement, the constant tiles and the started counters of one mesh (created before any trace capture)."""

    def __init__(self, mesh, stage, placement, rows: int) -> None:
        avoid = placement.worker_cores
        self._placement, self._preload, self._preload_bytes = placement, None, 0
        self.mesh, self.rows = mesh, rows
        if rows <= row_ccl.ROWS_MAX:
            row_ccl.prepare(mesh, rows)
            self._slots, self.packed = None, row_ccl.packed_partial(mesh)
        else:  # landing slots, counters and packed partial of its own: row_ccl's hold a verify's rows
            grid = mesh.compute_with_storage_grid_size()
            everywhere = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
            )
            self._slots = row_ccl._new_family(mesh, rows, transient_l1.group(mesh), everywhere)
            self.packed = fp.allocate(
                (1, 1, TP_SIZE, row_ccl.slot_bytes(rows) // 2),
                BF16,
                ttnn.ROW_MAJOR_LAYOUT,
                mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        # a partial and an injection of zeros: the read of residual rows that are whole already
        zeros = lambda shape, layout: ttnn.from_torch(  # noqa: E731
            torch.zeros(shape),
            dtype=BF16,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.nothing = (
            zeros([int(v) for v in self.packed.shape], ttnn.ROW_MAJOR_LAYOUT),
            zeros((1, 1, fp.TILE, BRANCHES), ttnn.TILE_LAYOUT),
        )
        self.line = gr_fold.line(mesh)
        self.hub = (int(row_ccl.HUB.x), int(row_ccl.HUB.y))
        self.stage = stage  # halfprog.CastBuffer of 4 slices of packed rows on the whole grid
        self.workers = halfprog.rectangle(mesh, WORKERS, self.hub, set(avoid) | {self.hub})
        self.constants = ttnn.from_torch(
            _constants(),
            dtype=BF16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        # without a consumer, with the projection's workers, with all idle cores (lanes_head)
        for raisers in (WORKERS, WORKERS + len(avoid), WORKERS + len(self.beside)):
            self.started(raisers)
        self.stamps = None  # measurement: a uint32 page the kernels write their stage marks to (kernels/gr_span.h)

    @property
    def beside(self) -> list:
        """The cores this program leaves idle (without a consumer)."""

        grid = self.mesh.compute_with_storage_grid_size()
        cores = [(x, y) for y in range(int(grid.y)) for x in range(int(grid.x))]
        return [c for c in cores if c not in {*self.workers, self.hub}]

    def reserve_preload(self, bytes_per_core: int, *, transient: bool = False):
        """The persistent L1 region (one address on every core) that :class:`Preload` fills, allocated before any trace.
        ``transient`` (always so for two users): it exists while the mesh's ``transient_l1`` group is allocated."""

        if self._preload is None:
            shared = transient_l1.group(self.mesh) if transient or self._slots is not None else None
            self._preload = halfprog.CastBuffer(self._placement, bytes_per_core, shared)
            self._preload_bytes = bytes_per_core
        if bytes_per_core != self._preload_bytes:
            raise ValueError(f"{NAME}'s preload region holds {self._preload_bytes} B a core, not {bytes_per_core}")
        return self._preload.tensor

    def router_region(self):
        """:meth:`reserve_preload`'s region, reserved before."""

        return self._preload.tensor

    @property
    def spare(self):
        """The lanes' landing slots as a tensor on every core of the grid: free for others on all but the hub."""

        return None if self._slots is None else self.slots.slots

    def pack_in_l1(self) -> None:
        """One user's partials between a half and its boundary program lie in the hub's own L1 while the mesh's
        ``transient_l1`` group is allocated (else ``packed`` is ``row_ccl``'s, in DRAM)."""

        kept, bytes_ = self.packed, row_ccl.slot_bytes(self.rows)
        if self._slots is not None or int(kept.memory_config().buffer_type == ttnn.BufferType.L1):
            raise RuntimeError(f"{NAME}: only one user's partials move to L1, once")
        shard = ttnn.ShardSpec(halfprog.core_set([self.hub]), [TP_SIZE, bytes_ // 2], ttnn.ShardOrientation.ROW_MAJOR)
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        shape = (1, 1, TP_SIZE, bytes_ // 2)
        make = lambda: fp.allocate(shape, BF16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, config)  # noqa: E731
        transient_l1.group(self.mesh).add(make, lambda t: setattr(self, "packed", kept if t is None else t))

    def started(self, raisers: int) -> tuple[int, int]:
        """The hub's (started, calls) pair for programs with ``raisers`` raising cores."""

        return started.started_globals(self.mesh, (NAME, self.rows, raisers), halfprog.core_set([self.hub]))

    @property
    def slots(self):
        """The landing slots and call counters the program's exchanges use (the lanes': only inside their pass)."""

        if self._slots is None:
            return row_ccl._family(self.mesh, NAME, self.rows)
        if self._slots.slots is None:
            raise RuntimeError(
                f"{NAME}'s {self.rows}-row slots are released: their L1 is the prefill's outside the lanes' pass"
            )
        return self._slots


_RESOURCES: dict[tuple[int, int], Resources] = {}


def resources(mesh, rows: int = ROWS) -> Resources:
    """This mesh's resources for ``rows`` rows (one of SPAN_ROWS): ``gdn_in``'s rows stage is the gathered rows' region,
    its workers' cells stay free."""

    key = (id(mesh), rows)
    if key not in _RESOURCES:
        from .. import gdn_in

        if rows not in SPAN_ROWS:
            raise ValueError(f"{NAME} runs on {SPAN_ROWS} rows, not {rows}")
        lanes = rows > row_ccl.ROWS_MAX  # their L1 exists while the lanes' group is allocated (transient_l1)
        projection = gdn_in.rows_resources(mesh, rows, transient_l1.group(mesh) if lanes else None)
        _RESOURCES[key] = Resources(mesh, projection.stage, projection.placement, rows)
    return _RESOURCES[key]


@dataclass(frozen=True)
class Consumer:
    """Programs parts that read the gathered rows in this program: kernels and CBs on ``cores`` (disjoint from gr_span's),
    whose data-movement kernels raise the hub's started count once each core and wait for ``SEM_FLAG`` = 1 before they
    read the stage. ``SEM_START`` = 1: gr_span's own weight reads are over, the DRAM banks are the consumer's."""

    cores: list
    build: Any  # (hub NoC, started count address) -> (kernels, cbs)
    io: tuple = ()
    outputs: tuple = ()
    follows: bool = (
        False  # it takes each device's rows as the stage's marks announce them (kernels/gr_span.h STAGE_MARKS)
    )


@dataclass(frozen=True)
class Preload:
    """A weight of the next program, read while this one leaves the DRAM banks idle: ``run(core)`` names the core's
    ``(bank, offset in the bank)`` or None; its ``bytes`` land in :meth:`Resources.reserve_preload`'s region. ``loading``
    (``expert_rows.Loading``): more for that program on cores beside this one's, whose kernels take their run too."""

    weight: Any
    bytes: int
    run: Any
    loading: Any = None

    def args(self, core, region) -> list[int]:
        run = self.run(core)
        return (
            [0] * 4
            if run is None
            else [self.bytes, run[0], self.weight.buffer_address() + run[1], region.buffer_address()]
        )


def program(
    res: Resources,
    partial,
    residual,
    injection,
    new_injection,
    weights,
    gamma,
    *,
    epsilon,
    out=None,
    consumer=None,
    preload=None,
    held=None,
):
    mesh, rows = res.mesh, res.rows
    region = None if preload is None else res.reserve_preload(preload.bytes)
    preload_args = lambda core: [0] * 4 if preload is None else preload.args(core, region)
    noc = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    hub_noc = noc(res.hub)
    state = res.slots
    stride = row_ccl.slot_stride(state.rows_max)
    half = TP_SIZE * stride
    workers, hub = halfprog.core_set(res.workers), halfprog.core_set([res.hub])
    both = halfprog.core_set(res.workers + [res.hub])
    consumer_cores = [] if consumer is None else list(consumer.cores)
    everyone = halfprog.core_set(res.workers + [res.hub] + consumer_cores)
    raisers = WORKERS + len(consumer_cores)
    started_addr, calls_addr = res.started(raisers)

    cbs = [
        fp.cb_descriptor(i, *spec[:3], cores, *spec[3:])
        for cores, table in zip((both, workers, hub), _buffers(rows))
        for i, spec in table.items()
    ]
    sized = dict(defines=[("GR_SPAN_ROWS", str(rows))])
    # the workers' weights in L1 that the program has there anyway: what was read ahead, or the preload's (not on these cores)
    region_w = (
        held.region if held is not None else None if preload is None or preload.loading is None else preload.loading.up
    )
    if region_w is not None:
        i = next(i for i, cb in enumerate(cbs) if cb.format_descriptors[0].buffer_index == CB_W)
        cbs[i] = fp.cb_on_tensor(CB_W, region_w, BF8, T8, WEIGHT_TILES, workers)
    held_define = [] if held is None else [("GR_SPAN_HELD", str(held.count))]
    semaphores = [fp.semaphore_descriptor(i, everyone) for i in range(SEMAPHORES)]

    first, last = noc(res.workers[0]), noc(res.workers[-1])
    rect = [first.x, first.y, last.x, last.y, WORKERS]
    reducers = [v for c in res.workers[:REDUCERS] for v in (noc(c).x, noc(c).y)]
    addresses = [t.buffer_address() for t in (residual, gamma, injection, res.constants)]
    reader_rt = [
        (
            ttnn.CoreCoord(*c),
            [
                j,
                *addresses,
                hub_noc.x,
                hub_noc.y,
                state.slots_addr,
                stride,
                half,
                state.seq_addr,
                started_addr,
                weights.buffer_address(),
            ]
            + preload_args(c),
        )
        for j, c in enumerate(res.workers)
    ]
    reader_ct = [a for t in (residual, gamma, injection, res.constants, weights) for a in fp.accessor_args(t)]
    target = partial if out is None else out
    whole_tile = out is not None and int(out.shape[2]) == fp.TILE
    local_out = out is not None and int(out.shape[3]) == LOCAL
    writer_ct = [int(whole_tile), int(local_out)] + [
        a for t in (residual, new_injection, target) for a in fp.accessor_args(t)
    ]
    shared = [
        fp.reader_kernel(
            KERNELS["worker_reader"], workers, reader_ct, reader_rt, defines=sized["defines"] + held_define
        ),
        fp.compute_kernel(
            KERNELS["worker_compute"],
            workers,
            [],
            [(ttnn.CoreCoord(*c), [j]) for j, c in enumerate(res.workers)],
            fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest=True,
            **sized,
        ),
        fp.compute_kernel(KERNELS["hub_compute"], hub, [_bits(1.0 / HIDDEN), _bits(epsilon)], fp32_dest=True, **sized),
    ]
    if preload is not None:
        beside = res.beside
        loading = preload.loading
        if loading is not None:
            shared += loading.build(preload_args)
            beside = [c for c in beside if c not in set(loading.cores)]
        beside = [c for c in beside if preload.run(c) is not None]
        if set(beside) & set(consumer_cores):
            raise ValueError(f"{NAME}'s preload and consumer share cores")
        runs = [(ttnn.CoreCoord(*c), preload_args(c)) for c in beside]
        shared.append(fp.reader_kernel(KERNELS["preload"], halfprog.core_set(beside), [], runs, **sized))
    if consumer is not None:
        kernels, consumer_cbs = consumer.build(hub_noc, started_addr)
        shared += kernels
        cbs += consumer_cbs

    grid = mesh.compute_with_storage_grid_size()
    corners = noc((0, 0)), noc((int(grid.x) - 1, int(grid.y) - 1))
    grid_rect = [corners[0].x, corners[0].y, corners[1].x, corners[1].y, int(grid.x) * int(grid.y) - 1]
    hub_ct = [len(consumer_cores), 0 if out is None else 2 if local_out else 1, int(partial.layout == ttnn.TILE_LAYOUT)]
    hub_ct += [a for t in (partial, res.constants, target) for a in fp.accessor_args(t)]
    hub_core = ttnn.CoreCoord(*res.hub)
    hub_sized = dict(
        defines=sized["defines"]
        + [("GR_SPAN_LINKS", str(len(LINKS[rows])))]
        + [("GR_SPAN_FOLLOWED", "1")] * (consumer is not None and consumer.follows)
    )

    def kernels(rank, backward, forward):
        writer_rt = [
            (
                ttnn.CoreCoord(*c),
                [j, target.buffer_address(), residual.buffer_address(), new_injection.buffer_address()]
                + [hub_noc.x, hub_noc.y, state.slots_addr, stride, half, state.seq_addr, rank]
                + reducers,
            )
            for j, c in enumerate(res.workers)
        ]
        hub_rt = [rank, partial.buffer_address(), res.constants.buffer_address(), target.buffer_address()]
        hub_rt += [state.slots_addr, stride, *state.data_addr, state.seq_addr, started_addr, calls_addr, raisers]
        hub_rt += rect + [res.stage.address()] + grid_rect + preload_args(res.hub)
        hub_rt += [v for c in consumer_cores for v in (noc(c).x, noc(c).y)]
        return shared + [
            fp.writer_kernel(KERNELS["worker_writer"], workers, writer_ct, writer_rt, **sized),
            fp.reader_kernel(KERNELS["hub"], hub, hub_ct, [(hub_core, hub_rt + backward)], **hub_sized),
            fp.writer_kernel(KERNELS["hub"], hub, hub_ct, [(hub_core, hub_rt + forward)], **hub_sized),
        ]

    if res.stamps is not None:
        inner = kernels

        def kernels(rank, backward, forward):  # noqa: F811
            built = inner(rank, backward, forward)
            for k in built:
                k.defines = list(k.defines) + [("GR_SPAN_STAMPS", str(res.stamps.buffer_address()))]
            return built

    return row_ccl.line_program(mesh, res.line, kernels, cbs, semaphores, hub_core, LINKS[rows])


def gr_span(
    res: Resources,
    partial,
    residual,
    injection,
    weights,
    gamma,
    *,
    epsilon: float,
    out_memory_config=None,
    out_rows: int | None = None,
    gathered: bool = True,
    consumer=None,
    preload: Preload | None = None,
    held=None,
):
    """``(hidden, new_injection)``.  ``partial``: the finished half's local partial, row_ccl's packed pages (its producer
    filled them) or a [1, 1, 1..32, 2560] bf16 tile row; ``residual`` [1, 4, 32, 640] bf16 DRAM tiles, updated in place
    (the valid rows); ``injection`` that half's coefficient tile [1, 1, 32, 4]; ``weights`` / ``gamma``: the next read's
    blocked weights and fp32 gamma rows. ``hidden`` is the gathered [1, 1, out_rows, 2560] tile row in
    ``out_memory_config`` (``out_rows`` = 32: rows past the valid ones zero; ``gathered`` = False: this device's
    [1, 1, out_rows, 640] slice of it, without the last exchange), or None: the rows are in the stage for ``consumer`` or
    the next program. ``preload``: a weight of the next program. ``held``
    (``gdn_in.WeightAhead``): what the program before read of ``weights``."""

    mesh = res.mesh
    out = None
    if out_memory_config is not None:
        out_rows = res.rows if out_rows is None else out_rows
        if not 1 <= out_rows <= res.rows and out_rows != fp.TILE:
            raise ValueError(f"{NAME} writes {res.rows} rows into 1..{res.rows} or {fp.TILE} rows, got {out_rows}")
        out = fp.allocate(
            (1, 1, out_rows, HIDDEN if gathered else LOCAL), BF16, ttnn.TILE_LAYOUT, mesh, out_memory_config
        )
    new_injection = fp.allocate((1, 1, 32, BRANCHES), BF16, ttnn.TILE_LAYOUT, mesh)
    descriptor = program(
        res,
        partial,
        residual,
        injection,
        new_injection,
        weights,
        gamma,
        epsilon=epsilon,
        out=out,
        consumer=consumer,
        preload=preload,
        held=held,
    )
    io = [partial, residual, injection, weights, gamma, res.constants]
    if out is not None:
        io.append(out)
    if preload is not None:
        io += [preload.weight, res.reserve_preload(preload.bytes)] + (
            [] if preload.loading is None else [*preload.loading.io]
        )
    if held is not None:
        io.append(held.region)
    if consumer is not None:
        io += list(consumer.io)
    fp.run_program(io + [new_injection], descriptor)
    if out is not None:
        fp.stamp_topology(out, residual, None if gathered else 3)
    fp.stamp_topology(new_injection, residual)
    if consumer is not None:
        for tensor, shard_dim in consumer.outputs:
            fp.stamp_topology(tensor, residual, shard_dim)
    return out, new_injection


def wanted() -> bool:
    """Whether the gated-residual weights are also uploaded in this program's layout: for one user's verify, or for two
    users' (LANES_ENV, set by the launcher: it costs 23 MB a DRAM bank)."""

    return enabled(NAME) or lanes_wanted()


def lanes_wanted() -> bool:
    return os.environ.get(LANES_ENV, "") not in ("", "0")


def lane_rows() -> int:
    """The rows of the lanes' largest pass: two users' eight, or four users' sixteen (LANES_ENV = 4)."""

    return 16 if os.environ.get(LANES_ENV, "") == "4" else 8


def serves(mesh, rows: int) -> bool:
    """Whether the verify's layers run their boundaries here: switched on, ``rows`` one of SPAN_ROWS, the TP=4 line. (The
    one-user form can be off beside the lanes'.)"""

    return (
        rows in SPAN_ROWS
        and TP_SIZE == 4
        and (enabled(NAME) if rows == ROWS else lanes_wanted())
        and enabled("gdn_in_rows")
        and row_ccl.packed_input()
        and isinstance(mesh, ttnn.MeshDevice)
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
        and int(mesh.dram_grid_size().x) == BANKS
    )


def composed(partial, state, gr, *, memory_config):
    """The chain this program replaces, from the partial's tile row: ``(hidden, state)`` of the next read."""

    block = row_ccl.row_reduce_scatter(partial, rows=ROWS, out_rows=fp.TILE, fp32_sum=True)
    residual = gr.write_rows(block, state, valid_rows=ROWS)
    ttnn.deallocate(block)
    hidden_rows, state = gr.read_rows(residual, flat_views=True, valid_rows=ROWS)
    hidden = row_ccl.row_gather(hidden_rows, memory_config, rows=ROWS)
    ttnn.deallocate(hidden_rows)
    return hidden, state


register(
    FusedKernel(
        name=NAME,
        replaces="the verify rows' reduce-scatter, gated-residual write, next gated-residual read and hidden gather "
        "(and in front of a GDN layer its input projection)",
        tolerance=COMPONENT,
        fused=gr_span,
        composed=composed,
        component_proof="tests/test_gr_span_device.py against the float reference: residual, hidden and injection rows "
        "within 0.4 %, the projection within 1 % (bfp8 weights)",
    )
)
