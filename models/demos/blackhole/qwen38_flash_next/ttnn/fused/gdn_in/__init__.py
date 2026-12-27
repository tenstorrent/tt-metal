# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_in``: the GDN decode input (block all-gather 640 -> 2560 and the 2560 x 4160 qkvzab projection) as ONE program.

An exchange core all-gathers row 0 of the four 640-wide slices over the TP4 line from inside the program
(``kernels/xchg.cpp`` on ``halfprog``: 1280 B per device, sequence flags, no barrier, no reset, line or ring) and
multicasts the gathered row to every core; 8 x WORKERS_PER_BANK cores stream their weight columns from their nearest
DRAM bank from program start (``mm_reader.cpp``), expand the row into in0 tiles (``mm_writer.cpp``) and run the matmul
(``mm_compute.cpp``, fp32 dest). Replaces ``_all_gather_hidden`` + ``_project`` (all_gather, DRAM-sharded linear,
S2I). Opt-in: ``QWEN38_FUSED=gdn_in``; the per-mesh buffers are created at GDN construction, before any capture.
``QWEN38_GDN_IN_STAMPS=1`` writes per-core stage stamps (wall-clock ticks) to ``resources(mesh).stamps``.

``gdn_in_rows`` (default on) is the MTP verify's form: rows 0..R-1 of the 32-row input tile travel (R x 1280 B per
device), the workers expand them into the in0 tiles and write the output tile's R rows (rows past R zero) and its q|k|v
tiles into the rows state's ``qkv``. Matmul rows are independent, so it keeps the 1-row program's bits: those of the
verify chain it replaces (all_gather, DRAM-sharded linear, S2I, qkv slice).
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Any

import ttnn
from loguru import logger

from .. import halfprog
from .. import program as fp
from ..registry import BITWISE, ULP, FusedKernel, register

NAME = "gdn_in"
TP_SIZE = 4
HIDDEN = 2560
LOCAL_HIDDEN = HIDDEN // TP_SIZE
PROJECTION_WIDTH = 4160
TILES = LOCAL_HIDDEN // fp.TILE
CHUNK = TILES * 64  # row 0 of a BF16 tile: the face-0 and face-1 halves, 2 x 32 B
SLOT = TP_SIZE * CHUNK
K_TILES = HIDDEN // fp.TILE
OUT_TILES = PROJECTION_WIDTH // fp.TILE
KB = 8
NC = 3
W_DEPTH_BLOCKS = 4
WORKERS_PER_BANK = 6
# lane measurement knobs: readers per bank (a divisor of BANK_TILES / NC... 1, 2, 3, 6) and weight CB depth ("full" = the
# whole slice, so it streams from program start without back-pressure)
WORKERS_ENV, DEPTH_ENV = "QWEN38_GDN_IN_WORKERS", "QWEN38_GDN_IN_DEPTH"
# the rows form's weight CB depth ("full" / "ring") and weight blocks in flight per reader (> 1 needs "full"), read
# when the program is built; defaults: the 4-block ring, one block in flight
ROWS_DEPTH_ENV, ROWS_READ_DEPTH_ENV = "QWEN38_GDN_IN_ROWS_DEPTH", "QWEN38_GDN_IN_ROWS_READ_DEPTH"
# the rows form's workers, read when the rows resources are made: core gdn_core's in-proj strips (3 readers
# per bank, 6 contiguous columns each, the whole slice in the weight CB); wide (default) WORKERS_PER_BANK readers per bank on
# strips of their own beside the GR read's cores (prefetch tags of their own); ring the nearest-bank workers with the
# 4-block weight ring. 1 with QWEN38_GDN_IN_ROWS_PREFETCH: the GR read in front prefetches the first weight blocks
# into the strips (``rows_prefetch``)
ROWS_STRIPS_ENV, ROWS_PREFETCH_ENV = "QWEN38_GDN_IN_ROWS_STRIPS", "QWEN38_GDN_IN_ROWS_PREFETCH"
ROWS_STRIPS = "wide"
# wide: weight blocks per reader the GR read prefetches (of K_TILES / KB)
ROWS_PREFETCH_BLOCKS_ENV, ROWS_PREFETCH_BLOCKS = "QWEN38_GDN_IN_ROWS_PREFETCH_BLOCKS", 6
# lane measurement knob: the weight passed in is bank-blocked (halfprog.block_weight with this placement)
BLOCKED_ENV = "QWEN38_GDN_IN_BLOCKED"
# lane measurement knobs: the readers' NoC (1 = NCRISC's default) and the NoC the bank -> worker placement assumes
READER_NOC_ENV, ASSIGN_NOC_ENV = "QWEN38_GDN_IN_READER_NOC", "QWEN38_GDN_IN_ASSIGN_NOC"
BANK_TILES = 18  # decode_matmul's two-reader layout of the 2560 x 4160 weight: 576 columns per bank
SEM_PACKED, SEM_READY, SEM_ROW = 0, 1, 2
CB_IN0, CB_W, CB_ORDER, CB_STAMP, CB_XSCRATCH, CB_STAGING, CB_OUT = 0, 1, 2, 7, 8, 9, 16
MARKS_BYTES = 64  # behind the stage's rows (gr_span/kernels/gr_span.h STAGE_MARKS)
STAMPS_ENV = "QWEN38_GDN_IN_STAMPS"
ROWS_NAME = "gdn_in_rows"
MAX_ROWS = 8
CONSUMER_ROWS_MAX = 16  # inside gr_span
SHORT_TILE_ROWS = (4, 8, 16)  # row counts that are a tile height whose face runs are whole 64 B words
PACKET_BYTES = 2560  # the largest fabric packet the row collectives send on this mesh
QKV_TILES = 2560 // fp.TILE  # the q|k|v columns lead the projection
NONE = 0xFF  # the kernels' "no semaphore"
EVERY_BANK, SPAN_TILES = 0xFF, 88  # kernels/weight_ahead.h; gr_span.WEIGHT_TILES
HELD_START_US = 3  # behind the first small reads of the boundary program
HELD_TILES_MAX = 240  # of a worker's weights: what fits the L1 beside the experts' program
# the fused-half hooks off (the standalone program)
NO_POST = {"post_semaphore": NONE, "post_x": 0, "post_y": 0}
# xchg.cpp's GR head exchanges (ttnn/fused/gr_head, inside gdn_core with QWEN38_GDN_CORE_GR=1), off
GR_OFF = {
    "gr_on": 0,
    "gr_staged_sem": NONE,
    "gr_flag_sem": NONE,
    "gr_slot_bytes": 0,
    "gr_packets": 1,
    "gr_u_bytes": 0,
    "gr_ln_bytes": 0,
    "gr_cast_gathered": 0,
    "gr_cast_ln": 0,
    "gr_stg_u": 0,
    "gr_stg_ln": 0,
    "gr_stg_block": 0,
}
NO_PROJ = {"proj_semaphore": NONE, "proj_count": 0, "proj_ready_semaphore": NONE, **GR_OFF}
XCHG = fp.kernel_source(NAME, "xchg.cpp")
MM_READER = fp.kernel_source(NAME, "mm_reader.cpp")
MM_COMPUTE = fp.kernel_source(NAME, "mm_compute.cpp")
MM_WRITER = fp.kernel_source(NAME, "mm_writer.cpp")
_RESOURCES: dict[int, "Resources"] = {}


class Resources:
    """Per mesh: the group, the placement and the persistent buffers the program addresses (fixed for the mesh's life)."""

    def __init__(self, mesh, rows: int = 1, core=None, transient=None) -> None:
        """``transient``: the resources of :func:`lanes_consumer`, whose rows another program gathers: no landing buffer, and
        the stage is that group's."""

        most = MAX_ROWS if transient is None else CONSUMER_ROWS_MAX
        if not 1 <= rows <= most:
            raise ValueError(f"gdn_in carries 1..{most} rows, got {rows}")
        self.rows = rows
        self.group = halfprog.Group(mesh)
        # ``core``: gdn_core's resources, whose in-proj strips, weight CB and prefetch tags this program takes
        self.core = core
        self.read_depth = 1
        self.last_sequence = 0  # the prefetch sequence the last program built on gdn_core's strips expects (0: none)
        if core is not None:
            from .. import gdn_core

            self.workers_per_bank = core.in_wpb
            self.reader_noc = int(os.environ.get(gdn_core.IN_READER_NOC_ENV, "") or 0)
            self.placement = getattr(core, "rows_placement", None) or _core_strips(mesh, core)
            self.read_depth = core.in_read_depth
        else:
            self.workers_per_bank = int(os.environ.get(WORKERS_ENV, "") or WORKERS_PER_BANK)
            self.reader_noc = int(os.environ.get(READER_NOC_ENV, "") or 1)
            assign_noc = int(os.environ.get(ASSIGN_NOC_ENV, "") or 0)
            self.placement = halfprog.Placement(mesh, self.workers_per_bank, roles={"xchg": 1}, reader_noc=assign_noc)
        if self.placement.banks * BANK_TILES * fp.TILE < PROJECTION_WIDTH:
            raise ValueError(f"gdn_in expects 8 DRAM banks of {BANK_TILES} tiles, got {self.placement.banks}")
        self.xchg = self.placement.role_cores["xchg"][0]
        self.per = BANK_TILES // self.workers_per_bank
        if BANK_TILES % self.workers_per_bank or self.per % NC:
            raise ValueError(
                f"{self.workers_per_bank} readers per bank do not split {BANK_TILES} tiles into {NC}-tile chunks"
            )
        self.chunks = self.per // NC
        self.w_pages = (
            K_TILES * self.per
            if core is not None or os.environ.get(DEPTH_ENV, "") == "full"
            else W_DEPTH_BLOCKS * KB * NC
        )
        self.stamps_on = os.environ.get(STAMPS_ENV, "") == "1"
        self.blocked = os.environ.get(BLOCKED_ENV, "") == "1"
        self.round = None if transient is not None else halfprog.RoundBuffers(mesh, self.xchg, SLOT * rows)
        self.stage = halfprog.CastBuffer(self.placement, SLOT * rows + MARKS_BYTES, transient)
        self.stamps = halfprog.Stamps(self.placement)

    def read_stamps(self):
        return self.stamps.read({"xchg": [self.xchg], "workers": self.placement.worker_cores})


def resources(mesh) -> Resources:
    key = id(mesh)
    if key not in _RESOURCES:
        _RESOURCES[key] = Resources(mesh)
    return _RESOURCES[key]


def rows_resources(mesh, rows: int, transient=None) -> Resources:
    """The rows form's resources (its own landing, stage and counters), one per mesh and row count, on the workers
    QWEN38_GDN_IN_ROWS_STRIPS names (the nearest-bank ring when its strips are not available)."""

    key = (id(mesh), rows)
    if key not in _RESOURCES:
        core = _strips(
            mesh, None if transient is None else "wide"
        )  # the lanes' boundary program was laid out for those
        try:
            _RESOURCES[key] = Resources(mesh, rows, core=core, transient=transient)
        except RuntimeError as error:
            if core is None:
                raise
            logger.warning(f"{ROWS_NAME}: the strips are not available, the ring serves: {error}")
            _RESOURCES[key] = Resources(mesh, rows, transient=transient)
    return _RESOURCES[key]


def _strips(mesh, mode: str | None = None):
    """The strips (and prefetch tags) the rows form takes: gdn_core's resources or ``WideStrips``; None: the ring."""

    from ..registry import enabled

    mode = mode or os.environ.get(ROWS_STRIPS_ENV, "") or ROWS_STRIPS
    if mode == "wide":
        try:
            return WideStrips(mesh)
        except RuntimeError as error:  # a grid without room for the strips beside the GR read
            logger.warning(f"{ROWS_NAME}: {ROWS_STRIPS_ENV}=wide off on this grid: {error}")
            return None
    if mode != "core" or not enabled("gdn_core"):
        return None
    from .. import gdn_core

    core = gdn_core.resources(mesh)
    if core.layout != "strips":
        logger.warning(f"{ROWS_NAME}: {ROWS_STRIPS_ENV}=core needs gdn_core's strips layout, got {core.layout}")
        return None
    return core


class WideStrips:
    """WORKERS_PER_BANK in-proj readers per bank on strips beside the GR read's cores, with prefetch tags of their own:
    the attributes ``gdn_core.Prefetch`` and the rows program read from gdn_core's resources."""

    def __init__(self, mesh) -> None:
        from .. import gdn_core, gr_recip_last

        avoid = tuple(sorted(gr_recip_last.merged_cells(mesh)))
        self.placement = halfprog.Placement(mesh, WORKERS_PER_BANK, roles={"xchg": 1}, avoid=avoid, strips=True)
        self.rows_placement = self.placement
        self.xchg = self.placement.role_cores["xchg"][0]
        self.in_wpb = WORKERS_PER_BANK
        self.in_workers = self.placement.workers
        self.in_per = BANK_TILES // WORKERS_PER_BANK
        self.in_nc = NC
        self.in_w_pages = K_TILES * self.in_per
        self.in_read_depth = gdn_core.IN_READ_DEPTH
        self.prefetch = True
        cells = halfprog.core_set([c for c, _, _ in self.in_workers])
        self.tags = [ttnn.create_global_semaphore(mesh, cells, 0) for _ in range(3)]
        self._blocks = int(os.environ.get(ROWS_PREFETCH_BLOCKS_ENV, "") or ROWS_PREFETCH_BLOCKS)

    def tag_defines(self, role: str) -> list:
        from .. import gdn_core

        defines = [d for d in gdn_core.Resources.tag_defines(self, role) if d[0] != "GDN_W_PREFETCH_BLOCKS"]
        return defines + [("GDN_W_PREFETCH_BLOCKS", str(self._blocks))]


def _core_strips(mesh, core) -> halfprog.Placement:
    """gdn_core's in-proj strips (the same cells: its weight CB address and prefetch tags) with an exchange core; its
    out-proj strips and every other cell are fillers."""

    source = core.placement
    pl = halfprog.Placement(
        mesh,
        core.in_wpb,
        roles={"xchg": 1},
        strip_out=source.strip_out,
        reader_noc=source.reader_noc,
        avoid=source.avoid,
    )
    if pl.workers != core.in_workers:
        raise RuntimeError(f"{ROWS_NAME}: the strips differ from gdn_core's in-proj workers")
    pl.fillers = pl.fillers + [c for c, _, _ in pl.out_workers]
    pl.out_workers = []
    return pl


def rows_prefetch(gdn, rows_state):
    """The in-proj prefetch the GR read in front of this rows state's ``gdn_in_rows`` carries, or None."""

    res = _RESOURCES.get((id(gdn.mesh_device), _rows_of(rows_state)))
    if os.environ.get(ROWS_PREFETCH_ENV, "") != "1" or res is None or res.core is None or res.core.tags is None:
        return None
    if gdn.weights.projection_dtype != ttnn.bfloat8_b:
        return None
    from .. import gdn_core

    return gdn_core.Prefetch(gdn.weights.qkvzab, res.core)


def packets(rows: int) -> int:
    """Equal packets per device chunk (rows x 1280 B), each at most PACKET_BYTES and a multiple of 16 B."""

    chunk = rows * CHUNK
    count = 1
    while chunk % count or chunk // count > PACKET_BYTES or (chunk // count) % 16:
        count += 1
    return count


def rows_piece(rows: int) -> int:
    """halfprog::rows_piece: one tile's read of face 0 and the 64 B aligned head of face 1."""

    return 512 + (rows * 32 + 63) // 64 * 64


def _rows_ready(res: Resources) -> tuple[int, int]:
    pl = res.placement
    return halfprog.ready_globals(pl.mesh, (ROWS_NAME, res.rows, tuple(res.xchg), pl.ncores - 1), pl.full)


@dataclass(frozen=True)
class _Columns:
    """How a projection's output tiles are split: ``per_bank`` workers a bank, ``chunks`` x ``nc`` columns each, of a weight
    with ``bank`` columns a bank, ``out`` of all of them real. Where they do not divide the bank's columns the last workers
    begin early: they make some of the columns before theirs again."""

    bank: int
    per_bank: int
    chunks: int
    nc: int
    out: int

    @property
    def per(self) -> int:
        return self.chunks * self.nc

    def first(self, i: int) -> int:
        """The first column in its bank of the bank's worker ``i``."""

        return min(i * self.per, self.bank - self.per)


def lane_columns(weight, res: "Resources", ahead: bool) -> _Columns:
    """The split of a DRAM width-sharded weight of any width over (some of) ``res``'s workers: as many a bank as leave every
    one of them columns of its own, in chunks of at most four. Unless the program before reads weights ``ahead`` that number
    divides the bank's columns: the DRAM banks set the pace, and what two workers make is read twice."""

    bank = int(weight.memory_config().shard_spec.shape[1]) // fp.TILE
    for per_bank in range(res.workers_per_bank, 0, -1):
        per = -(-bank // per_bank)
        nc = next((n for n in (3, 4, 2, 1) if per % n == 0), 0)
        if nc and ((per_bank - 1) * per < bank if ahead else per_bank * per == bank):
            return _Columns(bank, per_bank, per // nc, nc, int(weight.shape[3]) // fp.TILE)
    raise ValueError(f"{NAME}: no split of {bank} columns a bank")


def lane_worker_cores(columns: _Columns, res: "Resources") -> list:
    return [c for c, _, i in res.placement.workers if i < columns.per_bank]


def _l1_region(mesh, cores: list, size: int):
    """``size`` bytes at one L1 address of each of ``cores``."""

    shard = ttnn.ShardSpec(halfprog.core_set(cores), [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR)
    config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
    return fp.allocate((1, 1, len(cores), size // 4), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, config)


@dataclass(frozen=True)
class WeightAhead:
    """The weights of the boundary program into a layer, ``gr_span``'s and the projection's, read into ``region`` by the
    program before (kernels/weight_ahead.h) as far as that one leaves the DRAM banks idle. The boundary program reads the
    rest."""

    weight: Any
    span_weight: Any
    columns: _Columns
    runs: dict  # worker core -> (bank, address in it)
    region: Any
    count: int  # the address of the number of blocks read, on every worker
    blocks: int  # of KB x nc tiles that a projection worker's region holds
    below: int  # the free bytes under it, where the circular buffers are

    @staticmethod
    def allocate(weight, span, span_weight) -> "WeightAhead":
        """``span``: ``gr_span``'s resources, ``span_weight`` its weights of the read into the layer. A worker's part of the
        projection that is larger than the region streams through it."""

        res = rows_resources(weight.device(), span.rows)
        columns, tile = lane_columns(weight, res, True), fp.TILE_BYTES[ttnn.bfloat8_b]
        first, bank_run = span_weight.buffer_address(), SPAN_TILES // res.placement.banks * tile
        runs = {c: (EVERY_BANK, first + j * bank_run) for j, c in enumerate(span.workers)}
        first = weight.buffer_address()
        runs |= {c: (b, first + columns.first(i) * tile) for c, b, i in res.placement.workers if i < columns.per_bank}
        most = HELD_TILES_MAX
        blocks = min(columns.chunks * K_TILES, most // columns.nc) // KB
        size = max(SPAN_TILES, blocks * KB * columns.nc) * tile
        mesh = weight.device()
        region = _l1_region(mesh, list(runs), size)
        below = int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
        # the number of blocks: in the router's region, which the experts' program is done with by then
        count = span.router_region().buffer_address()
        return WeightAhead(weight, span_weight, columns, runs, region, count, blocks, below)

    @property
    def whole(self) -> bool:
        """Whether a projection worker's region holds all of its weights."""

        return self.blocks * KB == self.columns.chunks * K_TILES

    @contextlib.contextmanager
    def above(self):
        """L1 tensors allocated in here lie above the region, once the program that read it has released what was there: the
        allocator would rather fill the smaller hole below."""

        take = lambda: _l1_region(self.region.device(), list(self.runs), self.below)  # noqa: E731
        fillers = [take()]
        while fillers[-1].buffer_address() > self.region.buffer_address():  # a hole above it: filled first, freed again
            fillers.append(take())
        filler = fillers.pop()
        for other in fillers:
            ttnn.deallocate(other)
        try:
            yield
        finally:
            ttnn.deallocate(filler)

    @property
    def defines(self) -> list:
        c = self.columns
        return [
            ("WEIGHT_AHEAD_BANK", str(c.bank)),
            ("WEIGHT_AHEAD_CHUNKS", str(c.chunks)),
            ("WEIGHT_AHEAD_NC", str(c.nc)),
            ("WEIGHT_AHEAD_BLOCKS", str(self.blocks)),
            ("WEIGHT_AHEAD_COUNT", str(self.count)),
        ]

    def args(self, core) -> list[int]:
        """``core``'s region (0: it is no worker), bank and address in the bank."""

        if core not in self.runs:
            return [0, 0, 0]
        return [self.region.buffer_address(), *self.runs[core]]

    @property
    def io(self) -> list:
        return [self.weight, self.span_weight, self.region]


def _worker_parts(
    weight, out, res: Resources, *, do_mm: int = 1, qkv=None, row_sem=SEM_ROW, caster=None, ready=None, start_sem=NONE,
    columns: _Columns | None = None, ahead: WeightAhead | None = None, follow: bool = False, most: int | None = None,
):  # fmt: skip
    """``(kernels, cbs)`` of the projection workers: they raise the caster (``caster``: its NoC core, by default this
    program's exchange core) once, stream their weight columns from program start, and run on the rows in ``res.stage``
    once ``row_sem`` is 1; ``start_sem``: hold the weight stream until it is 1. ``ready``: the caster's started count when another program than this one's runs them.
    ``columns``: the split of another weight than the GDN's (:func:`lane_columns`). ``follow``: the rows are taken device by
    device, by the stage's marks (:func:`follows`). ``ahead``: the first blocks
    were read by the program before. ``most``: the weights stream through a buffer of at most that many tiles."""

    rows = res.rows
    pl = res.placement
    w_pages, read_depth = res.w_pages, res.read_depth
    workers = pl.workers
    lanes = columns
    if columns is None:
        columns = _Columns(BANK_TILES, res.workers_per_bank, res.chunks, NC, OUT_TILES)
    else:
        workers = [w for w in workers if w[2] < columns.per_bank]
        w_pages = K_TILES * columns.per if res.core is not None else W_DEPTH_BLOCKS * KB * columns.nc
    ring = None if most is None else most // (KB * columns.nc)
    if ahead is not None:
        w_pages = ahead.blocks * KB * columns.nc
    elif ring is not None:
        w_pages = ring * KB * columns.nc
    if rows > 1 and res.core is None and os.environ.get(ROWS_DEPTH_ENV, "") == "full":
        w_pages = K_TILES * res.per
        read_depth = int(os.environ.get(ROWS_READ_DEPTH_ENV, "") or 1)
    xn = pl.noc(res.xchg) if caster is None else caster
    w_set = halfprog.core_set([c for c, _, _ in workers])
    # rows x 32 tiles are the packed rows of the stage as they lie: no expansion, and a quarter of the matmul's steps
    short = rows in SHORT_TILE_ROWS
    if short:
        tile, tile_bytes = (rows, fp.TILE), rows * 64
        row_cbs = [
            fp.cb_on_tensor(CB_IN0, res.stage.tensor, ttnn.bfloat16, tile_bytes, K_TILES, w_set, tile=tile),
            fp.cb_descriptor(CB_OUT, ttnn.bfloat16, tile_bytes, 2 * columns.nc, w_set, tile=tile),
        ]
    else:
        row_cbs = [
            fp.cb_descriptor(CB_IN0, ttnn.bfloat16, 2048, K_TILES, w_set),
            fp.cb_descriptor(CB_OUT, ttnn.bfloat16, 2048, 2 * columns.nc, w_set),
        ]
    cbs = [
        *row_cbs,
        fp.cb_descriptor(CB_W, ttnn.bfloat8_b, fp.TILE_BYTES[ttnn.bfloat8_b], w_pages, w_set)
        if ahead is None
        else fp.cb_on_tensor(CB_W, ahead.region, ttnn.bfloat8_b, fp.TILE_BYTES[ttnn.bfloat8_b], w_pages, w_set),
        fp.cb_descriptor(CB_STAGING, ttnn.bfloat16, 2048, columns.nc, w_set),
        fp.cb_descriptor(CB_STAMP, ttnn.bfloat16, 64, 2, w_set),
    ]
    stamps = int(res.stamps_on)
    tile_bytes = fp.TILE_BYTES[ttnn.bfloat8_b]
    reader_ct = [
        CB_W,
        K_TILES,
        KB,
        columns.chunks,
        columns.nc,
        columns.bank,
        tile_bytes,
        do_mm,
        NONE if follow else SEM_READY,
        CB_STAMP,
    ]
    # on gdn_core's strips: the GR read in front may have prefetched the first blocks into this weight CB
    reader_defines, prefetch_rt = [], []
    if res.core is not None:
        from .. import gdn_core

        reader_defines = res.core.tag_defines("CONSUME")
        res.last_sequence = gdn_core.expected_sequence(weight)
        prefetch_rt = [res.last_sequence]
    if ahead is not None:
        # what is left of the weights is little: it does not wait for gr_span's
        reader_defines = [("GDN_W_HELD", str(ahead.blocks)), ("GDN_W_START_DELAY", str(HELD_START_US * 1350))]
        prefetch_rt, start_sem = [ahead.count, ahead.region.buffer_address()], NONE
    elif ring is not None:
        reader_defines = [("GDN_W_STREAM", str(ring))]
    if ready is not None:
        reader_defines = list(reader_defines) + [("HALFPROG_READY_STARTED", str(ready)), ("HALFPROG_READY_CALLS", "0")]
    reader_rt = [
        (ttnn.CoreCoord(*c), [weight.buffer_address(), b, columns.first(i), xn.x, xn.y, *prefetch_rt])
        for c, b, i in workers
    ]
    compute_ct = [CB_IN0, CB_W, CB_OUT, K_TILES, KB, columns.chunks, columns.nc, do_mm]
    writer_ct = [
        CB_IN0,
        CB_OUT,
        K_TILES,
        KB,
        row_sem,
        columns.chunks,
        columns.nc,
        do_mm,
        CB_STAMP,
        stamps,
        columns.out,
        CB_STAGING,
    ]
    writer_ct += fp.accessor_args(out) + res.stamps.accessor_args()
    writer_defines = [("GDN_IN_ROWS", str(rows))] if rows > 1 else []
    qkv_rt = []
    if short:
        writer_defines.append(("GDN_IN_SHORT_TILES", "1"))
    if qkv is not None:
        writer_ct += fp.accessor_args(qkv)
        writer_defines.append(("GDN_IN_QKV", str(QKV_TILES)))
        qkv_rt = [qkv.buffer_address()]
    compute_defines = (
        [] if lanes is None else [("GDN_MM_CT", "1")]
    )  # a chunk's columns in one call: 2 us less at 8 rows
    if follow:
        order = [("GDN_MM_ORDER", str(CB_ORDER))]
        cbs.append(fp.cb_descriptor(CB_ORDER, ttnn.uint32, 64, TP_SIZE, w_set))
        compute_defines = [("GDN_MM_CT", "1"), ("GDN_MM_SLICES", str(TP_SIZE)), *order]
        writer_defines += [
            ("GDN_IN_SLICES", str(TP_SIZE)),
            ("HALFPROG_READY_STARTED", str(ready)),
            ("HALFPROG_READY_CALLS", "0"),
            *order,
        ]
        qkv_rt = [*(qkv_rt or [0]), xn.x, xn.y]
    stage = res.stage.address()
    writer_rt = [
        (
            ttnn.CoreCoord(*c),
            [
                stage,
                out.buffer_address(),
                b * columns.bank + columns.first(i),
                res.stamps.address(),
                pl.page(c),
                *qkv_rt,
            ],
        )
        for c, b, i in workers
    ]
    kernels = [
        fp.data_kernel(
            MM_READER,
            w_set,
            reader_ct,
            reader_rt,
            processor=1,
            noc=res.reader_noc,
            named={"start_semaphore": start_sem, "blocked": int(getattr(res, "blocked", 0)), "depth": read_depth},
            defines=reader_defines,
        ),
        fp.compute_kernel(
            MM_COMPUTE, w_set, compute_ct, fidelity=ttnn.MathFidelity.HiFi2, fp32_dest=True, defines=compute_defines
        ),
        fp.data_kernel(
            MM_WRITER,
            w_set,
            writer_ct,
            writer_rt,
            processor=0,
            noc=1 - res.reader_noc,
            named=NO_POST,
            defines=writer_defines,
        ),
    ]
    return kernels, cbs


def program(hidden, weight, out, res: Resources, *, do_xchg: int = 1, do_mm: int = 1, qkv=None):
    """The mesh program: ``hidden`` local [1,1,1,640] bf16 (any interleaved buffer), ``weight`` the 2-reader
    DRAM-sharded [2560, 4160] BF8 qkvzab, ``out`` local [1,1,1,4160] bf16 interleaved. With ``res.rows`` > 1,
    ``hidden`` / ``out`` are row tiles ([1,1,T,640] / [1,1,32,4160]) and ``qkv`` ([1,1,32,2560] bf16 interleaved, or
    None) receives the output's q|k|v tiles."""

    rows = res.rows
    pl = res.placement
    x_set = halfprog.core_set([res.xchg])
    worker_kernels, cbs = _worker_parts(weight, out, res, do_mm=do_mm, qkv=qkv)
    cbs += [
        fp.cb_descriptor(CB_STAMP, ttnn.bfloat16, 64, 2, x_set),
        fp.cb_descriptor(CB_XSCRATCH, ttnn.bfloat16, TILES * rows_piece(rows), 1, x_set),
    ]
    semaphores = [fp.semaphore_descriptor(i, pl.full) for i in (SEM_PACKED, SEM_READY, SEM_ROW)]
    group = res.group
    xchg_ct = [group.devices, group.code, TILES, CHUNK * rows, do_xchg, SEM_PACKED, SEM_READY, SEM_ROW, pl.ncores - 1]
    xchg_ct += [CB_STAMP, CB_XSCRATCH, int(res.stamps_on)] + fp.accessor_args(hidden) + res.stamps.accessor_args()
    fixed = worker_kernels + pl.filler_kernel(SEM_READY, res.xchg)
    xchg_defines = group.defines()
    if rows > 1:
        xchg_defines = list(xchg_defines) + [("GDN_IN_ROWS", str(rows)), ("GDN_IN_PACKETS", str(packets(rows)))]
    core = ttnn.CoreCoord(*res.xchg)

    def exchange(rank, backward, forward):
        base = [rank, *res.round.args(), hidden.buffer_address(), res.stage.address(), *pl.full_rect_args()]
        base += [res.stamps.address(), pl.page(res.xchg)]
        return [
            fp.reader_kernel(
                XCHG, x_set, xchg_ct, [(core, base + list(backward))], defines=xchg_defines, named=NO_PROJ
            ),
            fp.writer_kernel(XCHG, x_set, xchg_ct, [(core, base + list(forward))], defines=xchg_defines, named=NO_PROJ),
        ]

    # the rows form raises `ready` on global semaphores (a raise on a program semaphore can land before the caster's
    # launch initializes it)
    ready = _rows_ready(res) if rows > 1 else None
    return halfprog.mesh_program(
        group, fixed, cbs, semaphores, exchange_core=res.xchg, exchange_kernels=exchange, ready=ready
    )


def follows(res: Resources, columns: _Columns | None) -> bool:
    """Whether a consumer's workers can take the rows device by device: they hold their whole weight, and the rows' tiles are
    the stage's."""

    return (
        res.core is not None
        and res.rows in SHORT_TILE_ROWS
        and (columns is not None or res.w_pages == K_TILES * res.per)
    )


def rows_consumer(
    weight,
    out,
    res: Resources,
    qkv=None,
    columns: _Columns | None = None,
    ahead: WeightAhead | None = None,
    most: int | None = None,
):
    """The projection workers as a consumer inside another program (``gr_span.Consumer``): that program gathers the rows
    into ``res.stage`` and raises the start and row semaphores on every worker. ``most``: as :func:`_worker_parts`'."""

    from .. import gr_span

    follow = follows(res, columns) and (most is None if ahead is None else ahead.whole)

    def build(caster, started):
        semaphores = dict(row_sem=gr_span.SEM_FLAG, start_sem=gr_span.SEM_START)
        return _worker_parts(
            weight,
            out,
            res,
            qkv=qkv,
            caster=caster,
            ready=started,
            columns=columns,
            ahead=ahead,
            follow=follow,
            most=most,
            **semaphores,
        )

    extra = () if qkv is None else (qkv,)
    held = () if ahead is None else (ahead.region,)
    return gr_span.Consumer(
        cores=res.placement.worker_cores if columns is None else lane_worker_cores(columns, res),
        build=build,
        io=(weight, *held, res.stage.tensor, res.stamps.tensor, *extra, out),
        outputs=tuple((tensor, 3) for tensor in (out, *extra)),
        follows=follow,
    )


def verify_consumer(gdn, rows_state):
    """``(consumer, projected)`` for ``rows_state``'s next ``GDN.forward_rows_partial``: its projection workers and the
    ``[1, 1, 32, 4160]`` L1 tile row they write, as ``gdn_in_rows`` leaves it (``rows_state.qkv`` lands too where the
    body reads it)."""

    mesh = gdn.mesh_device
    out = fp.allocate((1, 1, fp.TILE, PROJECTION_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    from .. import gdn_rows_scan

    # the solve form keeps its own FIR window
    qkv = None if gdn_rows_scan.solves(gdn_rows_scan.buffers_of(rows_state)) else rows_state.qkv
    return rows_consumer(gdn.weights.qkvzab, out, rows_resources(mesh, _rows_of(rows_state)), qkv=qkv), out


def lanes_consumer(weight, rows: int, ahead: WeightAhead | None = None, most: int | None = None):
    """``(consumer, projected)`` for the input projection of the lanes pass's next layer: ``rows`` rows x ``weight``, a DRAM
    width-sharded bf8 [2560, W], into the ``[1, 1, 32, W]`` L1 tile row. ``ahead``: what the program before read of it;
    ``most``: the tiles of it that a core has room for (None: all).
    """

    mesh, width = weight.device(), int(weight.shape[3])
    out = fp.allocate((1, 1, fp.TILE, width), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    res = rows_resources(mesh, rows)
    columns = lane_columns(weight, res, False) if ahead is None else ahead.columns
    return rows_consumer(weight, out, res, columns=columns, ahead=ahead, most=most), out


def run(hidden, weight, out, res: Resources):
    io = [hidden, res.round.land, res.stage.tensor, weight, res.stamps.tensor, out]
    return fp.run_program(
        io, program(hidden, weight, out, res), meta=fp.program_meta(NAME, "decode", outputs=[(out, 3)])
    )


def run_rows(hidden, weight, out, res: Resources, qkv=None):
    extra = [] if qkv is None else [qkv]
    io = [hidden, res.round.land, res.stage.tensor, weight, res.stamps.tensor, *extra, out]
    outputs = [(out, 3)] + [(tensor, 3) for tensor in extra]
    meta = fp.program_meta(ROWS_NAME, "verify_rows", outputs=outputs)
    return fp.run_program(io, program(hidden, weight, out, res, qkv=qkv), meta=meta)


def gdn_in(gdn, hidden_sharded):
    """``(projected, replicated_reference, release_reference)`` at the chain site: projected [1,1,1,4160] L1 as
    ``_project`` returns it; the reference is the persistent landing buffer (not released)."""

    mesh = hidden_sharded.device()
    res = resources(mesh)
    out = fp.allocate((1, 1, 1, PROJECTION_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    run(hidden_sharded, gdn.weights.qkvzab, out, res)
    fp.stamp_topology(res.round.land, hidden_sharded, None)
    return out, res.round.land, False


def gdn_in_composed(gdn, hidden_sharded):
    full_hidden = gdn._all_gather_hidden(hidden_sharded)
    return gdn._project(full_hidden), full_hidden, True


def admits(gdn, hidden_sharded) -> bool:
    weights = gdn.weights
    mesh = hidden_sharded.device()
    return (
        tuple(hidden_sharded.shape) == (1, 1, 1, LOCAL_HIDDEN)
        and hidden_sharded.dtype == ttnn.bfloat16
        and hidden_sharded.layout == ttnn.TILE_LAYOUT
        and not hidden_sharded.is_sharded()
        and weights.projection_dtype == ttnn.bfloat8_b
        and weights.decode_dram_workers_per_bank == 2
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
        and int(mesh.dram_grid_size().x) == 8
    )


def _rows_of(rows_state) -> int:
    return int(getattr(getattr(rows_state, "constants", None), "rows", 0))


def attach_rows(gdn, rows_state) -> Resources | None:
    """The rows form's resources and ready semaphores for a new verify rows state (before any capture), or None when
    it does not qualify; ``admits_rows`` then refuses too."""

    from ..registry import enabled

    if not enabled(ROWS_NAME) or not _qualifies_rows(gdn, rows_state):
        return None
    res = rows_resources(gdn.mesh_device, _rows_of(rows_state))
    _rows_ready(res)
    return res


def _qualifies_rows(gdn, rows_state) -> bool:
    """Shapes and layouts only: the 32-row verify tile, 2..MAX_ROWS rows, the 2-reader BF8 weight on a 1 x 4 mesh of
    8-bank chips, a device ``qkv`` tile."""

    constants = getattr(rows_state, "constants", None)
    qkv = getattr(rows_state, "qkv", None)
    weights = gdn.weights
    mesh = gdn.mesh_device
    try:
        return (
            getattr(constants, "tile_rows", 0) == fp.TILE
            and 2 <= _rows_of(rows_state) <= MAX_ROWS
            and getattr(rows_state, "owns_body", True)
            and callable(getattr(qkv, "buffer_address", None))
            and tuple(qkv.shape) == (1, 1, fp.TILE, QKV_TILES * fp.TILE)
            and qkv.dtype == ttnn.bfloat16
            and not qkv.is_sharded()
            and weights.projection_dtype == ttnn.bfloat8_b
            and weights.decode_dram_workers_per_bank == 2
            and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
            and int(mesh.dram_grid_size().x) == 8
        )
    except (AttributeError, TypeError):
        return False


def gdn_in_rows(gdn, hidden_rows, rows_state):
    """``(projected, replicated_reference, release_reference)`` at the verify rows site: projected [1,1,32,4160] L1
    interleaved as ``_project_rows_linear`` returns it, with ``rows_state.qkv`` landed; the reference is the
    persistent landing buffer (not released)."""

    mesh = hidden_rows.device()
    res = rows_resources(mesh, _rows_of(rows_state))
    out = fp.allocate((1, 1, fp.TILE, PROJECTION_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    run_rows(hidden_rows, gdn.weights.qkvzab, out, res, qkv=rows_state.qkv)
    fp.stamp_topology(res.round.land, hidden_rows, None)
    return out, res.round.land, False


def gdn_in_rows_composed(gdn, hidden_rows, rows_state):
    full_hidden = gdn._all_gather_rows(hidden_rows, _rows_of(rows_state))
    projected = gdn._project_rows_linear(full_hidden, rows_state)
    gdn._land_rows_qkv(projected, rows_state)
    return projected, full_hidden, True


def admits_rows(gdn, hidden_rows, rows_state) -> bool:
    """The attached rows state (its resources exist) and a bf16 interleaved row tile of the local hidden rows."""

    rows = _rows_of(rows_state)
    if (id(gdn.mesh_device), rows) not in _RESOURCES or not _qualifies_rows(gdn, rows_state):
        return False
    try:
        return (
            tuple(hidden_rows.shape) in ((1, 1, fp.TILE, LOCAL_HIDDEN), (1, 1, rows, LOCAL_HIDDEN))
            and hidden_rows.dtype == ttnn.bfloat16
            and hidden_rows.layout == ttnn.TILE_LAYOUT
            and not hidden_rows.is_sharded()
        )
    except (AttributeError, TypeError):
        return False


register(
    FusedKernel(
        name=ROWS_NAME,
        replaces="the GDN verify rows' all_gather, DRAM-sharded qkvzab linear, S2I and qkv landing slice as one program "
        "(gdn_in on R rows: the in-kernel line gather of the rows, the nearest-bank matmul, the q|k|v tiles written by "
        "the workers)",
        tolerance=BITWISE,
        fused=gdn_in_rows,
        composed=gdn_in_rows_composed,
        gate=None,
        admits=admits_rows,
    )
)


register(
    FusedKernel(
        name=NAME,
        replaces="the GDN decode's all_gather 640 -> 2560, DRAM-sharded qkvzab linear and S2I as one program with an "
        "in-kernel line exchange; ULP class (one fp32 dest accumulation over K), opt-in",
        tolerance=ULP,
        fused=gdn_in,
        composed=gdn_in_composed,
        gate=None,
        admits=admits,
    )
)
