# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``expert_rows``: the MoE half of up to 16 rows (the MTP lanes pass) as one program per chip.

The arithmetic is ``split_routed``'s: every chip routes the gathered rows itself, takes its quarter of the intermediate
columns of every expert the rows selected, weights it by the rows' softmax and adds its share of the gated shared
expert. What differs is where the work runs. With many rows the expert union is large (about 90 experts for 16 rows)
and DRAM paces the program, so every core takes an equal share of (expert, intermediate column) units and streams
their weights without waiting for any other core; only the 80 finished partial tiles of each core cross the chip,
once. The router's top 10 runs on one core per row (kernels/expert_rows.h states the roles).

Which experts a pass will need is predictable enough from the last ones (the rows selecting most of them again) to read
some before the router says so: while it runs, and with :func:`preload` already in the program before."""

from __future__ import annotations

import ttnn

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .. import program as fp
from .. import gr_fold, started
from ...bf4 import split_runs_per_bank

NAME = "expert_rows"
ROWS_MAX = 16
HIDDEN = 2560
RECT = (10, 8)
SHARED = 5
SCAN = tuple((x, 9) for x in range(11)) + tuple((x, 8) for x in range(6, 11))
BF16, BF8, BF4, FP32, U32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32, ttnn.uint32
BANKS = 8
HUB = tuple(int(v) for v in (gr_fold.TRANSPORT["partials"][0].x, gr_fold.TRANSPORT["partials"][0].y))  # row_ccl's
EXPERTS = 512
INTER_TILES = 5  # a chip's intermediate tile columns of an expert: its work units
GUESS_COLUMN = 8  # the rectangle's columns from here on have no part in the router
SPLITS = (((0, 2), (2, 2), (4, 1)), ((0, 3), (3, 2)))  # an expert on three cores or two: (first unit, units) each
UP_BYTES, DOWN_BYTES = 160 * 576, 80 * 576  # a unit's gate/up and down tiles
GUESSES_MAX = 64
# experts of the guess: in the program before (after LOAD_AFTER cycles), beside the router
PRELOADED, READ_AHEAD = 16, 0
PRELOADED_LONG = (
    29  # with more than SHORT_ROWS rows, whose down tiles lie in the L1 that the caller spares (:func:`preload`)
)
LOAD_AFTER, ROUTER_AFTER = 8 * 1350, 4 * 1350
AHEAD_BLOCKS = 4  # of the next program's weight, read while the router runs
AHEAD_AFTER = 72  # cores of the rectangle that have their units when the next program's weight starts
SHARE_HELD = 3  # of 4: the share of the other units for a core that has some of the guess
SHARE_BASE, SHARE_ROW = (
    16,
    6,
)  # with more than SHORT_ROWS rows, the share of a core of row y: the NoC serves the last rows first
DOWN_STREAM = 40  # of a shared core's 80 down tiles, the ones in L1 at a time
SHARED_COLUMNS = {4: 3, 8: 2, 16: 1}  # and of its three gate, up and scalar columns, by the height of the rows' tiles
SHORT_ROWS = 8  # up to this many rows run on 8 x 32 tiles, more on 16 x 32 (kernels/expert_rows.h)


SCRATCH = 832  # bytes the scan cores rank a row in, before the leader's copy of the guess page (kernels/scan.cpp)


def staged_tile_rows(rows: int) -> int:
    """The height of the rows' tiles in ``gr_span``'s stage: one user's four rows, two users' eight or four users' sixteen."""

    return next(height for height in (SHORT_ROWS // 2, SHORT_ROWS, ROWS_MAX) if rows <= height)


def _rect_cores() -> list[tuple[int, int]]:
    return [(x, y) for y in range(RECT[1]) for x in range(RECT[0])]


def _set(cores) -> ttnn.CoreRangeSet:
    from ..halfprog import core_set

    return core_set(cores)


def fits(mesh) -> bool:
    grid = mesh.compute_with_storage_grid_size()
    return int(grid.x) >= 11 and int(grid.y) >= 10


def first_guess(mesh):
    """The page of experts a layer's next call reads ahead of its router, with every expert's votes and the scale of
    :class:`Prediction`'s scores: any distinct experts
    to start with, from then on those the rows of the last calls selected most (kernels/scan.cpp). It decides when a weight
    is read, never which are used."""

    import torch

    return ttnn.from_torch(
        torch.cat((torch.arange(GUESSES_MAX), torch.zeros(EXPERTS // 4 + 16))).to(torch.int32).reshape(1, 1, 1, -1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def forget(guesses: list) -> None:
    """Every page of ``guesses`` back to :func:`first_guess`. Which core multiplies an expert depends on the guess, and with it
    the order of the partial sums: a request that starts from this one gives the same bits each time."""

    core = ttnn.CoreCoord(0, 0)
    size = 4 * int(guesses[0].shape[-1])
    runtime = [(core, [page.buffer_address() for page in guesses])]
    compile_args = [len(guesses), GUESSES_MAX, size, *fp.accessor_args(guesses[0])]
    kernel = _kernel("forget.cpp", _set([(0, 0)]), compile_args, [], ttnn.WriterConfigDescriptor(), [], runtime)
    cb = fp.cb_descriptor(0, U32, size, 1, _set([(0, 0)]))
    fp.run_program(
        [guesses[0], *guesses], fp.program_descriptor([kernel], cbs=[cb])
    )  # an op has an input and an output


@dataclass(frozen=True)
class Roles:
    """What the rectangle's cores read: ``own[core]`` = (entry of the guess page, first unit, units, whether the program
    before this one loads them) and the running sum of their shares of the other units."""

    guesses: int
    own: dict
    shares: tuple
    depth: int = 3  # CB_W: units in flight
    piece: int = INTER_TILES  # units of one expert that a core multiplies at once, which CB_WD holds

    def args(self, core) -> list[int]:
        i = core[1] * RECT[0] + core[0]
        return [*self.own.get(core, (0, 0, 0, 0)), self.shares[i], self.shares[i + 1]]

    def table(self) -> list[int]:
        """The leader's: every core's share, with HOLDS_GUESS where it has units of its own; two to a word."""

        held = [int(core in self.own) << 15 for core in _rect_cores()] + [0, 0]
        halves = [share | mark for share, mark in zip((*self.shares, 0), held)]
        return [low | high << 16 for low, high in zip(halves[::2], halves[1::2])]


def _shares(weigh) -> tuple:
    total = [0]
    for core in _rect_cores():
        total.append(total[-1] + weigh(*core))
    return tuple(total)


@lru_cache(maxsize=None)
def roles(preloading: frozenset | None = None, long: bool = False) -> Roles:
    """``preloading``: the cores that :func:`preload` may use; None: no program loads anything before. ``long``: for more than
    SHORT_ROWS rows, where the hub of the program before keeps its L1 and multiplies nothing."""

    if preloading is None:  # a whole expert a core beside the router's helpers, which share the rest
        cores = [(x, y) for y in range(RECT[1]) for x in range(GUESS_COLUMN, RECT[0])]
        own = {core: (g, 0, INTER_TILES, 0) for g, core in enumerate(cores)}
        return Roles(len(cores), own, _shares(lambda x, y: 16 + 5 * y if x < GUESS_COLUMN else 0))
    own, entry = {}, 0
    for loaded, most in ((1, PRELOADED_LONG if long else PRELOADED), (0, READ_AHEAD)):
        cores = [core for core in _rect_cores() if (core in preloading) == bool(loaded)]
        count = min(most, len(cores) // 2)
        while count:  # on three cores as many of them as leaves the others two
            split = SPLITS[0] if len(cores) >= 2 * count + 1 else SPLITS[1]
            for (first, units), core in zip(split, cores):
                own[core] = (entry, first, units, loaded)
            cores, entry, count = cores[len(split) :], entry + 1, count - 1
    if long:
        weigh = lambda x, y: 0 if (x, y) == HUB else SHARE_BASE + SHARE_ROW * y  # noqa: E731
    else:
        weigh = lambda x, y: SHARE_HELD if (x, y) in own else 4  # noqa: E731
    widest = max(units for _, _, units, _ in own.values())
    return Roles(entry, own, _shares(weigh), max(2, widest), widest)


@dataclass(frozen=True)
class Loading:
    """:func:`preload`'s part of the program before: its cores, ``build(router run args of a core)`` -> kernels, and the L1
    tensors it fills (:meth:`release` after :func:`expert_rows`)."""

    cores: list
    build: Any
    io: tuple
    up: Any
    down: Any
    roles: Roles
    owned: tuple

    def release(self) -> None:
        for region in self.owned:
            ttnn.deallocate(region)


def preload(w_gate_up, w_down, guess, free, rows: int = SHORT_ROWS, spare=None) -> Loading:
    """The guess's units that ``free`` cores, idle in the program before :func:`expert_rows` of ``rows`` rows, read for it.
    ``spare`` (more than SHORT_ROWS rows): an L1 tensor on the rectangle that is the caller's on HUB only."""

    mesh = w_gate_up.device()
    plan = roles(frozenset(free), rows > SHORT_ROWS)
    holding = _rect_cores()
    cores = [core for core in _rect_cores() if plan.own.get(core, (0, 0, 0, 0))[3]]
    config = lambda size: ttnn.MemoryConfig(  # noqa: E731
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_set(holding), [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR),
    )
    region = lambda size: fp.allocate(  # noqa: E731
        (1, 1, len(holding), size // 4), U32, ttnn.ROW_MAJOR_LAYOUT, mesh, config(size)
    )
    up, down_bytes = region(plan.depth * UP_BYTES), plan.piece * DOWN_BYTES
    if rows <= SHORT_ROWS:
        down = region(down_bytes)
    elif spare is None or HUB in plan.own or int(spare.memory_config().shard_spec.shape[1]) * 4 < down_bytes:
        raise ValueError(f"{NAME}: no L1 for {down_bytes} B of down tiles beside the hub {HUB}")
    else:
        down = spare
    common = [t.buffer_address() for t in (guess, w_gate_up, w_down, up, down)]
    compile_args = [split_runs_per_bank(BANKS)["w0_w1"], *fp.accessor_args(guess)]

    def build(router_args):
        runtime = [(ttnn.CoreCoord(*c), [*plan.args(c)[:3], *router_args(c)]) for c in cores]
        defines = _defines(plan, staged_tile_rows(rows), staged=True) + [
            ("EXPERT_LOAD_AFTER", str(LOAD_AFTER)),
            ("EXPERT_ROUTER_AFTER", str(ROUTER_AFTER)),
        ]
        return [
            _kernel("preload.cpp", _set(cores), compile_args, common, config, defines, runtime)
            for config in (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
        ]

    return Loading(
        cores, build, (guess, w_gate_up, w_down, up, down), up, down, plan, (up, down) if down is not spare else (up,)
    )


@dataclass(frozen=True)
class Prediction:
    """The guess of a layer whose MoE half :func:`preload` serves (from ``free`` cores), made from the pass's own rows while
    they are in the attention half (kernels/predict.h): kernels for ``cores`` which that program leaves idle, where
    ``stage`` holds the gathered hidden rows until ``hub`` (its NoC (x, y) and arrivals' count) has all its arrivals, one
    from each of ``cores`` among them."""

    w_router: Any
    router_plan: tuple
    guess: Any
    free: list
    rows: int
    held: Any = None  # an L1 tensor with each core's router columns from its first byte on, by :meth:`hold_kernels`

    @staticmethod
    def prepare(mesh, cores: list) -> tuple[int, int]:
        """The start counts, made before any trace capture: a pair for each set of cores (one user and several predict on
        different cores of the same mesh)."""

        return started.started_globals(mesh, (NAME, "predict", *sorted(tuple(c) for c in cores)), _set(cores))

    @property
    def plan(self) -> Roles:
        return roles(frozenset(self.free), self.rows > SHORT_ROWS)

    @property
    def io(self) -> list:
        return [self.w_router, self.guess] + ([] if self.held is None else [self.held])

    def hold_kernels(self, cores: list, delay_us: int) -> list:
        """For the program before: the router's columns to ``held`` on the ``cores`` that will predict."""

        common = [self.w_router.buffer_address(), self.held.buffer_address(), *self._pieces()]
        runtime = [(ttnn.CoreCoord(*c), [i]) for i, c in enumerate(cores)]
        defines = _defines(self.plan, staged_tile_rows(self.rows), staged=True) + [
            ("EXPERT_PREDICT_CORES", str(len(cores)))
        ]
        compile_args = [delay_us * 1350, fp.TILE_BYTES[self.w_router.dtype]]
        return [
            _kernel("hold_router.cpp", _set(cores), compile_args, common, config, defines, runtime)
            for config in (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
        ]

    def _pieces(self) -> list[int]:
        return [bank | (row << 8) for bank, row in self.router_plan]

    def build(self, mesh, cores: list, stage, hub: tuple):
        target, plan, tile_rows = _set(cores), self.plan, staged_tile_rows(self.rows)
        defines = _defines(plan, tile_rows, staged=True) + [("EXPERT_PREDICT_CORES", str(len(cores)))]
        dtype, tile = self.w_router.dtype, fp.TILE_BYTES[self.w_router.dtype]
        start = self.prepare(mesh, cores)
        guess, page = self.guess.buffer_address(), (4 * plan.guesses + 63) // 64 * 64 + EXPERTS + 64
        runtime = [(ttnn.CoreCoord(*c), [i]) for i, c in enumerate(cores)]
        router_pages = -(-(EXPERTS // 32) // len(cores)) * 80
        if self.held is None:
            router_cb = fp.cb_descriptor(14, dtype, tile, router_pages, target)
        else:
            defines += [("PREDICT_HELD", "1")]
            router_cb = fp.cb_on_tensor(14, self.held, dtype, tile, router_pages, target)
        short = dict(tile=(tile_rows, 32))
        cbs = [
            fp.cb_descriptor(0, U32, 64 * EXPERTS // 32, 1, target),
            fp.cb_descriptor(5, U32, 64, 1, target),
            fp.cb_descriptor(6, BF16, tile_rows * 64, 80, target, **short),
            router_cb,
            fp.cb_descriptor(18, BF16, tile_rows * 64, 2, target, **short),
            fp.cb_descriptor(23, U32, page, 1, target),
        ]
        acc = fp.accessor_args(self.guess)
        reader = [guess, self.w_router.buffer_address(), stage.address(), *hub, *self._pieces()]
        writer = [guess, *start, *_noc(mesh, cores[:1]), *_noc(mesh, cores)]
        kernels = [
            _kernel("predict_reader.cpp", target, [tile, *acc], reader, ttnn.ReaderConfigDescriptor(), defines, runtime),
            _kernel("predict_writer.cpp", target, [self.rows, *acc], writer, ttnn.WriterConfigDescriptor(), defines, runtime),
            fp.compute_kernel(
                fp.kernel_source(NAME, "predict_compute.cpp"), target, [], runtime, defines=defines,
                fidelity=ttnn.MathFidelity.HiFi2, fp32_dest=True,
            ),
        ]  # fmt: skip
        return kernels, cbs


def _noc(mesh, cores) -> list[int]:
    return [v for c in cores for p in (mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)),) for v in (p.x, p.y)]


def _defines(plan: Roles, tile_rows: int, staged: bool) -> list:
    named = (("EXPERT_GUESSES", plan.guesses), ("EXPERT_SHARES", plan.shares[-1]), ("EXPERT_TILE_ROWS", tile_rows))
    named += (("EXPERT_DEPTH", plan.depth), ("EXPERT_PIECE", plan.piece), ("EXPERT_DOWN_STREAM", DOWN_STREAM))
    named += (("EXPERT_SHARED_COLUMNS", SHARED_COLUMNS[tile_rows]),)
    return [(name, str(value)) for name, value in named] + ([("EXPERT_STAGED", "1")] if staged else [])


def multicast_rects(mesh, columns: int, rows: tuple[int, int]) -> list[tuple[int, ...]]:
    """The NoC rectangles (corners, cores) over logical columns 0 .. ``columns`` - 1 and ``rows`` = (first, last): one
    per run of neighbouring NoC columns, since a multicast must not cross the columns of other cores between them."""

    at = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    noc_rows = [at(0, y).y for y in range(rows[0], rows[1] + 1)]
    if noc_rows != list(range(noc_rows[0], noc_rows[0] + len(noc_rows))):
        raise RuntimeError(f"{NAME} multicasts over neighbouring NoC rows, got {noc_rows}")
    runs: list[list[int]] = []
    for x in sorted(at(x, rows[0]).x for x in range(columns)):
        if runs and x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    return [(run[0], noc_rows[0], run[-1], noc_rows[-1], len(run) * len(noc_rows)) for run in runs]


def _started(mesh, beside: int = 0) -> dict[str, tuple[int, int]]:
    """The start counts: a helper's scan core, the leader's front (scan and shared cores), the leader's rectangle (with
    ``beside`` cores more)."""

    cores = _set(_rect_cores() + [(x, 8) for x in range(SHARED)] + list(SCAN))
    pair = lambda *key: started.started_globals(mesh, (NAME, *key), cores)  # noqa: E731
    return dict(helper=pair("helper"), front=pair("front"), rectangle=pair("rectangle", *([beside] if beside else [])))


def _kernel(file, cores, compile_args, common, config, defines, runtime=()):
    kernel = ttnn.KernelDescriptor(
        kernel_source=fp.kernel_source(NAME, file),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        defines=list(defines),
        compile_time_args=[int(a) for a in compile_args],
        common_runtime_args=[int(a) for a in common],
        runtime_args=[(core, [int(a) for a in args]) for core, args in runtime],
        config=config,
    )
    return kernel


def expert_rows(
    hidden, w_router, w_gate_up, w_down, shared_gate_up, shared_down, *, guess, banks: int, router_plan, packed=None,
    staged=None, rows: int | None = None, tile_output: bool = True, loaded: Loading | None = None,
    ahead=None,
):  # fmt: skip
    """This chip's MoE partial ``[1, 1, rows, 2560]`` bf16 TILE in DRAM for the ``rows`` <= 16 rows of ``hidden`` (the
    gathered rows, interleaved bf16 TILE); weights and ``packed`` as in ``split_routed.split_routed``. ``guess``: this
    layer's :func:`first_guess`, rewritten by every call. The rows past ``rows`` of the output tiles are not written.

    ``staged`` (``split_routed.Staged``; ``hidden`` is None): ``gr_span`` left the hidden rows and
    the router weights in L1, and :func:`preload`'s kernels what ``loaded`` names. ``tile_output`` False: only ``packed`` is
    written, and returned. ``ahead`` (``gdn_in.WeightAhead``): a weight of the next program, read while this one's last
    units leave the DRAM banks idle."""

    mesh = w_router.device()
    rows = int(hidden.shape[-2]) if staged is None else rows
    if packed is None and not tile_output:
        raise ValueError(f"{NAME}: no output")
    if not 1 <= rows <= ROWS_MAX or banks != BANKS:
        raise ValueError(f"{NAME} takes 1..{ROWS_MAX} rows on {BANKS} DRAM banks, got {rows} rows, {banks} banks")
    if not fits(mesh):
        raise ValueError(f"{NAME} needs an 11 x 10 compute grid")
    out = (
        fp.allocate((1, 1, rows, HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        if tile_output
        else packed
    )
    tile_rows = staged_tile_rows(rows) if staged is not None else SHORT_ROWS if rows <= SHORT_ROWS else ROWS_MAX
    slot = tile_rows * 64 + 16  # a tile of the rows and its landing mark (kernels/expert_rows.h)
    plan = roles() if loaded is None else loaded.roles
    defines = _defines(plan, tile_rows, staged is not None)
    rect, shared, scan = _rect_cores(), [(x, 8) for x in range(SHARED)], list(SCAN)
    rect_set, shared_set, scan_set = _set(rect), _set(shared), _set(scan)
    written = _set(rect + scan)
    tile = lambda dtype: fp.TILE_BYTES[dtype]  # noqa: E731
    guess_bytes = (4 * plan.guesses + 63) // 64 * 64
    cb = fp.cb_descriptor
    half = lambda i, dtype, pages, cores: cb(  # noqa: E731  the rows' tiles
        i, dtype, tile(dtype) * tile_rows // fp.TILE, pages, cores, tile=(tile_rows, 32)
    )

    def x_cb(cores):
        if staged is None:
            return half(6, BF16, 80, cores)
        return fp.cb_on_tensor(6, staged.hidden, BF16, tile_rows * 64, 80, cores, tile=(tile_rows, 32))

    def weights(
        i, dtype, pages, cores, region
    ):  # streamed weights: in the L1 that the program before filled, if it did
        if loaded is None:
            return [cb(i, dtype, tile(dtype), pages, cores)]
        return [fp.cb_on_tensor(i, getattr(loaded, region), dtype, tile(dtype), pages, cores)]

    cbs = [  # the buffers other cores write into come first: one address on every core
        cb(0, BF16, slot, len(rect) + SHARED, written, tile=(tile_rows, 32)),
        cb(1, FP32, tile(FP32), 4, written),
        cb(5, U32, 4096, 1, written),
        cb(0, BF16, slot, 1, shared_set, tile=(tile_rows, 32)),  # only its address there
        cb(2, FP32, 2048, 1, scan_set),
        cb(3, FP32, tile(FP32), 1, scan_set),
        cb(4, FP32, tile(FP32), 1, scan_set),
        # the rectangle
        x_cb(rect_set),
        *weights(7, BF4, UP_BYTES * plan.depth // tile(BF4), rect_set, "up"),
        *weights(8, BF4, DOWN_BYTES * plan.piece // tile(BF4), rect_set, "down"),
        half(9, BF16, 2 * plan.piece, rect_set),
        half(10, BF16, 8, rect_set),  # a score tile per piece of the core
        half(11, BF16, plan.piece, rect_set),
        cb(12, BF16, slot, 80, rect_set, tile=(tile_rows, 32)),
        cb(13, U32, 64, 5, rect_set),
        cb(14, w_router.dtype, tile(w_router.dtype), 20, rect_set)
        if staged is None
        else fp.cb_on_tensor(14, staged.router, w_router.dtype, tile(w_router.dtype), 20, rect_set),
        half(15, FP32, 1, rect_set),
        half(16, BF16, 1, rect_set),
        cb(17, U32, 64, 2, rect_set),
        cb(27, U32, guess_bytes, 1, rect_set),
        # the shared cores
        x_cb(shared_set),
        cb(24, BF8, tile(BF8), 80 * SHARED_COLUMNS[tile_rows], shared_set),
        cb(25, BF8, tile(BF8), DOWN_STREAM, shared_set),
        half(9, BF16, 2, shared_set),
        half(10, BF16, 1, shared_set),
        half(11, BF16, 1, shared_set),
        cb(12, BF16, slot, 80, shared_set, tile=(tile_rows, 32)),
        cb(13, U32, 64, 1, shared_set),
        half(26, BF16, 1, shared_set),
        # the scan cores
        *(cb(i, FP32, tile(FP32), 1, scan_set) for i in (18, 22)),
        cb(23, U32, SCRATCH + guess_bytes + EXPERTS, 1, scan_set),
    ]
    noc = lambda cores: _noc(mesh, cores)  # noqa: E731
    beside, told, extra = [], [], lambda core: []  # noqa: E731
    if ahead is not None:
        beside = [c for c in ahead.runs if c not in {*rect, *shared, *scan}]
        told = beside + [c for c in ahead.runs if c in set(scan)]
        if set(ahead.runs) & set(shared):
            raise ValueError(f"{NAME}: the shared cores have no time to read ahead")
        partners = dict(zip((c for c in reversed(rect) if c not in ahead.runs), told))
        extra = lambda core: [
            *ahead.args(core),
            *([1, *_noc(mesh, [partners[core]])] if core in partners else [0, 0, 0]),
        ]
    start = _started(mesh, len(beside))
    acc = fp.accessor_args
    reader, writer = ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()
    runs = split_runs_per_bank(banks)
    packed_args = out if packed is None else packed
    source = packed_args if hidden is None else hidden  # staged: not read
    rect_casts = multicast_rects(mesh, RECT[0], (0, RECT[1] - 1))
    scan_common = [start["helper"][0], *start["front"], *start["rectangle"], guess.buffer_address()]
    scan_common += [*noc(scan), *noc(shared), *noc(rect)]
    scan_common += [v for cast in rect_casts for v in cast]
    scan_common += plan.table() + noc(told)
    rect_runtime = [(ttnn.CoreCoord(*c), [*plan.args(c), *extra(c)]) for c in rect]
    scan_runtime = [(ttnn.CoreCoord(*c), [i, *([] if ahead is None else ahead.args(c))]) for i, c in enumerate(scan)]
    moving = (
        defines
        if ahead is None
        else [
            *defines,
            ("EXPERT_AHEAD", str(len(beside))),
            ("AHEAD_OTHERS", str(len(told))),
            ("AHEAD_AFTER", str(AHEAD_AFTER)),
            ("AHEAD_BLOCKS", str(AHEAD_BLOCKS)),
            *ahead.defines,
        ]
    )
    ranking = [*moving, ("EXPERT_SCRATCH", str(SCRATCH))]
    kernels = [
        _kernel(
            "expert_reader.cpp",
            rect_set,
            [tile(w_router.dtype), runs["w0_w1"], rows],
            [w_router.buffer_address(), w_gate_up.buffer_address(), *start["helper"], *noc(scan)]
            + [bank | (row << 8) for bank, row in router_plan],
            reader,
            moving,
            rect_runtime,
        ),
        _kernel(
            "expert_writer.cpp",
            rect_set,
            [
                rows,
                int(tile_output) + 2 * int(packed is not None),
                runs["w2"],
                *acc(source),
                *acc(out),
                *acc(packed_args),
                *acc(guess),
            ],
            [source.buffer_address(), out.buffer_address(), packed_args.buffer_address()]
            + [start["rectangle"][0], w_down.buffer_address(), guess.buffer_address(), *noc(scan), *noc(rect)],
            writer,
            moving,
            rect_runtime,
        ),
        fp.compute_kernel(
            fp.kernel_source(NAME, "expert_compute.cpp"),
            rect_set,
            [rows],
            rect_runtime,
            defines=defines,
            fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest=True,
        ),
        _kernel(
            "shared_reader.cpp",
            shared_set,
            [],
            [shared_gate_up.buffer_address(), shared_down.buffer_address()],
            reader,
            defines,
        ),
        _kernel(
            "shared_writer.cpp",
            shared_set,
            [rows, *acc(source)],
            [source.buffer_address(), start["front"][0], *noc(scan[:1]), *noc(rect)],
            writer,
            defines,
        ),
        fp.compute_kernel(
            fp.kernel_source(NAME, "shared_compute.cpp"),
            shared_set,
            [rows],
            defines=defines,
            fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest=True,
        ),
        _kernel("scan.cpp", scan_set, [rows, len(rect_casts), *acc(guess)], scan_common, reader, ranking, scan_runtime),
        _kernel("scan.cpp", scan_set, [rows, len(rect_casts), *acc(guess)], scan_common, writer, ranking, scan_runtime),
        fp.compute_kernel(
            fp.kernel_source(NAME, "scan_compute.cpp"),
            scan_set,
            [rows],
            scan_runtime,
            defines=defines,
            fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest=True,
            unpack_to_dest_fp32=(1, 3, 4),
        ),
    ]
    if beside:
        beside_runtime = [(ttnn.CoreCoord(*c), ahead.args(c)) for c in beside]
        beside_common = [start["rectangle"][0], *noc(scan[:1])]
        kernels.append(_kernel("ahead.cpp", _set(beside), [], beside_common, reader, moving, beside_runtime))
    semaphores = [fp.semaphore_descriptor(i, _set(rect + shared + scan + beside)) for i in range(15)]
    io = (
        ([hidden] if staged is None else [staged.hidden, staged.router])
        + [w_router, w_gate_up, w_down, shared_gate_up, shared_down, guess]
        + ([] if packed is None else [packed])
        + ([] if loaded is None else [loaded.up, loaded.down])
        + ([] if ahead is None else ahead.io)
        + ([out] if tile_output else [])
    )
    meta = fp.program_meta(NAME, "decode", outputs=((out, None),)) if tile_output else None
    return fp.run_program(io, fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores), meta=meta)
