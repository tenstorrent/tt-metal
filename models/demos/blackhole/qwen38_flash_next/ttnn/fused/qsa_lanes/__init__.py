# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_lanes``: the QSA half of the MTP lanes pass (B lanes x R rows, lane-major in one tile) as fused programs.

Row ``u * R + j`` of the tile is lane u's row j at position ``P_u + j``. The programs read the lanes' positions and
active flags from the pass's ``[1, 1, 1, 32]`` uint32 rows on the cores that need them, so no per-lane selection tensor
is derived by ttnn ops and one captured program serves every combination of lane positions.
"""

from __future__ import annotations

import ttnn

from .. import program as fp
from .. import qsa_block
from ..qsa_block import BF16, KV_WIDTH

NAME = "qsa_lanes"
U32 = ttnn.uint32


def _source(file: str) -> str:
    return fp.kernel_source(NAME, file)


def _expect_row(tensor, label: str) -> None:
    if tuple(tensor.shape) != (1, 1, 1, fp.TILE) or tensor.dtype != U32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"{label} must be uint32 ROW_MAJOR [1, 1, 1, 32], got {tensor.layout} {tuple(tensor.shape)}")


def _kv_stage(positions, active, kv_cache, *, lanes: int, rows: int, lane_rows: int, v_ws, v_first: int):
    """The lanes' KV stage on one core: every active lane's packed rows to its own cache rows."""

    core = ttnn.CoreCoord(0, 2)
    acc = fp.accessor_args

    def cb_descriptors(all_set):
        return [
            fp.cb_descriptor(29, BF16, fp.TILE_BYTES[BF16], KV_WIDTH // fp.TILE, all_set),
            fp.cb_descriptor(31, U32, 256, 1, all_set),
        ]

    def kernels(ctx):
        core_set = ctx["staging_set"]
        return [
            fp.reader_kernel(
                _source("kv_reader.cpp"),
                core_set,
                acc(v_ws),
                [(core, [v_ws.buffer_address(), v_first, *ctx["key_xy"]])],
                named=ctx["started"],
            ),
            fp.compute_kernel(_source("kv_compute.cpp"), core_set, [], fp32_dest=False),
            fp.writer_kernel(
                _source("kv_writer.cpp"),
                core_set,
                [lanes, rows, lane_rows, *acc(kv_cache), *acc(positions), *acc(active)],
                [(core, [kv_cache.buffer_address(), positions.buffer_address(), active.buffer_address()])],
            ),
        ]

    return qsa_block.KVStage(
        cores=[core], cb_descriptors=cb_descriptors, kernels=kernels, io=[positions, active, kv_cache]
    )


def main_tail(
    projections,
    positions,
    active,
    q_norm,
    k_norm,
    cos,
    sin,
    kv_cache,
    *,
    lanes,
    rows,
    lane_rows,
    qg_first,
    k_first,
    v_first,
    parts: bool = False,
):
    """The lanes tile's main tail from the merged projection shard: norms, RoPE, the sparse query
    ``[1, 32, 32, 512]`` bf16 ROW_MAJOR (returned; only what :func:`attend` reads is written) and the active lanes' packed
    ``[v | k]`` rows at rows ``u * lane_rows + P_u + j`` of ``kv_cache``. ``parts``: the program's ``ProgramParts`` instead.
    """

    _expect_row(positions, "lane positions")
    _expect_row(active, "lane active flags")
    stage = _kv_stage(
        positions, active, kv_cache, lanes=lanes, rows=rows, lane_rows=lane_rows, v_ws=projections, v_first=v_first
    )
    return qsa_block.main_tail(
        projections,
        projections,
        projections,
        None,
        q_norm,
        k_norm,
        cos,
        sin,
        None,
        kv_cache,
        qg_first=qg_first,
        k_first=k_first,
        v_first=v_first,
        kv_stage=stage,
        live_lanes=lanes * rows,
        live_only=lanes * rows < fp.TILE,
        parts=parts,
    )


# --------------------------------------------------------------------------------------------------------- the index


def index(
    projections,
    raw_history,
    raw_rows,
    index_q_norm,
    index_k_norm,
    cos,
    sin,
    block_cos,
    block_sin,
    compressed_cache,
    positions,
    active,
    *,
    lanes: int,
    rows: int,
    lane_blocks: int,
    index_q_first: int,
    index_k_first: int,
    first_column: int = 0,
    parts: bool = False,
):
    """The lanes' index chain as one program on a core pair: the normalized and rotated index query rows (returned,
    [1, 1, 32, 128] bf16 TILE); lane u's raw keys into rows 0 .. R - 1 of its ``raw_rows`` tiles; the lanes' one or two
    reached blocks pooled over [raw history | raw keys], normalized, rotated at the block starts (rows 2u + i of
    ``block_cos`` / ``block_sin``) and written into the active lanes' rows of ``compressed_cache``
    [1, 1, lanes * lane_blocks, 128]. ``first_column``: the pair's column; ``parts``: the program's ``ProgramParts``
    instead."""

    _expect_row(positions, "lane positions")
    _expect_row(active, "lane active flags")
    mesh = projections.device()
    out = fp.allocate((1, 1, fp.TILE, qsa_block.INDEX_HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh)
    x = first_column
    norm_core, rope_core = ttnn.CoreCoord(x, 0), ttnn.CoreCoord(x, 1)
    named = qsa_block.started_args(mesh, ("qsa_lanes_index", x))
    coords = qsa_block.noc_coords(mesh, [norm_core, rope_core])
    norm_set, rope_set, both = (qsa_block._rect(x, y0, x, y1) for y0, y1 in ((0, 0), (1, 1), (0, 1)))
    tile, tiles, depth = fp.TILE_BYTES[BF16], qsa_block.INDEX_TILES, lanes + 1
    sizes = {10: depth * tiles, 11: depth}
    cbs = [
        fp.cb_descriptor(i, dtype, fp.TILE_BYTES[dtype], sizes.get(i, pages), both)
        for i, dtype, pages in qsa_block._INDEX_TAIL_CBS
        if i not in (12, 13, 14, 31)
    ]
    cbs += [
        fp.cb_descriptor(12, BF16, tile, tiles, both),
        fp.cb_descriptor(13, U32, 256 + 64, 1, both),
        fp.cb_descriptor(14, U32, 256 + 64, 1, both),
    ]
    acc = fp.accessor_args
    at = lambda *tensors: [t.buffer_address() for t in tensors]  # noqa: E731
    scalars = [*acc(positions), *acc(active)]
    kernels = [
        fp.reader_kernel(
            _source("index_reader_norm.cpp"),
            norm_set,
            [qsa_block._bits(qsa_block.EPS), lanes, rows, *acc(projections), *acc(raw_history)]
            + [*acc(index_q_norm), *acc(index_k_norm), *scalars],
            [
                (
                    norm_core,
                    [*at(projections, raw_history, index_q_norm, index_k_norm, positions, active)]
                    + [index_q_first, index_k_first],
                )
            ],
        ),
        fp.compute_kernel(_source("index_compute_norm.cpp"), norm_set, [depth], fp32_dest=True),
        fp.writer_kernel(
            _source("index_writer_norm.cpp"),
            norm_set,
            [lanes, rows, lane_blocks, *acc(out), *acc(raw_rows), *acc(compressed_cache), *scalars],
            [
                (
                    norm_core,
                    [*at(out, raw_rows, compressed_cache, positions, active), *coords[(rope_core.x, rope_core.y)]],
                )
            ],
            named=named,
        ),
        fp.reader_kernel(
            qsa_block.INDEX_TAIL["reader_rope"],
            rope_set,
            [*acc(cos), *acc(sin), *acc(block_cos), *acc(block_sin)],
            [(rope_core, [*at(cos, sin, block_cos, block_sin), fp.TILE, *coords[(norm_core.x, norm_core.y)], 0, 1, 1])],
            named=named,
        ),
        fp.compute_kernel(qsa_block.INDEX_TAIL["compute_rope"], rope_set, [], [(rope_core, [1, 1])], fp32_dest=False),
        fp.writer_kernel(
            _source("index_writer_rope.cpp"),
            rope_set,
            [lanes, rows, lane_blocks, *acc(out), *acc(compressed_cache), *scalars],
            [(rope_core, at(out, compressed_cache, positions, active))],
        ),
    ]
    io = [projections, raw_history, index_q_norm, index_k_norm, cos, sin, block_cos, block_sin, positions, active]
    semaphores = [fp.semaphore_descriptor(i, both) for i in range(3)]
    io = [*io, raw_rows, compressed_cache, out]
    if parts:
        return qsa_block.ProgramParts(kernels, cbs, semaphores, io, both)
    return fp.run_program(io, fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores))


def tails(index_args: tuple, index_kwargs: dict, main_args: tuple, main_kwargs: dict):
    """:func:`index` and :func:`main_tail`, which do not depend on each other, side by side in one program: the index pair
    on the column right of the main tail's cores. Returns (index query rows, sparse query)."""

    pair = index(*index_args, **index_kwargs, first_column=qsa_block.LANE_COLUMNS, parts=True)
    main = main_tail(*main_args, **main_kwargs, parts=True)
    if main.cores.bounding_box().end.x >= qsa_block.LANE_COLUMNS:
        raise RuntimeError("the lanes' index cores overlap the main tail's")
    descriptor = fp.program_descriptor(
        pair.kernels + main.kernels, cbs=pair.cbs + main.cbs, semaphores=pair.semaphores + main.semaphores
    )
    return pair.io[-1], fp.run_program(qsa_block._io(*pair.io, *main.io), descriptor)


# ------------------------------------------------------------------------------------------------- block selection
# Every device holds every compressed key, so device d scores tile rows d, d + 4, ... of each lane's keys for the index
# queries of all four devices: the only fabric traffic is the queries and each row's local top 512.

DEVICES = 4
HEAD_TILES = 4  # the index head's 128 columns
TOPK = qsa_block.BLOCK_IDS
CHUNK_BLOCKS = 8
LIST_HEADER = 16  # kernels/attend.h: a list's header words, before its entries
UNION_SHARES = 4  # cores per (lane, device list) of the union: a share is the blocks of one residue
MAX_ROWS = 4  # an entry's mask has four token bits per row
MAX_PARTS = 80  # the cores of a lane's attention at most
MERGES = 8  # the merge cores of a lane; the next core leads
KV_SLOTS, APART_KV_SLOTS = (
    3,
    2,
)  # a core's chunks of cache rows in flight; of one lane's parts, that seldom have three, and beside four lanes' router
# one lane's parts by grid row: DRAM answers the first rows' cores last, and the largest share must not need another chunk
PART_SHARES = (32, 32, 36, 36, 40)
# and the blocks of a chunk that the reader fetches over its NoC (the writer the others over its own)
READER_BLOCKS = (0, 0, 0x01, 0x11, 0x55)
MAX_BLOCKS = 65536  # an entry's block id has 16 bits


def admits(lanes: int, rows: int, blocks: int, mesh) -> bool:
    """Whether B lanes x R rows over ``blocks`` allocated blocks per lane run on these programs."""

    grid = mesh.compute_with_storage_grid_size()
    width = blocks // DEVICES
    return (
        1 <= rows <= MAX_ROWS
        and lanes * rows <= fp.TILE
        and blocks <= MAX_BLOCKS
        and blocks % (DEVICES * fp.TILE) == 0
        and width >= TOPK
        and int(grid.x) * int(grid.y) // lanes > MERGES
        and int(grid.x) * int(grid.y) >= lanes * DEVICES
    )


def _grid_cores(mesh, count: int | None = None) -> list:
    grid = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for x in range(int(grid.x)) for y in range(int(grid.y))]
    return cores if count is None else cores[:count]


def _core_set(cores) -> ttnn.CoreRangeSet:
    from ..halfprog import core_set

    return core_set([(int(c.x), int(c.y)) for c in cores])


def _score_rectangles(mesh) -> tuple[list, list]:
    """The scoring cores beside lane_ccl's rows of the grid and their multicast rectangles."""

    from .. import expert_rows, lane_ccl

    grid = mesh.compute_with_storage_grid_size()
    first = 1 + max(int(c.y) for c in (*lane_ccl.HUBS, *lane_ccl.LANDS))
    cores = [ttnn.CoreCoord(x, y) for x in range(int(grid.x)) for y in range(first, int(grid.y))]
    return cores, expert_rows.multicast_rects(mesh, int(grid.x), (first, int(grid.y) - 1))


def block_scores(queries, keys, positions, *, lanes: int, rows: int, blocks: int, lane_blocks: int, own: bool = False):
    """This device's block scores ``[1, 1, lanes * rows, blocks / 4]`` bf16 ROW_MAJOR: column c of row r is block
    ``((c >> 5) * 4 + device) * 32 + (c & 31)`` of the row's lane, -inf when it is not complete at the row's position.
    ``queries`` [1, 4, 32, 128] (every device's index query rows) or with ``own`` this device's [1, 1, 32, 128], up to
    SELECT_ROWS_MAX rows gathered over lane_ccl's exchange; ``keys`` the flat compressed cache [1, 1, lanes * lane_blocks, 128],
    all bf16 TILE."""

    from .. import lane_ccl, started

    mesh = queries.device()
    out = fp.allocate((1, 1, lanes * rows, blocks // DEVICES), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    cores, rectangles = _score_rectangles(mesh) if own else (_grid_cores(mesh), [])
    core_set = _core_set(cores)
    tile = fp.TILE_BYTES[BF16]
    height = SELECT_ROWS if lanes * rows <= SELECT_ROWS else SELECT_ROWS_MAX  # of the rows' tiles
    short = dict(tile=(height, fp.TILE)) if own else {}
    rows_tile = tile * height // fp.TILE if own else tile
    lands = _core_set(lane_ccl.LANDS)
    everyone = _core_set([*cores, *lane_ccl.HUBS, *lane_ccl.LANDS]) if own else core_set
    cbs = [
        fp.cb_descriptor(0, BF16, rows_tile, DEVICES * HEAD_TILES, everyone, **short),
        fp.cb_descriptor(1, BF16, tile, 3 * HEAD_TILES, core_set),
        fp.cb_descriptor(2, U32, 128, 1, core_set),
        fp.cb_descriptor(3, U32, 128, 1, core_set),
        fp.cb_descriptor(16, BF16, rows_tile, 2, core_set, **short),
    ]
    shared = [len(cores), lanes, rows, blocks // DEVICES // fp.TILE, DEVICES, lane_blocks // fp.TILE]
    acc = fp.accessor_args
    reader_args = [*shared, *acc(queries), *acc(keys), *acc(positions)]
    writer_args = [*shared, *acc(out), *acc(positions)]
    defines, first = [("OWN_QUERIES", str(height))] if own else [], []
    if own:
        exchange = lane_ccl.state(mesh)
        noc = lambda c: (lambda p: [p.x, p.y])(mesh.worker_core_from_logical_core(c))  # noqa: E731
        count, calls = started.started_globals(mesh, ("qsa_lanes_queries",), _core_set(lane_ccl.LANDS[:1]))
        first = [*noc(lane_ccl.LANDS[0]), count]

    def kernels(device, backward=None, forward=None):
        built = [
            fp.reader_kernel(
                _source("scores_reader.cpp"),
                core_set,
                reader_args,
                [
                    (
                        c,
                        [
                            queries.buffer_address(),
                            keys.buffer_address(),
                            positions.buffer_address(),
                            device,
                            i,
                            *first,
                        ],
                    )
                    for i, c in enumerate(cores)
                ],
                defines=defines,
            ),
            fp.compute_kernel(_source("scores_compute.cpp"), core_set, [DEVICES], fp32_dest=True, defines=defines),
            fp.writer_kernel(
                _source("scores_writer.cpp"),
                core_set,
                writer_args,
                [(c, [out.buffer_address(), positions.buffer_address(), device, i]) for i, c in enumerate(cores)],
                defines=defines,
            ),
        ]
        if not own:
            return built
        landing = [device, exchange.landing_address, *exchange.counter_addresses]
        casts = [v for rectangle in rectangles for v in rectangle]
        only = [*defines, ("QUERIES_ONLY", "1"), *lane_ccl.slots(mesh)]
        built.append(
            fp.reader_kernel(
                _source("queries_land.cpp"),
                lands,
                [len(rectangles), *acc(queries)],
                [
                    (c, [*landing, int(g == 0), queries.buffer_address(), count, calls, len(cores), *casts])
                    for g, c in enumerate(lane_ccl.LANDS)
                ],
                defines=only,
            )
        )
        for link, hub in enumerate(lane_ccl.HUBS):
            peers = [v for c in lane_ccl.LANDS[link * lane_ccl.GROUPS : (link + 1) * lane_ccl.GROUPS] for v in noc(c)]
            args = [*landing, *peers, queries.buffer_address()]
            built += [
                make(
                    _source("queries_hub.cpp"),
                    _core_set([hub]),
                    [int(link == 0), *acc(queries)],
                    [(hub, args + side[link])],
                    defines=[*only, *lane_ccl.route()],
                )
                for make, side in ((fp.reader_kernel, backward), (fp.writer_kernel, forward))
            ]
        return built

    if own:
        semaphores = [fp.semaphore_descriptor(i, everyone) for i in range(2)]
        program = lane_ccl.mesh_program(mesh, kernels, cbs, semaphores)
    else:
        program = ttnn.MeshProgramDescriptor()
        for device in range(DEVICES):
            coordinate = ttnn.MeshCoordinate(0, device)
            program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor(kernels(device), cbs=cbs)
    return fp.run_program([queries, keys, positions, out], program)


def candidates(scores, ids):
    """The rows' local top 512 as uint32 words ``(score key << 16) | column`` [1, 1, rows, 512] ROW_MAJOR, best first
    (kernels/candidates.cpp)."""

    rows, width = int(scores.shape[2]), int(scores.shape[3])
    mesh = scores.device()
    out = fp.allocate((1, 1, rows, TOPK), U32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    cores = _grid_cores(mesh, rows)
    core_set = _core_set(cores)
    acc = fp.accessor_args
    compile_args = [width * 2, *acc(scores), *acc(ids), *acc(out)]
    runtime = [
        (c, [scores.buffer_address(), ids.buffer_address(), out.buffer_address(), r]) for r, c in enumerate(cores)
    ]
    kernels = [
        make(_source("candidates.cpp"), core_set, compile_args, runtime)
        for make in (fp.reader_kernel, fp.writer_kernel)
    ]
    cbs = [
        fp.cb_descriptor(0, U32, TOPK * 4 + width * 2, 1, core_set),
        fp.cb_descriptor(1, U32, TOPK * 4, 1, core_set),
    ]
    return fp.run_program([scores, ids, out], fp.program_descriptor(kernels, cbs=cbs))


def block_union(lists, positions, *, lanes: int, rows: int, blocks: int):
    """The lanes' selected blocks ``[1, 1, lanes * (4 * shares + 1), words]`` uint32 ROW_MAJOR (kernels/union.cpp) from the
    gathered candidates ``lists`` [1, 4, lanes * rows, 512]."""

    mesh = lists.device()
    local = blocks // DEVICES
    shares = UNION_SHARES
    while lanes * DEVICES * shares > len(_grid_cores(mesh)):
        shares //= 2
    # a share's blocks, each at most once, and the two open blocks
    words = LIST_HEADER + -(-(min(rows * TOPK, local // shares) + 2) // 16) * 16
    # in L1: every core of the attention reads a few entries of it
    pages = lanes * DEVICES * shares + lanes
    out = fp.allocate((1, 1, pages, words), U32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    cores = fp.spread_rows(mesh, lanes * DEVICES * shares)  # over the whole grid: they read the same few pages
    core_set = _core_set(cores)
    acc = fp.accessor_args
    addresses = [lists.buffer_address(), positions.buffer_address(), out.buffer_address()]
    compile_args = [lanes, rows, DEVICES, local, shares, *acc(lists), *acc(positions), *acc(out)]
    runtime = [
        (c, [*addresses, i // shares // DEVICES, i // shares % DEVICES, i % shares]) for i, c in enumerate(cores)
    ]
    kernels = [
        make(_source("union.cpp"), core_set, compile_args, runtime) for make in (fp.reader_kernel, fp.writer_kernel)
    ]
    cbs = [
        fp.cb_descriptor(0, U32, rows * DEVICES * TOPK * 4, 1, core_set),
        fp.cb_descriptor(1, U32, -(-local // 512) * 512, 1, core_set),
        fp.cb_descriptor(2, U32, words * 4, 1, core_set),
        fp.cb_descriptor(3, U32, 128, 1, core_set),
        fp.cb_descriptor(4, U32, -(-local // 512) * 512, 1, core_set),
        fp.cb_descriptor(5, U32, words * 4, 1, core_set),
    ]
    return fp.run_program([lists, positions, out], fp.program_descriptor(kernels, cbs=cbs))


SELECT_SHARES = 8, 4  # block_union's shares in select_union, one a RISC: up to SELECT_ROWS rows, and for more
SELECT_ROWS = 8  # lane_ccl's landing cores: one a row up to here, then one for two
SELECT_ROWS_MAX = 16
SELECT_PACKERS = 4  # kernels/lists.h: the cores that pack a row's candidates


def _select_cores(mesh, lanes: int, total: int, shares: int) -> tuple[list, list]:
    """(a rectangle of union cores per lane, the pack cores) beside lane_ccl's hubs and landing cores."""

    from .. import halfprog, lane_ccl

    fixed = [(int(c.x), int(c.y)) for c in (*lane_ccl.HUBS, *lane_ccl.LANDS)]
    taken, unions = set(fixed), []
    for _ in range(lanes):
        unions.append(halfprog.rectangle(mesh, DEVICES * shares // 2, fixed[0], taken))
        taken |= set(unions[-1])
    free = [(int(c.x), int(c.y)) for c in _grid_cores(mesh) if (int(c.x), int(c.y)) not in taken]
    return unions, free[: SELECT_PACKERS * total]


def select_union(scores, ids, positions, *, lanes: int, rows: int, blocks: int):
    """:func:`block_union` of this device's ``scores`` [1, 1, lanes * rows, blocks / 4] and their local top 512 ``ids``:
    :func:`candidates`, their gather and the union as one program (kernels/lists.h) on lane_ccl's exchange."""

    from .. import halfprog, lane_ccl, started

    mesh, total, width = scores.device(), lanes * rows, int(scores.shape[3])
    if total > SELECT_ROWS_MAX or not lane_ccl.serves(mesh, total):
        raise ValueError(f"select_union takes up to {SELECT_ROWS_MAX} rows after lane_ccl.prepare, got {total}")
    exchange = lane_ccl.state(mesh)
    land_rows = 1 if total <= SELECT_ROWS else 2  # of a landing core
    local, shares = blocks // DEVICES, SELECT_SHARES[land_rows - 1]
    words = LIST_HEADER + -(-(min(rows * TOPK, local // shares) + 2) // 16) * 16
    out = fp.allocate(
        (1, 1, lanes * DEVICES * shares + lanes, words), U32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG
    )
    unions, packers = _select_cores(mesh, lanes, total, shares)
    hubs, lands = ([(int(c.x), int(c.y)) for c in cores] for cores in (lane_ccl.HUBS, lane_ccl.LANDS))
    union_cores = [core for cores in unions for core in cores]
    sets = {name: halfprog.core_set(c) for name, c in dict(pack=packers, land=lands, union=union_cores).items()}
    everyone = halfprog.core_set(packers + hubs + lands + union_cores)
    noc = lambda core: (lambda p: [p.x, p.y])(mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core)))  # noqa: E731
    at = lambda core: ttnn.CoreCoord(*core)  # noqa: E731
    count, calls = started.started_globals(mesh, ("qsa_lanes_select", total), halfprog.core_set(hubs[:1]))
    raisers = len(packers) + len(lands) + len(union_cores) + 1
    first_hub = [*noc(hubs[0]), count]
    acc = fp.accessor_args
    score_bytes, link_rows = width * 2, lane_ccl.GROUPS * land_rows
    defines = [("SELECT_LAND_ROWS", str(land_rows)), *lane_ccl.slots(mesh)]
    cbs = [
        fp.cb_descriptor(0, U32, rows * (64 + DEVICES * TOPK * 4), 1, everyone),  # one address on every core
        fp.cb_descriptor(1, U32, TOPK * 4 // SELECT_PACKERS + score_bytes, 1, sets["pack"]),
        fp.cb_descriptor(2, U32, TOPK * 4 // SELECT_PACKERS, 1, sets["pack"]),
        fp.cb_descriptor(1, U32, 128, 1, sets["union"]),
        *(fp.cb_descriptor(i, U32, -(-(local // shares) // 512) * 512, 1, sets["union"]) for i in (3, 4)),
        *(fp.cb_descriptor(i, U32, words * 4, 1, sets["union"]) for i in (5, 6)),
    ]
    pack_args = [
        (at(c), [scores.buffer_address(), ids.buffer_address(), r, k, r % link_rows]
         + [*noc(hubs[r // link_rows]), *noc(lands[r // land_rows]), *first_hub, r % land_rows])
        for i, c in enumerate(packers) for r, k in (divmod(i, SELECT_PACKERS),)
    ]  # fmt: skip
    union_args = [
        (at(c), [positions.buffer_address(), out.buffer_address(), u, i // (shares // 2), i % (shares // 2) * 2, *first_hub])
        for u, cores in enumerate(unions) for i, c in enumerate(cores)
    ]  # fmt: skip
    both = (fp.reader_kernel, fp.writer_kernel)
    fixed = [
        make(
            _source("lists_pack.cpp"), sets["pack"], [score_bytes, *acc(scores), *acc(ids)], pack_args, defines=defines
        )
        for make in both
    ] + [
        make(
            _source("lists_union.cpp"),
            sets["union"],
            [lanes, rows, local, shares, *acc(positions), *acc(out)],
            union_args,
            defines=defines,
        )
        for make in both
    ]

    def kernels(rank, backward, forward):
        landing = [rank, exchange.landing_address, *exchange.counter_addresses]
        land_args = []
        for g, core in enumerate(lands):
            first = g * land_rows
            cores = unions[first // rows] if first < total else []
            land_args.append(
                (at(core), [*landing, *first_hub, first % rows, len(cores), *(v for c in cores for v in noc(c))])
            )
        built = [fp.reader_kernel(_source("lists_land.cpp"), sets["land"], [], land_args, defines=defines)]
        for link, hub in enumerate(hubs):
            peers = [v for c in lands[link * lane_ccl.GROUPS : (link + 1) * lane_ccl.GROUPS] for v in noc(c)]
            released = packers if link == 0 else []
            compile_args = [
                max(0, min(link_rows, total - link * link_rows)),
                len(released),
                0 if link else raisers,
            ]
            args = [*landing, *peers, count, calls, *first_hub[:2], *(v for c in released for v in noc(c))]
            built += [
                make(_source("lists_hub.cpp"), halfprog.core_set([hub]), compile_args, [(at(hub), args + side[link])],
                     defines=[*defines, *lane_ccl.route()])
                for make, side in ((fp.reader_kernel, backward), (fp.writer_kernel, forward))
            ]  # fmt: skip
        return fixed + built

    semaphores = [fp.semaphore_descriptor(i, everyone) for i in range(3 + rows)]
    return fp.run_program([scores, ids, positions, out], lane_ccl.mesh_program(mesh, kernels, cbs, semaphores))


def select_blocks(queries, keys, positions, *, lanes: int, rows: int, blocks: int, lane_blocks: int, cluster_axis: int):
    """Every row's 512 best complete blocks and its open block, as the lanes' unions (:func:`block_union`), from this
    device's index query rows ``queries`` [1, 1, 32, 128]."""

    from .. import lane_ccl

    kw = dict(lanes=lanes, rows=rows, blocks=blocks)
    total = lanes * rows  # more than SELECT_ROWS: a landing core's two rows are of one lane
    if (total <= SELECT_ROWS or total <= SELECT_ROWS_MAX and rows % 2 == 0) and lane_ccl.serves(
        queries.device(), total
    ):
        scores = block_scores(queries, keys, positions, lane_blocks=lane_blocks, own=True, **kw)
        ids = ttnn.experimental.topk_large_indices(scores, k=TOPK)
        out = select_union(scores, ids, positions, **kw)
        ttnn.deallocate(scores)
        ttnn.deallocate(ids)
        return out
    # in L1: over a hundred cores read the few pages of either gather
    l1 = ttnn.L1_MEMORY_CONFIG
    gathered = ttnn.all_gather(queries, dim=1, cluster_axis=cluster_axis, memory_config=l1)
    scores = block_scores(gathered, keys, positions, lane_blocks=lane_blocks, **kw)
    ttnn.deallocate(gathered)
    ids = ttnn.experimental.topk_large_indices(scores, k=TOPK)
    packed = candidates(scores, ids)
    ttnn.deallocate(scores)
    ttnn.deallocate(ids)
    lists = ttnn.all_gather(packed, dim=1, cluster_axis=cluster_axis, memory_config=l1)
    ttnn.deallocate(packed)
    out = block_union(lists, positions, lanes=lanes, rows=rows, blocks=blocks)
    ttnn.deallocate(lists)
    return out


# ------------------------------------------------------------------------------------------------------ attention


def _merges_apart(cores: list) -> list:
    """A lane's cores with its merges first, on links of their own: every core sends each of them a tile, to the first half
    on NoC 1 (along the destination's row at the end), to the others on NoC 0 (along its column)."""

    left, merges = list(cores), []
    for line in ("y", "x"):
        for _ in range(MERGES // 2):
            crowd = lambda c: sum(getattr(m, line) == getattr(c, line) for m in merges)  # noqa: E731, B023
            merges.append(min(left, key=crowd))
            left.remove(merges[-1])
    return merges + left[::-1]


def attend(
    query,
    qg,
    unions,
    kv_cache,
    *,
    lanes: int,
    rows: int,
    lane_rows: int,
    qg_first: int,
    memory_config=None,
    project=None,
):
    """sigmoid(gate) x attention of the lanes' rows over their selected KV rows (kernels/attend.h): the head-major
    ``[1, 1, 32, 1536]`` bf16 TILE row tile (rows past ``lanes * rows`` not written).  ``query`` the sparse query
    [1, 32, 32, 512] ROW_MAJOR, ``qg`` the projection shard whose window starts at tile ``qg_first``, ``unions``
    :func:`select_blocks`' lists, ``kv_cache`` [1, 1, C, 512] ROW_MAJOR with lane u's rows from ``u * lane_rows``.

    ``project`` = ``(gdn_rows_solve.LaneResources, out weight, packed[, prediction])``: the out-projection in the same program, on that
    solve's hub and workers beside the lanes' cores; the partial's rows go to ``packed`` (returned)."""

    from .. import started
    from ..gr_read import noc_map
    from ..qsa_attend import SCALE_BITS

    mesh = query.device()
    grid = _grid_cores(mesh) if project is None else [ttnn.CoreCoord(*c) for c in project[0].items]
    parts = min(len(grid) // lanes, MAX_PARTS)
    cores = [c for u in range(lanes) for c in _merges_apart(grid[u * parts : (u + 1) * parts])]
    core_set = _core_set(cores)
    noc = noc_map(mesh)
    if project is None:
        out = fp.allocate(
            (1, 1, fp.TILE, qsa_block.OUT_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, memory_config or ttnn.DRAM_MEMORY_CONFIG
        )
        last, extra_kernels, extra_cbs, defines, behind = None, [], [], [], []
    else:
        from .. import gdn_rows_solve

        res, out_weight, out, *prediction = project
        prediction = prediction[0] if prediction else None
        last = gdn_rows_solve.LaneOut(res, out_weight, out, prediction)
        extra_kernels, extra_cbs = last.kernels()
        defines = [("ATTEND_STAGE", str(res.lanes * gdn_rows_solve.ROWS)), *last.defines]
        behind = [*res.noc(res.hub), res.stage.address(), res.landed[0]]
    # one lane has the cores to give its merges nothing else: their landing tiles would come on top of a part's buffers
    apart = lanes == 1 and parts > 2 * MERGES
    if apart:
        defines = [*defines, ("ATTEND_MERGES_APART", "1")]
    started_count, started_calls = started.started_globals(
        mesh, ("qsa_lanes_attend", lanes, parts, project is None), core_set
    )
    lists = int(unions.shape[2]) // lanes - 1  # and a page of their counts
    sharing = parts - MERGES if apart else parts
    shares = [PART_SHARES[min(int(c.y), len(PART_SHARES) - 1)] if apart else 1 for c in cores[parts - sharing : parts]]
    slots = APART_KV_SLOTS if apart or lanes > 2 else KV_SLOTS
    before = [sum(shares[:i]) for i in range(sharing)]
    defines = [*defines, ("ATTEND_SHARES", str(sum(shares))), ("ATTEND_KV_SLOTS", str(slots))]
    most = -(-(-(-(rows * TOPK + 2) * max(shares) // sum(shares))) // CHUNK_BLOCKS)  # the most chunks one core takes
    bf16, fp32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[ttnn.float32]
    # What other cores write into comes first, at one address on every core: the maxima, their slots, and the landing tiles,
    # which only the merges need (a third of a megabyte). Behind them the merges and the other cores are laid out apart.
    merging = _core_set([c for i, c in enumerate(cores) if i % parts < MERGES])
    others = _core_set([c for i, c in enumerate(cores) if i % parts >= MERGES])
    sizes = {
        0: (BF16, bf16, 8),
        1: (BF16, bf16, min(most, slots) * 16),
        2: (BF16, bf16, most),
        3: (BF16, bf16, 1),
        5: (U32, 128 + most * CHUNK_BLOCKS * (4 + CHUNK_BLOCKS * 4 + 16), 1),  # a chunk in at most 8 pieces
        6: (U32, 64, 1),
        7: (U32, 64, 1),
        9: (BF16, bf16, 1),
        11: (U32, 2 * 64, 1),
        12: (BF16, bf16, 1),
        16: (BF16, bf16, 8),
        17: (BF16, bf16, 8 * most),
        18: (ttnn.float32, fp32, most),
        19: (BF16, bf16, most),
        20: (BF16, bf16, 9),
        21: (BF16, bf16, 1),
        22: (BF16, bf16, most),
        23: (BF16, bf16, 1),
        24: (BF16, bf16, 8),
    }
    cbs = [
        fp.cb_descriptor(4, BF16, bf16, 1, core_set),
        fp.cb_descriptor(10, U32, 64 * (-(-sharing // MERGES) + MERGES + 1), 1, core_set),
        fp.cb_descriptor(8, BF16, bf16, sharing + -(-sharing // fp.TILE), merging),
        fp.cb_descriptor(8, BF16, bf16, 1, others),
    ]
    of_merges = {i: (dtype, page, 1) for i, (dtype, page, _) in sizes.items()} if apart else sizes
    cbs += [
        fp.cb_descriptor(i, *size, own)
        for own, all_ in ((merging, of_merges), (others, sizes))
        for i, size in all_.items()
    ]
    acc = fp.accessor_args
    addresses = [query.buffer_address(), kv_cache.buffer_address(), unions.buffer_address(), qg.buffer_address()]
    places = [(c, i // parts, i % parts) for i, c in enumerate(cores)]
    lane_nocs = [
        [v for c in cores[u * parts : (u + 1) * parts] for v in noc[(int(c.x), int(c.y))]] for u in range(lanes)
    ]
    named = {"started_count": started_count, "started_calls": started_calls}
    ends = lambda role, c: [] if last is None else getattr(last, f"{role}_args")((int(c.x), int(c.y)))  # noqa: E731
    first = parts - sharing
    share = lambda p: [0, 0] if p < first else [before[p - first], shares[p - first]]  # noqa: E731
    kernels = [
        fp.reader_kernel(
            _source("attend_reader.cpp"),
            core_set,
            [rows, parts, int(query.shape[2]), lane_rows, lists, qg_first, lanes]
            + [*acc(query), *acc(kv_cache), *acc(unions), *acc(qg)],
            [
                (
                    c,
                    [
                        *addresses,
                        u,
                        p,
                        *share(p),
                        READER_BLOCKS[min(int(c.y), len(READER_BLOCKS) - 1)],
                        *lane_nocs[u][MERGES : 2 * MERGES],
                        *ends("reader", c),
                    ],
                )
                for c, u, p in places
            ],
            defines=defines,
        ),
        fp.compute_kernel(
            _source("attend_compute.cpp"),
            core_set,
            [SCALE_BITS],
            [(c, [p, *ends("compute", c)]) for c, _, p in places],
            defines=defines,
            fp32_dest=True,
            unpack_to_dest_fp32=(18,),
        ),
        fp.writer_kernel(
            _source("attend_writer.cpp"),
            core_set,
            [rows, parts, lane_rows, *acc(out), *acc(kv_cache)],
            [
                (c, [out.buffer_address(), u, p, *lane_nocs[u], kv_cache.buffer_address(), *behind, *ends("writer", c)])
                for c, u, p in places
            ],
            defines=defines,
            named=named,
        ),
    ]
    semaphores = [fp.semaphore_descriptor(i, core_set) for i in range(7)]
    meta = fp.program_meta(NAME, "attend", outputs=((out, 3),)) if project is None else None
    descriptor = fp.program_descriptor(kernels + extra_kernels, cbs=cbs + extra_cbs, semaphores=semaphores)
    return fp.run_program([query, qg, unions, kv_cache, *([out] if last is None else last.io)], descriptor, meta=meta)
