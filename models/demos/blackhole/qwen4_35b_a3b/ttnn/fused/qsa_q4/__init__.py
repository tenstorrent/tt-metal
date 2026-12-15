# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 (8 live query heads per chip) parametrization of main's ``qsa_block`` programs (B2-QSA).

``qsa_block/`` is a verbatim copy of main's (4ce3c493b43); this package only re-points its module constants and the one
kernel that holds the head count:

* ``LOCAL_HEADS`` 6 -> 8 (``QG_WIDTH`` 4096, ``OUT_WIDTH`` 2048): the python cores / windows of ``main_tail`` and ``post_attention``.
* ``main_tail_writer_norm.cpp`` (``local_heads`` = 8: the zero rows of the 24 absent sparse-query heads) and its
  ``main_tail_cbs.h`` are the copies in ``qsa_q4/kernels``; the other eight ``main_tail`` kernels never read the head count.

Import this module before calling ``qsa_block.main_tail`` / ``post_attention`` (the functions read the globals at call time).
"""

from ... import ksplit as ksp
from ... import kv_layout
from .. import program as fp
from .. import qsa_block as qb

LOCAL_HEADS = 8
qb.LOCAL_HEADS = LOCAL_HEADS
qb.QG_WIDTH = 2 * LOCAL_HEADS * qb.HEAD_DIM
qb.OUT_WIDTH = LOCAL_HEADS * qb.HEAD_DIM
qb.MAIN_TAIL["writer_norm"] = fp.kernel_source("qsa_q4", "main_tail_writer_norm.cpp")

main_tail = qb.main_tail
SELECTION_ROW = fp.kernel_source("qsa_q4", "selection_row.cpp")
SELECTION_ROW_PIPE = fp.kernel_source("qsa_q4", "selection_row_pipe.cpp")
SELECTION_GROUPS = (
    8  # row groups: 8 slices x 8 groups = 64 cores x 2 RISCs (reader + writer kernel, half of the slice each)
)


PT_DEFINES = [
    ("QSA_PT", "1")
]  # P5 fold: the selection kernels map logical ids through the lane's u32 page table (see the kernels' QSA_PT header)


def _check_page_table(ttnn, page_table, rows, block_rows):
    """The fold's table: uint32 ROW_MAJOR [1, 1, >= rows, pages] in INTERLEAVED DRAM (the 64 B alignment argument of the kernels), pages > 0 and a multiple of 16 (every 64 B read of an entry group stays inside
    the row), pages * 32 >= ``block_rows`` (the index row width: a narrower table would silently clamp VALID ids to its last entry); row r = the page table of tile row r.
    """
    shape = tuple(page_table.shape)
    if (
        len(shape) != 4
        or shape[:2] != (1, 1)
        or shape[2] < rows
        or shape[3] <= 0
        or shape[3] % 16
        or page_table.dtype != ttnn.uint32
        or page_table.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"page table must be uint32 ROW_MAJOR [1, 1, >= {rows}, a multiple of 16 (> 0)], got {shape}")
    if block_rows is None or shape[3] * 32 < block_rows:
        raise ValueError(
            f"page table of {shape[3]} entries covers {shape[3] * 32} blocks, fewer than the index row's block_rows={block_rows}"
        )
    mc = page_table.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"page table must be INTERLEAVED DRAM, got {mc.buffer_type} / {mc.memory_layout}")
    return shape[3]


def selection_row(
    block_ids,
    sentinel_pad,
    block_offsets,
    row_keep_bits,
    row_fill,
    *,
    live=None,
    pipelined=False,
    page_table=None,
    block_rows=None,
):
    """``qsa_block.selection_row`` with ``live = (lo, hi)``: rows outside are dead lanes (keep == 0) and are copied from ``row_fill``; the live rows use
    the unrolled loop, and the rows are dealt over SELECTION_GROUPS (8) core groups of 8 slice cores. ``pipelined``: selection_row_pipe.cpp (all of a
    core's <= 4 rows read with one barrier, writes overlapped; same math, no synchronisation).  ``page_table`` (P5 fold, ``pipelined`` only): the ids are the
    lane's LOGICAL blocks and the kernel maps them to physical blocks through row r of the uint32 page table (``block_offsets`` then hold 0..3 only); ``block_rows`` (required with a table) = the index row width the ids range over.
    """

    if page_table is not None and not pipelined:
        raise ValueError("the page table fold is in selection_row_pipe.cpp only (pipelined=True)")
    ttnn = qb.ttnn
    shape = tuple(block_ids.shape)
    rows = shape[2]
    if (
        len(shape) != 4
        or shape[:2] != (1, 1)
        or shape[3] != qb.BLOCK_IDS
        or block_ids.dtype != ttnn.uint32
        or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"block ids must be uint32 ROW_MAJOR [1, 1, rows, {qb.BLOCK_IDS}], got {shape}")
    sentinels = tuple(sentinel_pad.shape)[3]
    if (
        sentinels not in (32, 64)
        or tuple(sentinel_pad.shape) != (1, 1, 1, sentinels)
        or sentinel_pad.dtype != ttnn.uint32
    ):
        raise ValueError("sentinel_pad must be uint32 [1, 1, 1, 32 or 64] (selection width 2080 or 2112)")
    width = qb.EXPANDED_WIDTH + sentinels
    qb._rows_at_least(block_offsets, 1, qb.EXPANDED_WIDTH, "block_offsets")
    offset_rows = tuple(block_offsets.shape)[2]
    if offset_rows != 1 and offset_rows < rows:
        raise ValueError(f"block_offsets must hold one row or >= {rows} rows, got {offset_rows}")
    qb._rows_at_least(row_keep_bits, rows, width, "row_keep_bits")
    qb._rows_at_least(row_fill, rows, width, "row_fill")
    lo, hi = (0, rows) if live is None else live
    pt_pages = None if page_table is None else _check_page_table(ttnn, page_table, rows, block_rows)
    mesh = block_ids.device()
    out = fp.allocate((1, 1, rows, width), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    groups = min(rows, SELECTION_GROUPS)
    if pipelined and rows > 4 * groups:
        raise ValueError(f"pipelined selection_row handles at most 4 rows per core, got {rows} rows on {groups} groups")
    nx = mesh.compute_with_storage_grid_size().x
    cores_of = [ttnn.CoreCoord(n % nx, n // nx) for n in range(qb.SELECTION_SLICES * groups)]
    core_set = qb._core_rows(cores_of)
    tensors = (block_ids, block_offsets, sentinel_pad, row_keep_bits, row_fill, out)
    compile_args = [a for t in tensors for a in fp.accessor_args(t)]
    addresses = [t.buffer_address() for t in tensors]
    extra = [] if page_table is None else [page_table.buffer_address(), pt_pages]
    if page_table is not None:
        compile_args = [*compile_args, *fp.accessor_args(page_table)]
    kernels = [
        make(
            SELECTION_ROW_PIPE if pipelined else SELECTION_ROW,
            core_set,
            compile_args,
            [
                (
                    cores_of[g * qb.SELECTION_SLICES + i],
                    [*addresses, rows, i, offset_rows, g, groups, lo, hi, half, sentinels, *extra],
                )
                for g in range(groups)
                for i in range(qb.SELECTION_SLICES)
            ],
            defines=() if page_table is None else PT_DEFINES,
        )
        for make, half in ((fp.reader_kernel, 0), (fp.writer_kernel, 1))
    ]
    cb_bytes = (
        (49152 if page_table is not None else 32768) if pipelined else 8192
    )  # fold: + 2 x 8192 B of page table slots
    cbs = [fp.cb_descriptor(0, ttnn.uint32, cb_bytes, 1, core_set)]
    io = [*tensors[:-1], *([] if page_table is None else [page_table]), out]
    return fp.run_program(io, fp.program_descriptor(kernels, cbs=cbs))


SELECTION_ROW_KS = fp.kernel_source("qsa_q4", "selection_row_ks.cpp")


def selection_row_ks(block_ids, offsets, keep, fill, *, row0, ks, page_table=None, block_rows=None):
    """K-split selection (F-QSA a, selection_row_ks.cpp): one core per VIRTUAL row v = lane * k + s of ``ks`` (lane l = tile row ``row0 + l`` of ``block_ids``).
    ``block_ids`` uint32 ROW_MAJOR [1, 1, >= row0 + lanes, 512] (the topk output, read in place: row r, byte offset s * 512/k * 4), ``offsets`` uint32 ROW_MAJOR
    [1, 1, rows, 2048/k] (``ksplit.split_offsets``), ``keep`` / ``fill`` uint32 ROW_MAJOR [1, 1, rows, 2048/k + 64] (``ksplit.split_tables``). Returns the
    selection [1, 1, rows, 2048/k + 64] uint32 ROW_MAJOR = sparse_sdpa's indices of the virtual tokens.  ``page_table`` (P5 fold): the ids are the lane's LOGICAL blocks and
    the kernel maps them to physical blocks through row ``row0 + lane`` of the uint32 page table (``offsets`` then hold 0..3 only); ``block_rows`` as in ``selection_row``.
    """

    ttnn = qb.ttnn
    rows, width, body, n_ids = ks.rows, ks.cols, ks.body_cols, ks.ids_per_row
    shape = tuple(block_ids.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[2] < row0 + ks.lanes or shape[3] != qb.BLOCK_IDS:
        raise ValueError(f"block ids must be [1, 1, >= {row0 + ks.lanes}, {qb.BLOCK_IDS}], got {shape}")
    if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("block ids must be uint32 ROW_MAJOR")
    for label, t, w in (("offsets", offsets, body), ("keep", keep, width), ("fill", fill, width)):
        if tuple(t.shape) != (1, 1, rows, w) or t.dtype != ttnn.uint32 or t.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError(f"{label} must be uint32 ROW_MAJOR [1, 1, {rows}, {w}], got {tuple(t.shape)}")
    pt_pages = None if page_table is None else _check_page_table(ttnn, page_table, row0 + ks.lanes, block_rows)
    mesh = block_ids.device()
    nx = mesh.compute_with_storage_grid_size().x
    if mesh.compute_with_storage_grid_size().x * mesh.compute_with_storage_grid_size().y < rows:
        raise ValueError(f"{rows} virtual rows need one core each")
    out = fp.allocate((1, 1, rows, width), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    cores = [ttnn.CoreCoord(v % nx, v // nx) for v in range(rows)]
    core_set = qb._core_rows(cores)
    # per half: ids 1024 | offsets, keep, fill, out: width / 2 words each | (fold) width / 8 page table slots of 64 B
    region = -(-(1024 + 8 * width + (0 if page_table is None else 8 * width)) // 64) * 64
    tensors = (block_ids, offsets, keep, fill, out)
    compile_args = [a for t in tensors for a in fp.accessor_args(t)]
    if page_table is not None:
        compile_args = [*compile_args, *fp.accessor_args(page_table)]
    addresses = [t.buffer_address() for t in tensors]
    extra = [] if page_table is None else [page_table.buffer_address(), pt_pages]
    kernels = [
        make(
            SELECTION_ROW_KS,
            core_set,
            compile_args,
            [
                (
                    cores[ks.row(lane, s)],
                    [*addresses, ks.row(lane, s), row0 + lane, s * n_ids * 4, n_ids, body, width, half, region, *extra],
                )
                for lane in range(ks.lanes)
                for s in range(ks.k)
            ],
            defines=() if page_table is None else PT_DEFINES,
        )
        for make, half in ((fp.reader_kernel, 0), (fp.writer_kernel, 1))
    ]
    cbs = [fp.cb_descriptor(0, ttnn.uint32, 2 * region, 1, core_set)]
    io = [*tensors[:-1], *([] if page_table is None else [page_table]), out]
    return fp.run_program(io, fp.program_descriptor(kernels, cbs=cbs))


KV_ROW_WRITER = fp.kernel_source("qsa_q4", "kv_row_writer.cpp")
KV_ROW_WRITER_KS = fp.kernel_source("qsa_q4", "kv_row_writer_ks.cpp")  # F-QSA (a): 544-wide pool row [V | ones | K]
KV_ROW_WRITER_Q = fp.kernel_source(
    "qsa_q4", "kv_row_writer_q.cpp"
)  # P2 F1 W1: the raw fp8_e4m3 pool (512 / 576 B rows), kv_quant.h
KV_ROW_WRITER_Q_OPT = "O2"  # the instruction-budget gate (tests/test_kv_quant_budget_no_device.py) is measured at this level; the build default for data movement is Os
RING_ROW_WRITER = fp.kernel_source("qsa_q4", "ring_row_writer.cpp")
SEGMENT_ROWS = fp.kernel_source("qsa_q4", "segment_rows.cpp")
SEGMENT_ROWS_MASKED = fp.kernel_source("qsa_q4", "segment_rows_masked.cpp")
POST_ATTENTION_READER = fp.kernel_source("qsa_q4", "post_attention_reader.cpp")
POST_ATTENTION_COMPUTE = fp.kernel_source("qsa_q4", "post_attention_compute.cpp")
POST_SPLIT_READER = fp.kernel_source("qsa_q4", "post_attention_split_reader.cpp")
POST_SPLIT_COMPUTE = fp.kernel_source("qsa_q4", "post_attention_split_compute.cpp")


def post_attention(attention, qg_ws, *, memory_config=None, qg_first: int = 0, tiles: int = 8):
    """``qsa_block.post_attention`` with the batched-read / compute-tilize kernels (qsa_q4/kernels): sigmoid(gate) x attention for the 8 local heads ->
    [1, 1, rows, 2048] bf16 TILE. Same arguments, same bits; only the placement of the attention rows into tiles moved from the reader RISC to the
    tilizer (the 32-lane form is read-latency / scalar-copy bound in main's kernel). ``tiles`` = output tiles per core: 8 = one core per head (default);
    2 or 4 = 32 / 16 cores through the *_split kernels (same math, same CB protocol, T a compile-time argument)."""

    rows = fp.rows_of(qg_ws)
    qb._window(qg_ws, qg_first, qb.QG_WIDTH, "qg")
    if (
        tuple(attention.shape) != (1, qb.SPARSE_HEADS, rows, qb.HEAD_DIM)
        or attention.dtype != qb.BF16
        or attention.layout != qb.ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"attention must be ROW_MAJOR bf16 [1, 32, {rows}, 256], got {tuple(attention.shape)}")
    mesh = qg_ws.device()
    ttnn = qb.ttnn
    out = fp.allocate(
        (1, 1, rows, qb.OUT_WIDTH), qb.BF16, ttnn.TILE_LAYOUT, mesh, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    if tiles != qb.HEAD_TILES:
        return _post_attention_split(attention, qg_ws, out, rows, qg_first, tiles)
    cores = qb._rect(0, 0, LOCAL_HEADS - 1, 0)
    head_cores = [ttnn.CoreCoord(h, 0) for h in range(LOCAL_HEADS)]
    cbs = [fp.cb_descriptor(cb, qb.BF16, qb.TILE_BF16, qb.HEAD_TILES, cores) for cb in (0, 1, 2, 3, 16)]
    reader = fp.reader_kernel(
        POST_ATTENTION_READER,
        cores,
        [*fp.accessor_args(attention), *fp.accessor_args(qg_ws)],
        [
            (c, [attention.buffer_address(), qg_ws.buffer_address(), rows, h, qg_first])
            for h, c in enumerate(head_cores)
        ],
    )
    compute = fp.compute_kernel(POST_ATTENTION_COMPUTE, cores, [], [(c, []) for c in head_cores], fp32_dest=True)
    writer = qb._writer(
        cores,
        [(out, 16)],
        [(c, [(qb.HEAD_TILES, h * qb.HEAD_TILES, 1, qb.HEAD_TILES)]) for h, c in enumerate(head_cores)],
    )
    return fp.run_program([attention, qg_ws, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def _post_attention_split(attention, qg_ws, out, rows, qg_first, tiles):
    if tiles not in (2, 4):
        raise ValueError("tiles per core must be 2, 4 or 8")
    n = LOCAL_HEADS * qb.HEAD_TILES // tiles  # cores, 8 per core row
    ttnn = qb.ttnn
    core_list = [ttnn.CoreCoord(c % qb.LANE_COLUMNS, c // qb.LANE_COLUMNS) for c in range(n)]
    cores = qb._rect(0, 0, qb.LANE_COLUMNS - 1, n // qb.LANE_COLUMNS - 1)
    cbs = [fp.cb_descriptor(cb, qb.BF16, qb.TILE_BF16, qb.HEAD_TILES, cores) for cb in (0, 1, 2, 3, 16)]
    reader = fp.reader_kernel(
        POST_SPLIT_READER,
        cores,
        [*fp.accessor_args(attention), *fp.accessor_args(qg_ws), tiles],
        [
            (
                core,
                [
                    attention.buffer_address(),
                    qg_ws.buffer_address(),
                    rows,
                    c * tiles // qb.HEAD_TILES,
                    qg_first,
                    c * tiles % qb.HEAD_TILES,
                ],
            )
            for c, core in enumerate(core_list)
        ],
    )
    compute = fp.compute_kernel(POST_SPLIT_COMPUTE, cores, [tiles], [(core, []) for core in core_list], fp32_dest=True)
    writer = qb._writer(
        cores, [(out, 16)], [(core, [(tiles, c * tiles, 1, tiles)]) for c, core in enumerate(core_list)]
    )
    return fp.run_program([attention, qg_ws, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


POST_KS_READER = fp.kernel_source("qsa_q4", "post_attention_ks_reader.cpp")
POST_KS_COMPUTE = fp.kernel_source("qsa_q4", "post_attention_ks_compute.cpp")


def post_attention_ks(attention, qg_ws, consts, *, ks, qg_first: int = 0, memory_config=None):
    """K-split ``post_attention`` (F-QSA a): ``attention`` [1, 32, ks.rows, 288] bf16 ROW_MAJOR (sparse_sdpa with the sink and the ones column: 256 numerator + 32
    denominator columns per virtual row) -> [1, 1, rows, 2048] bf16 TILE = sigmoid(gate) x (sum of the lane's k numerators / sum of its k denominators), the lane's
    result on its own tile row, every other row exactly 0. 32 cores x 2 tiles (the post_tiles=2 geometry). ``consts`` = bf16 TILE [1, 1, 32 * (row_tiles + 1), 32]:
    the row-tile group matrices then the dead-row tile (``ksplit.group_matrices`` / ``dead_tile`` stacked)."""

    ttnn = qb.ttnn
    tiles = 2
    rows = fp.rows_of(qg_ws)
    qb._window(qg_ws, qg_first, qb.QG_WIDTH, "qg")
    if (
        tuple(attention.shape) != (1, qb.SPARSE_HEADS, ks.rows, ksp.V_DIM)
        or attention.dtype != qb.BF16
        or attention.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"attention must be ROW_MAJOR bf16 [1, 32, {ks.rows}, {ksp.V_DIM}], got {tuple(attention.shape)}"
        )
    rt = ks.row_tiles
    if (
        tuple(consts.shape) != (1, 1, fp.TILE * (rt + 1), fp.TILE)
        or consts.dtype != qb.BF16
        or consts.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"consts must be bf16 TILE [1, 1, {fp.TILE * (rt + 1)}, {fp.TILE}], got {tuple(consts.shape)}")
    mesh = qg_ws.device()
    out = fp.allocate(
        (1, 1, rows, qb.OUT_WIDTH), qb.BF16, ttnn.TILE_LAYOUT, mesh, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    n = LOCAL_HEADS * qb.HEAD_TILES // tiles  # 32 cores, 8 per core row
    core_list = [ttnn.CoreCoord(c % qb.LANE_COLUMNS, c // qb.LANE_COLUMNS) for c in range(n)]
    cores = qb._rect(0, 0, qb.LANE_COLUMNS - 1, n // qb.LANE_COLUMNS - 1)
    cbs = [fp.cb_descriptor(cb, qb.BF16, qb.TILE_BF16, qb.HEAD_TILES, cores) for cb in (0, 1, 2, 3, 16)]
    cbs += [
        fp.cb_descriptor(4, qb.BF16, qb.TILE_BF16, rt, cores),  # group matrices
        fp.cb_descriptor(5, qb.BF16, qb.TILE_BF16, 1, cores),  # dead rows
        fp.cb_descriptor(6, qb.BF16, qb.TILE_BF16, tiles + 1, cores),  # sums: numerator tiles + denominator
        fp.cb_descriptor(7, qb.BF16, qb.TILE_BF16, 1, cores),  # reciprocal
    ]
    reader = fp.reader_kernel(
        POST_KS_READER,
        cores,
        [*fp.accessor_args(attention), *fp.accessor_args(qg_ws), *fp.accessor_args(consts), tiles],
        [
            (
                core,
                [
                    attention.buffer_address(),
                    qg_ws.buffer_address(),
                    consts.buffer_address(),
                    ks.rows,
                    c * tiles // qb.HEAD_TILES,
                    qg_first,
                    c * tiles % qb.HEAD_TILES,
                    rt,
                ],
            )
            for c, core in enumerate(core_list)
        ],
    )
    compute = fp.compute_kernel(POST_KS_COMPUTE, cores, [tiles, rt], [(core, []) for core in core_list], fp32_dest=True)
    writer = qb._writer(
        cores, [(out, 16)], [(core, [(tiles, c * tiles, 1, tiles)]) for c, core in enumerate(core_list)]
    )
    return fp.run_program([attention, qg_ws, consts, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def kv_row_stage(
    v_ws, row_index, kv_cache, *, lanes, v_first: int = 0, ks: bool = False, fmt: str = "bf16", nan_flag=None
):
    """``qb.KVStage`` for ``main_tail(..., kv_stage=...)``: one core per lane in ``lanes`` (tile rows) writes the lane's packed [v | k] row
    to cache row ``row_index[lane]`` (``row_index`` uint32 ROW_MAJOR [1, 1, 1, 32]); other lanes are not staged (their k / v are dropped).
    Replaces main's staging tiles + 32-row slab write (``main_tail(..., staging, kv_cache)``) by one 1 KB row write per lane.
    ``ks`` (F-QSA a, K-split): the cache rows are 544 wide [v | ones | k] (kv_row_writer_ks.cpp: 1088 bytes per lane).
    ``fmt`` "e4m3" (P2 F1): ``kv_cache`` is the raw FP8 pool and the row is quantized by ``kv_quant.h`` (kv_row_writer_q.cpp: plain 512 B [V | K],
    K-split 576 B [V | ones 0x38 | K | pad 0]); ``nan_flag`` (optional, e4m3 only; uint32 ROW_MAJOR [1, 1, 32, 16], ``kv_pool.nan_flag_create``): a lane whose row held a
    NaN input gets its count written to its 64-byte page (the N1 prefix-cache insertion guard).
    """

    lanes = list(lanes)
    if fmt not in ("bf16", "e4m3"):
        raise ValueError(f"kv_row_stage fmt {fmt!r}: expected 'bf16' or 'e4m3'")
    pool_fp8 = kv_cache.dtype == qb.ttnn.DataType.FP8_E4M3
    if pool_fp8 != (fmt == "e4m3"):
        raise ValueError(
            f"kv_row_stage fmt {fmt!r} with a {kv_cache.dtype} pool: the writer and the pool dtype must agree"
        )
    if nan_flag is not None and fmt != "e4m3":
        raise ValueError(
            "kv_row_stage nan_flag is an e4m3 writer feature (the bf16 writers copy bytes, they never produce 0x7F)"
        )
    if fmt == "e4m3":
        want = kv_quant_row_cols(ks)
        if kv_cache.shape[-1] != want:
            raise ValueError(
                f"the e4m3 {'K-split' if ks else 'plain'} pool row is {want} wide, got {kv_cache.shape[-1]}"
            )
    cores = [qb.ttnn.CoreCoord(i % qb.LANE_COLUMNS, 2 + i // qb.LANE_COLUMNS) for i in range(len(lanes))]

    def kernels(ctx):
        acc = ctx["acc"]
        if fmt == "e4m3":
            source = KV_ROW_WRITER_Q
            defines = [("KQ_KS", "1" if ks else "0")] + ([("KQ_NAN_FLAG", "1")] if nan_flag is not None else [])
            compile_args = [
                *acc(v_ws),
                *acc(row_index),
                *acc(kv_cache),
                *(acc(nan_flag) if nan_flag is not None else []),
            ]
            extra = [nan_flag.buffer_address()] if nan_flag is not None else []
            kw = dict(defines=defines, opt_level=KV_ROW_WRITER_Q_OPT)
        else:
            source, defines, extra, kw = KV_ROW_WRITER_KS if ks else KV_ROW_WRITER, (), [], {}
            compile_args = [*acc(v_ws), *acc(row_index), *acc(kv_cache)]
        return [
            fp.reader_kernel(
                source,
                ctx["staging_set"],
                compile_args,
                [
                    (
                        core,
                        [
                            v_ws.buffer_address(),
                            row_index.buffer_address(),
                            kv_cache.buffer_address(),
                            v_first,
                            lane,
                            *extra,
                        ],
                    )
                    for core, lane in zip(cores, lanes)
                ],
                **kw,
            )
        ]

    io = [v_ws, row_index, kv_cache] + ([nan_flag] if nan_flag is not None else [])
    return qb.KVStage(cores=cores, cb_descriptors=lambda all_set: [], kernels=kernels, io=io)


def kv_quant_row_cols(ks: bool) -> int:
    """Width of an e4m3 pool row in elements (= bytes): plain 512, K-split 576 (``kv_layout.KvLayout("e4m3", ks).row_cols``)."""
    return kv_layout.KvLayout("e4m3", bool(ks)).row_cols


def ring_write(projection, slot, ring, *, lanes, first_tile: int):
    """In place: lane ``lanes[i]``'s raw index key (the 4 tiles of ``projection`` from ``first_tile``, row ``lane``) goes to slot ``slot[lane]`` of user i's ring
    tiles (``ring`` [1, U, 32, 128] TILE, ``slot`` uint32 ROW_MAJOR [1, 1, 1, 32]). One core per lane, one program (replaces the 6-program
    users-to-dim-1 + one-hot multiply / add update)."""

    ttnn = qb.ttnn
    lanes = list(lanes)
    cores = [ttnn.CoreCoord(i % qb.LANE_COLUMNS, i // qb.LANE_COLUMNS) for i in range(len(lanes))]
    core_set = qb._core_rows(cores)
    acc = fp.accessor_args
    kernel = fp.reader_kernel(
        RING_ROW_WRITER,
        core_set,
        [*acc(projection), *acc(slot), *acc(ring)],
        [
            (core, [projection.buffer_address(), slot.buffer_address(), ring.buffer_address(), first_tile, lane, user])
            for user, (core, lane) in enumerate(zip(cores, lanes))
        ],
    )
    cbs = [fp.cb_descriptor(0, qb.BF16, qb.TILE_BF16, 5, core_set)]
    return fp.run_program([projection, slot, ring], fp.program_descriptor([kernel], cbs=cbs))


IDX_PAGE_GATHER = fp.kernel_source("qsa_q4", "idx_page_gather.cpp")


def idx_page_gather(pool, table, out):
    """IDX G1: ``out`` page j = ``pool`` page ``table[j]`` for every page of ``out`` (the prefill staging slab the stock ``indexer_score_dsa`` reads; pages past the lane's mapped ones
    hold whatever the table maps them to, the scratch page for the padding of ``page_row``). ``pool`` [P, 1, 32, 128] bf16 TILE (the paged index pool), ``table`` uint32 / int32
    ROW_MAJOR [1, 1, 1, N] (N a multiple of 16, N >= out pages; a per-call persistent tensor), ``out`` [1, 1, W, 128] bf16 TILE (W a multiple of 32). Entries >= P read page 0.
    Shapes decide the program (no page id or length in any argument that varies per call)."""

    ttnn = qb.ttnn
    ps, ts, os_ = tuple(pool.shape), tuple(table.shape), tuple(out.shape)
    if (
        len(ps) != 4
        or ps[1:] != (1, fp.TILE, qb.INDEX_HEAD_DIM)
        or pool.dtype != qb.BF16
        or pool.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"pool must be bf16 TILE [P, 1, 32, 128], got {ps} {pool.dtype}")
    if (
        os_[:2] != (1, 1)
        or os_[3] != qb.INDEX_HEAD_DIM
        or os_[2] % fp.TILE
        or out.dtype != qb.BF16
        or out.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"out must be bf16 TILE [1, 1, 32k, 128], got {os_} {out.dtype}")
    pages = os_[2] // fp.TILE
    if (
        len(ts) != 4
        or ts[:3] != (1, 1, 1)
        or ts[3] % 16
        or ts[3] < pages
        or table.dtype not in (ttnn.uint32, ttnn.int32)
        or table.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"table must be uint32 / int32 ROW_MAJOR [1, 1, 1, N], N % 16 == 0, N >= {pages}; got {ts} {table.dtype}"
        )
    mesh = pool.device()
    work = fp.split_work(-(-pages // 16), mesh)
    core_set = fp.core_set(work)
    acc = fp.accessor_args
    kernel = fp.reader_kernel(
        IDX_PAGE_GATHER,
        core_set,
        [qb.INDEX_TILES, qb.TILE_BF16, *acc(pool), *acc(table), *acc(out)],
        [
            (
                w.core,
                [pool.buffer_address(), table.buffer_address(), out.buffer_address(), w.start, w.count, pages, ps[0]],
            )
            for w in work
        ],
    )
    cbs = [
        fp.cb_descriptor(0, ttnn.uint32, 64, 1, core_set),
        fp.cb_descriptor(1, qb.BF16, qb.TILE_BF16, qb.INDEX_TILES, core_set),
    ]
    return fp.run_program([pool, table, out], fp.program_descriptor([kernel], cbs=cbs))


IDX_SCORE_READER = fp.kernel_source("qsa_q4", "idx_score_reader.cpp")
IDX_SCORE_COMPUTE = fp.kernel_source("qsa_q4", "idx_score_compute.cpp")
IDX_SCORE_WRITER = fp.kernel_source("qsa_q4", "idx_score_writer.cpp")
IDX_SCORE_LANE_READER = fp.kernel_source(
    "qsa_q4", "idx_score_lane_reader.cpp"
)  # S1.v2: every lane scored over its OWN live chunks (c-idx/IDX_S1V2.md)
IDX_SCORE_LANE_COMPUTE = fp.kernel_source("qsa_q4", "idx_score_lane_compute.cpp")
IDX_SCORE_LANE_WRITER = fp.kernel_source("qsa_q4", "idx_score_lane_writer.cpp")
IDX_SCORE_KC = 8  # key tiles (= pool pages) per scorer chunk: 8 pages = 256 score columns
IDX_SCORE_FIDELITY = (
    qb.ttnn.MathFidelity.HiFi4
)  # the stock indexer_score_dsa's (bf16 DEST in both); GLM's scorer runs HiFi2: ttsim shows the same error for both, silicon decides on timing
IDX_SCORE_MIN_COLS = 512  # the live bound's floor (GLM granule: whole top-k chunks)


def s1_plan(lanes: int, total_chunks: int, cores: int, live_chunks=None):
    """The work split of ``index_score_paged`` (pure python: the probe logs it per cell, the host tests pin it).  IDX v2 (audit B-1): the FLOOR split ``n_bands = cores // lanes`` so that
    ``items = lanes * n_bands <= cores`` (every core gets one item; GLM's ``scorer_bands`` rounds UP and, on a harvested grid such as 110 cores, gave some cores TWO items: the makespan
    was set by those stragglers and a 0.35 TB/s kernel read 0.26-0.28).  ``balance`` = mean / max over the used cores of the chunks a core processes (item i of ``items`` goes to core
    ``i % n_cores``; only the first ``live_chunks`` chunks of a lane row are processed), 1.0 = perfectly even."""
    n_bands = max(1, min(cores // lanes, total_chunks))
    band_chunks = -(-total_chunks // n_bands)
    n_bands = -(-total_chunks // band_chunks)
    items = lanes * n_bands
    n_cores = min(items, cores)
    live = total_chunks if live_chunks is None else min(int(live_chunks), total_chunks)
    work = [0] * n_cores
    for it in range(items):
        band = it % n_bands
        work[it % n_cores] += max(0, min((band + 1) * band_chunks, total_chunks, live) - band * band_chunks)
    return dict(
        n_bands=n_bands,
        band_chunks=band_chunks,
        items=items,
        n_cores=n_cores,
        max_items_per_core=-(-items // n_cores),
        balance=(sum(work) / n_cores) / max(work) if max(work) else 1.0,
    )


def s1_lane_plan(lanes: int, total_chunks: int, cores: int, valid, kc: int = 8):
    """The work of ``index_score_paged(lane_bound=True)`` (S1.v2; pure python, mirrors idx_score_bound.hpp): lane b scores ``live_b = clamp(ceil(valid[b] / (32 kc)), 1, total_chunks)`` chunks, split over
    the SAME ``n_bands`` bands as the static plan (``per_band = ceil(live_b / n_bands)``; a band that starts past ``live_b`` is empty); item i = (lane i // n_bands, band i % n_bands) goes to core
    ``i % n_cores``.  ``streamed`` = chunks read in total (= ``useful``: no dead chunk is touched; S1 v1 streams ``lanes * max(live_b)``), ``max_work`` = chunks of the busiest core (the makespan in
    chunks), ``balance`` = mean / max over the used cores."""
    plan = s1_plan(lanes, total_chunks, cores)
    n_bands, items, n_cores = plan["n_bands"], plan["items"], plan["n_cores"]
    chunk = 32 * kc
    live = [min(max(1, -(-int(v) // chunk)), total_chunks) for v in valid]
    work = [0] * n_cores
    for it in range(items):
        b, band = divmod(it, n_bands)
        per = -(-live[b] // n_bands)
        work[it % n_cores] += max(0, min(band * per + per, live[b]) - band * per)
    return dict(
        n_bands=n_bands,
        items=items,
        n_cores=n_cores,
        live_chunks=live,
        streamed=sum(work),
        useful=sum(live),
        max_work=max(work),
        balance=(sum(work) / n_cores) / max(work),
        v1_streamed=lanes * max(live),
    )


def index_score_paged(
    iqr,
    gate,
    pool,
    table,
    valid_rows,
    out,
    *,
    lanes: int,
    row0: int = 0,
    segments: int = 1,
    bound=None,
    lane_bound: bool = False,
    kc: int = IDX_SCORE_KC,
    fidelity=None,
    _max_cores: int = 0,
):
    """IDX S1: the decode scorer of the paged index pool, per lane, no key gather (port of GLM ``index_score_decode``, c-idx/IDX_DESIGN.md s2.5).
    ``out[lane * segments + s, 0, 0, c] = score of block s * seg_cols + c`` of lane ``lane`` = sum_h gate[h] * relu(iqr[h, row0 + lane] . key[block]), the lane's keys read
    through its row of the page table (key tile kt = pool page ``table[row0 + lane][kt]``; an entry >= P reads page 0), written as bf16; every column >= ``valid_rows[lane]`` that
    lies in a scored chunk is OVERWRITTEN with the finite NEG 0xFF7F (a NaN or stale key under the mask never survives). With ``bound`` ([1, 1] uint32 ROW_MAJOR, columns in use this step,
    one value per chip) only the first ceil(bound / 256) chunks (at least one) of every lane's row are read and written: the columns beyond stay untouched, the caller guarantees
    ``bound >= valid_rows[lane]`` for every lane and ``bound >= IDX_SCORE_MIN_COLS`` unless the row is shorter. Without ``bound`` the whole row is scored.
    ``lane_bound=True`` (S1.v2, the per-lane chunk bound; excludes ``bound``): every lane is scored over its OWN ceil(valid_rows[lane] / 256) chunks (at least one, capped at the row width): the columns beyond
    a lane's last live chunk are untouched, no dead chunk is read, computed or written (S1 v1 streams ``lanes x bound``); the caller bounds every consumer of the row by the same ``valid_rows``.
    ``_max_cores`` (> 0) caps the work grid: a test hook (more than one item per core).
    ``iqr`` [1, H, 32, 128] bf16 TILE (the index_tail4 query output; row = lane row, H = the chip's index heads), ``gate`` [1, 1, 32, H] bf16 TILE (the stock ``index_gate``: row 0 is the
    head weights), ``pool`` [P, 1, 32, 128] bf16 TILE, ``table`` uint32 ROW_MAJOR [1, 1, R, N] (R >= row0 + lanes, N % 16 == 0, N >= W / 32; the lane rows of the host-staged table),
    ``valid_rows`` [lanes, 1] uint32 ROW_MAJOR (complete blocks per lane), ``out`` [lanes * segments, 1, 1, W / segments] bf16 ROW_MAJOR with W / segments a multiple of 256
    (``segments`` > 1: the segment rows of the two-stage top-k). Shapes decide the program; the page ids, bound and lengths are tensor values read at every launch.
    """

    ttnn = qb.ttnn
    qs, gs, ps, ts, vs, os_ = (tuple(x.shape) for x in (iqr, gate, pool, table, valid_rows, out))
    d = qb.INDEX_HEAD_DIM
    if (
        len(qs) != 4
        or qs[0] != 1
        or qs[2] != fp.TILE
        or qs[3] != d
        or iqr.dtype != qb.BF16
        or iqr.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"iqr must be bf16 TILE [1, H, 32, {d}], got {qs} {iqr.dtype}")
    heads = qs[1]
    if gs != (1, 1, fp.TILE, heads) or gate.dtype != qb.BF16 or gate.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"gate must be bf16 TILE [1, 1, 32, {heads}], got {gs} {gate.dtype}")
    if len(ps) != 4 or ps[1:] != (1, fp.TILE, d) or pool.dtype != qb.BF16 or pool.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"pool must be bf16 TILE [P, 1, 32, {d}], got {ps} {pool.dtype}")
    if not 1 <= kc <= 8:
        raise ValueError(f"kc must be 1..8 (bf16 DEST half-sync), got {kc}")
    if not 1 <= heads <= 16:
        raise ValueError(f"heads must be 1..16 (the face-pair scratch of the reader), got {heads}")
    for name, t in (
        ("iqr", iqr),
        ("gate", gate),
        ("pool", pool),
        ("table", table),
        ("valid_rows", valid_rows),
        ("out", out),
    ) + ((("bound", bound),) if bound is not None else ()):
        if (
            t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):  # the accessors carry no shard runtime args
            raise ValueError(f"{name} must be DRAM / L1 interleaved, got {t.memory_config()}")
    if lanes < 1 or row0 < 0 or row0 + lanes > fp.TILE:
        raise ValueError(f"lanes {lanes} from tile row {row0} exceed the 32 rows of iqr")
    if (
        len(os_) != 4
        or os_[0] != lanes * segments
        or os_[1:3] != (1, 1)
        or out.dtype != qb.BF16
        or out.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"out must be bf16 ROW_MAJOR [{lanes * segments}, 1, 1, W / {segments}], got {os_} {out.dtype}"
        )
    seg_cols = os_[3]
    chunk_cols = fp.TILE * kc
    if seg_cols % chunk_cols:
        raise ValueError(f"the segment width {seg_cols} must be a multiple of {chunk_cols} (one scorer chunk)")
    width = seg_cols * segments
    tt = width // fp.TILE  # key tiles (pool pages) per lane row
    total_chunks = tt // kc
    if (
        len(ts) != 4
        or ts[:2] != (1, 1)
        or ts[2] < row0 + lanes
        or ts[3] % 16
        or ts[3] < tt
        or table.dtype != ttnn.uint32
        or table.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"table must be uint32 ROW_MAJOR [1, 1, >= {row0 + lanes}, N], N % 16 == 0, N >= {tt}; got {ts} {table.dtype}"
        )
    if vs != (lanes, 1) or valid_rows.dtype != ttnn.uint32 or valid_rows.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"valid_rows must be uint32 ROW_MAJOR [{lanes}, 1], got {vs} {valid_rows.dtype}")
    if lane_bound and bound is not None:
        raise ValueError("lane_bound (per-lane chunk bound from valid_rows) excludes the scalar bound")
    bounded = bound is not None
    if bounded and (
        tuple(bound.shape) != (1, 1) or bound.dtype != ttnn.uint32 or bound.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"bound must be uint32 ROW_MAJOR [1, 1], got {tuple(bound.shape)} {bound.dtype}")
    mesh = pool.device()
    grid = mesh.compute_with_storage_grid_size()
    n_grid = min(grid.x * grid.y, _max_cores) if _max_cores > 0 else grid.x * grid.y
    plan = s1_plan(lanes, total_chunks, n_grid)
    n_bands, band_chunks, items, n_cores = plan["n_bands"], plan["band_chunks"], plan["items"], plan["n_cores"]
    cores = [ttnn.CoreCoord(c // grid.y, c % grid.y) for c in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    tab_bytes = (
        -(-(band_chunks * kc + 32) * 4 // 64) * 64
    )  # the span of one band's table entries, 64 B groups both ends (+32 entries: IDX v2, audit A-4: proven +16 only for kc = 8)
    out_row_bytes = out.buffer_page_size()
    if out_row_bytes != seg_cols * 2:
        raise ValueError(f"out page {out_row_bytes} B != {seg_cols * 2} B")
    tile = qb.TILE_BF16
    cb = fp.cb_descriptor
    dt = qb.INDEX_TILES
    cbs = [
        cb(0, qb.BF16, tile, dt, core_set),  # query block
        cb(1, qb.BF16, tile, 2 * kc * dt, core_set),  # key chunks, double-buffered
        cb(2, qb.BF16, tile, 1, core_set),  # w-row tile
        cb(3, qb.BF16, tile, kc, core_set),  # S tiles
        cb(4, qb.BF16, tile, 2 * kc, core_set),  # out tiles (row 0 valid), double-buffered
        cb(5, qb.BF16, 64 * kc, 2, core_set),  # writer lines (scratch)
        cb(6, qb.BF16, 1024, dt * heads + 1, core_set),  # query / w face pairs (reader scratch)
        cb(7, ttnn.uint32, 64, 1, core_set),  # the lane's bound page (writer scratch)
        cb(8, ttnn.uint32, 64, 1, core_set),  # the live bound's mailbox page (reader -> compute)
        cb(9, ttnn.uint32, tab_bytes, 1, core_set),  # the band's page-table span (reader scratch)
    ]
    acc = fp.accessor_args
    bound_t = bound if bounded else iqr  # placeholder accessor when unbounded (never read)
    bound_rt = [bound.buffer_address(), bound.buffer_aligned_page_size()] if bounded else [0, 64]
    if (
        lane_bound
    ):  # S1.v2: the fifth reader accessor / runtime pair is valid_rows (no scalar bound tensor), the writer has no bound pair
        valid_rt = [valid_rows.buffer_address(), valid_rows.buffer_aligned_page_size()]
        if valid_rt[1] > 64:  # the reader / writer land one valid_rows page in a 64 B scratch CB page (cb 7 / 8)
            raise ValueError(f"valid_rows page {valid_rt[1]} B exceeds the 64 B scratch page of the lane kernels")
        reader_ct = (
            [dt, kc, tt, tile, heads, 1, ps[0]] + acc(iqr) + acc(pool) + acc(gate) + acc(table) + acc(valid_rows)
        )
        compute_ct = [dt, kc, 1]
        writer_ct = [kc] + acc(out) + [seg_cols, segments] + acc(valid_rows)
    else:
        reader_ct = (
            [dt, kc, tt, tile, heads, int(bounded), ps[0]]
            + acc(iqr)
            + acc(pool)
            + acc(gate)
            + acc(table)
            + acc(bound_t)
        )
        compute_ct = [dt, kc, int(bounded)]
        writer_ct = (
            [kc] + acc(out) + [seg_cols, segments] + acc(valid_rows) + [int(bounded)] + acc(bound if bounded else out)
        )
    reader_rt, compute_rt, writer_rt = [], [], []
    for c, core in enumerate(cores):
        n_items = (items - c + n_cores - 1) // n_cores
        reader_rt.append(
            (
                core,
                [
                    c,
                    n_items,
                    n_cores,
                    iqr.buffer_address(),
                    pool.buffer_address(),
                    gate.buffer_address(),
                    n_bands,
                    band_chunks,
                    total_chunks,
                ]
                + (valid_rt if lane_bound else bound_rt)
                + [table.buffer_address(), table.buffer_page_size(), row0],
            )
        )
        compute_rt.append((core, [c, n_items, n_cores, n_bands, band_chunks, total_chunks]))
        writer_rt.append(
            (
                core,
                [c, n_items, n_cores, out.buffer_address(), out_row_bytes, n_bands, band_chunks, total_chunks]
                + [valid_rows.buffer_address(), valid_rows.buffer_aligned_page_size()]
                + ([] if lane_bound else bound_rt),
            )
        )
    src = (
        (IDX_SCORE_LANE_READER, IDX_SCORE_LANE_COMPUTE, IDX_SCORE_LANE_WRITER)
        if lane_bound
        else (IDX_SCORE_READER, IDX_SCORE_COMPUTE, IDX_SCORE_WRITER)
    )
    kernels = [
        fp.reader_kernel(src[0], core_set, reader_ct, reader_rt),
        fp.compute_kernel(src[1], core_set, compute_ct, compute_rt, fidelity=fidelity or IDX_SCORE_FIDELITY),
        fp.writer_kernel(src[2], core_set, writer_ct, writer_rt),
    ]
    io = [iqr, gate, pool, table, valid_rows] + ([bound] if bounded else []) + [out]
    return fp.run_program(io, fp.program_descriptor(kernels, cbs=cbs))


def segment_rows(scores, segments, width: int, positions=None):
    """Row r of the result [1, 1, len(segments), width] = columns ``segments[r] * width`` .. ``+ width`` of row r of ``scores`` ([1, 1, >= rows, k * width]
    bf16 ROW_MAJOR): the wide indexer's own-user score segment of every row, one core and one 4 KB row copy per row (replaces ttnn.embedding).
    ``positions`` (uint32 ROW_MAJOR [1, 1, 1, 32], the position P of every tile row): the length mask is applied too (columns >= (P + 1) >> 2 become the
    most negative finite bf16: replaces ttnn.add(scores, neg_mask), see segment_rows_masked.cpp).
    """

    ttnn = qb.ttnn
    rows = len(segments)
    shape = tuple(scores.shape)
    if (
        len(shape) != 4
        or shape[2] < rows
        or shape[3] % width
        or scores.dtype != qb.BF16
        or scores.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"scores must be ROW_MAJOR bf16 [1, 1, >= {rows}, k * {width}], got {shape}")
    mesh = scores.device()
    out = fp.allocate((1, 1, rows, width), qb.BF16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    cores = qb._lane_cores(rows, 0)
    core_set = qb._core_rows(cores)
    acc = fp.accessor_args
    masked = positions is not None
    if masked and (width * 2) % 64:
        raise ValueError("masked segment_rows needs width * 2 to be a multiple of 64")
    kernel = fp.reader_kernel(
        SEGMENT_ROWS_MASKED if masked else SEGMENT_ROWS,
        core_set,
        [*acc(scores), *acc(out), *(acc(positions) if masked else [])],
        [
            (
                core,
                [scores.buffer_address(), out.buffer_address(), r, int(seg) * width * 2, width * 2]
                + ([positions.buffer_address()] if masked else []),
            )
            for r, (core, seg) in enumerate(zip(cores, segments))
        ],
    )
    cbs = [fp.cb_descriptor(0, qb.BF16, width * 2 + (128 if masked else 0), 1, core_set)]
    return fp.run_program([scores, *([positions] if masked else []), out], fp.program_descriptor([kernel], cbs=cbs))


class Parts:
    """The descriptor pieces of ONE program launch (``index_tail4`` / ``main_tail_live`` with ``build_only=True``): ``io`` = inputs first, the output last.
    ``run()`` launches them as the program they came from; ``tails_fused`` launches the union of two."""

    def __init__(self, kernels, cbs, semaphores, io):
        self.kernels, self.cbs, self.semaphores, self.io = list(kernels), list(cbs), list(semaphores), list(io)

    def run(self):
        return fp.run_program(self.io, fp.program_descriptor(self.kernels, cbs=self.cbs, semaphores=self.semaphores))

    def cores(self) -> set:
        """Every core any kernel, CB or semaphore of the launch is placed on."""
        found = set()
        for item in (*self.kernels, *self.cbs, *self.semaphores):
            for r in item.core_ranges.ranges():
                found |= {(x, y) for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)}
        return found

    @property
    def top(self) -> int:
        """The number of core rows from row 0 down to the lowest row used."""
        return 1 + max(y for _, y in self.cores())


def index_pairs(users: int, heads: int, query: bool = True) -> int:
    """``index_tail4``'s query-pair count (core pairs, two core rows each) for ``users`` key lanes and ``heads`` query heads."""
    return max(users, heads if query else 1)


def main_tail_rows(lanes: int) -> int:
    """Core rows of ``main_tail_live`` + ``kv_row_stage`` for ``lanes`` live lanes: 2 (norm / rope) + 1 staging row per 8 lanes."""
    return 3 + (lanes - 1) // qb.LANE_COLUMNS


def tails_fit(mesh, lanes: int, npairs: int) -> bool:
    """Whether ``main_tail_live`` (``lanes`` live lanes) and one ``index_tail4`` program of ``npairs`` pairs stack in the compute grid
    (``tails_fused``): ``main_tail_rows(lanes) + 2 * ceil(npairs / 8)`` core rows, ``LOCAL_HEADS + 2`` columns."""
    grid = mesh.compute_with_storage_grid_size()
    rows = main_tail_rows(lanes) + 2 * -(-npairs // qb.LANE_COLUMNS)
    return grid.x >= LOCAL_HEADS + 2 and grid.y >= rows


RING_GROUPS = 16  # K2 (RING_POS): ring snapshot groups per user, group = position & 15 (mirrored in the kernels and in qsa_wide.RING_GROUPS)
RING_DEFINES = [
    ("RING_POS", "1")
]  # K-D (D-713): lane-parallel, position-keyed index program (index_tail_reader_norm / writer_norm / writer_rope)
IDX_DEFINES = [
    ("IDX_PAGED", "1")
]  # IDX: the two writers take the cache tile row of every lane from a host-staged u32 vector (``tile_ids``) instead of ring_user * lane_tile_rows + (row >> 5)


def _check_tile_ids(ttnn, tile_ids, rows):
    shape = tuple(tile_ids.shape)
    if (
        len(shape) != 4
        or shape[:3] != (1, 1, 1)
        or shape[3] != fp.TILE
        or tile_ids.dtype != ttnn.uint32
        or tile_ids.layout != ttnn.ROW_MAJOR_LAYOUT
    ):  # IDX v2 (audit A-5): EXACTLY 32 entries (the writers read one 128 B vector into cb_poscw; a wider one over-reads)
        raise ValueError(
            f"tile_ids must be a uint32 ROW_MAJOR [1, 1, 1, {fp.TILE}] tensor, got {shape} {tile_ids.dtype}"
        )


INDEX_TAIL = {
    "reader_norm": fp.kernel_source("qsa_q4", "index_tail_reader_norm.cpp"),
    "writer_norm": fp.kernel_source("qsa_q4", "index_tail_writer_norm.cpp"),
    "writer_rope": fp.kernel_source("qsa_q4", "index_tail_writer_rope.cpp"),
}


def index_tail4(
    projection,
    position,
    index_q_norm,
    index_k_norm,
    cos,
    sin,
    block_cos,
    block_sin,
    ring,
    compressed_cache,
    *,
    lanes,
    heads: int = 4,
    eps: float = qb.EPS,
    index_q_first: int = 0,
    index_k_first: int = 16,
    user_of=None,
    query: bool = True,
    first_row: int = 0,
    rows_per_user: int = 1,
    build_only: bool = False,
    tile_ids=None,
    ring_pos: bool = False,
):
    """``ring_pos`` (K2, K-D D-713, default False = every kernel and argument unchanged): ONE lane per core and ALL lanes of all users in this one program (``rows_per_user`` must be 1, ``user_of`` gives
    the ring / cache user of every lane and repeats for the lanes of one user): the ring tensor is ``[1, users * RING_GROUPS, 32, 128]`` (page group g of user u at index g * users + u, group = position & 15);
    a lane reads the committed ring from group (P[first lane of its user] - 1) & 15, patches the raw keys of the earlier lanes of its user and its own, writes the result to group P & 15 and writes its
    compressed cache row only when P & 3 == 3.  A round's lanes may then be rejected after the fact without any rollback (the groups of rejected lanes are never read) and the program time is flat in the
    rows per user (the lanes run on separate core pairs).  ``qsa_wide`` is the host model.

    ``tile_ids`` (IDX, default None = the per-user slab above): uint32 ROW_MAJOR [1,1,1,32], the cache tile row (= physical page id) each lane's compressed row is written to;
    ``compressed_cache`` is then the PAGED index pool [pages, 1, 32, 128] (any number of pages: a lane writes tile ``tile_ids[lane]``, row ``(P // 4) & 31``; an idle lane's entry is the scratch
    page 0) and the writers are built with ``IDX_PAGED``. The ring is still indexed by the user. ``qsa_block.index_tail`` for this chip: ``heads`` index query heads (pair j < heads takes head j of the query window) and the raw-key ring / pooled
    key / compressed-cache update of the users in ``lanes`` (tile rows of ``projection``; user i = ``lanes[i]``), ONE program that replaces the
    index-query slice + view + rms_norm + RoPE and the ring / pool / compressed-row chain. Returns the rotated index query ``[1, heads, rows, 128]`` bf16 TILE.

    ``ring`` [1, U, 32, 128], ``compressed_cache`` [U, 1, 32k, 128] are indexed by the USER (lane - lanes[0]); ``position.kv_block_start`` is the uint32 [1,1,1,32] vector of
    the FULL position P of every tile row (qsa_q4 kernels read it with one 128 B read; main's kernels need P & ~31 plus 32 one-hot tiles), ``position.kv_row_hit`` is only passed
    for main's argument layout (shape-checked by ``qb._position_inputs``, never read). main's kernels are used unchanged except three copies in qsa_q4/kernels that take two
    more runtime args (ring_user, out_first); the semaphore / CB protocol is main's, replicated on ``heads`` query pairs (each pair only talks to its own rope core).

    MTP (lane = (user, row)): ``user_of`` (default ``lane - lanes[0]``) is the ring / cache USER of every lane in ``lanes`` (which then need not be consecutive):
    the per-core ``ring_user`` runtime arg is the lane's user, so ONE ring / cache serves several lanes of different programs. A user's two rows must NOT be in
    one program (their ring read-modify-write and cache row would race): call this once for the row-0 lanes (``query=True``) and once for the row-1 lanes
    (``query=False``: no index query, the returned ``[1, 1, rows, 128]`` tensor is dummy and the caller frees it); the program order is the ordering the two-row
    block edge needs (row 0 completes its block before row 1's key enters the ring; row 1 sees row 0's key). ``ring`` / ``compressed_cache`` then hold
    ``max(user_of) + 1 >= len(lanes)`` users.

    K1 (``rows_per_user`` r > 1, one program for all rows of a user): ``lanes[j]`` is the FIRST tile row of user j and the pair of user j runs the r CONSECUTIVE lanes
    ``lanes[j] .. lanes[j] + r - 1`` one after the other (rows in order, so row k completes its block before row k + 1's key enters the ring; ``user_of`` defaults to
    ``range(users)``). The r lanes share the user's ring / compressed cache; the norm reader reads the ring from DRAM for the first lane only, lane k + 1 patches its key row
    into the ring tiles of lane k that are still in the CB (the ring write of lane k may not have landed), the writers drain in order, each lane barriered. ``query`` and
    ``heads`` are as for r = 1 (the query is computed once, for all tile rows, by the pairs j < heads). Replaces the r programs of the MTP chain.

    ``lanes=()`` (D-69 fix S, draft passes): ALL pairs are key-less query-only pairs (lane_count 0, do_query 1 = the protocol of the pairs ``j >= users`` above): the program computes
    the ``heads`` index query heads of every tile row and touches neither the ring nor the compressed cache (they are only passed along).

    ``first_row`` (default 0, tail fusion): the program's core rows start at this row (``2 * ceil(npairs / 8)`` rows from there; the kernels hold no grid constant, every core
    coordinate is a runtime argument built here); ``build_only``: return the ``Parts`` of the launch instead of running it (``tails_fused`` merges them with ``main_tail_live``'s).
    """

    ttnn = qb.ttnn
    lanes = list(lanes)
    users = len(lanes)
    if users == 0 and not query:
        raise ValueError(
            "index_tail4 without lanes needs query=True (all pairs key-less: the query-only program of the draft passes)"
        )
    rpu = int(rows_per_user)
    if not 1 <= rpu <= 4:
        raise ValueError(f"rows_per_user must be 1 .. 4 (one ring slot per row), got {rows_per_user}")
    ring_pos = bool(ring_pos)
    if ring_pos and (rpu != 1 or user_of is None or not users):
        raise ValueError("ring_pos: rows_per_user 1 (one lane per core), explicit user_of and at least one lane")
    if user_of is None:
        if users and lanes != list(range(lanes[0], lanes[0] + rpu * users, rpu)):
            raise ValueError("lanes must be consecutive tile rows (rows_per_user apart)")
        user_of = list(range(users))
    user_of = list(user_of)
    if len(user_of) != users or (users and min(user_of) < 0) or (not ring_pos and len(set(user_of)) != users):
        raise ValueError(f"user_of must give one distinct ring / cache user per lane, got {user_of} for lanes {lanes}")
    if ring_pos:
        by_user: dict = {}
        for lane, u in zip(lanes, user_of):
            by_user.setdefault(u, []).append(lane)
        if len(set(lanes)) != users or any(
            ls != list(range(min(ls), min(ls) + len(ls))) for ls in by_user.values()
        ):  # the kernel patches the lanes user_first .. lane - 1 of a user: they must be its consecutive tile rows, in position order
            raise ValueError(
                f"ring_pos: the lanes of a user must be consecutive tile rows, got lanes {lanes} user_of {user_of}"
            )
        user_first = {u: min(ls) for u, ls in by_user.items()}
    if users and max(lanes) + rpu > fp.rows_of(projection):
        raise ValueError(f"lanes {lanes} x rows_per_user {rpu} run past the {fp.rows_of(projection)} tile rows")
    if rpu > 1 and any(b - a < rpu for a, b in zip(sorted(lanes), sorted(lanes)[1:])):
        raise ValueError(f"the {rpu} lanes of two users overlap: lanes {lanes}")
    if ring_pos:
        pool = max(user_of) + 1  # ring users (the ring tensor holds RING_GROUPS snapshot groups of them)
    else:
        pool = (
            max(users, max(user_of) + 1) if users else int(ring.shape[1])
        )  # no lanes: ring / cache are only passed along (never read or written)
    if not query:
        heads = 1
    rows = fp.rows_of(projection)
    qb._window(projection, index_q_first, heads * qb.INDEX_HEAD_DIM, "index query")
    qb._window(projection, index_k_first, qb.INDEX_HEAD_DIM, "raw key")
    if not 1 <= heads or (heads > users and not query):
        raise ValueError("one query pair per head: heads >= 1 (and heads <= users unless query)")
    npairs = max(
        users, heads
    )  # pairs j >= users are key-less QUERY-ONLY pairs (lane_count 0, do_query 1: the protocol of the MTP row-1 program, mirrored)
    block_start, row_hit = qb._position_inputs(position, rows)
    for label, weight in (("index_q_norm", index_q_norm), ("index_k_norm", index_k_norm)):
        qb._expect(weight, (1, 1, 1, qb.INDEX_HEAD_DIM), qb.BF16, ttnn.TILE_LAYOUT, label)
    for label, table in (("cos", cos), ("sin", sin), ("block_cos", block_cos), ("block_sin", block_sin)):
        qb._expect(table, (1, 1, rows, qb.ROPE_DIM), qb.BF16, ttnn.TILE_LAYOUT, label)
    qb._expect(
        ring,
        (1, pool * (RING_GROUPS if ring_pos else 1), fp.TILE, qb.INDEX_HEAD_DIM),
        qb.BF16,
        ttnn.TILE_LAYOUT,
        "raw-key ring",
    )
    cache_shape = tuple(compressed_cache.shape)
    paged = tile_ids is not None
    if paged:
        _check_tile_ids(ttnn, tile_ids, rows)
    wr_hit = tile_ids if paged else row_hit  # the kv_row_hit slot of the writers carries the tile vector
    ring_defines = RING_DEFINES if ring_pos else []
    wr_defines = [*(IDX_DEFINES if paged else ()), *ring_defines]
    if (
        len(cache_shape) != 4
        or (cache_shape[0] != pool and not paged)
        or (paged and cache_shape[2] != fp.TILE)
        or cache_shape[1] != 1
        or cache_shape[2] % fp.TILE
        or cache_shape[3] != qb.INDEX_HEAD_DIM
        or compressed_cache.dtype != qb.BF16
        or compressed_cache.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"compressed cache must be TILE bf16 [{pool}, 1, 32k, 128], got {cache_shape}")
    lane_tile_rows = cache_shape[2] // fp.TILE  # paged: 1, unused by the IDX_PAGED writers
    ring_pages = {index: pages for index, _, pages in qb._INDEX_TAIL_CBS}
    if rpu > 1 and (
        ring_pages.get(10) != qb.INDEX_TILES or ring_pages.get(26) != 2 or ring_pages.get(27) != 2
    ):  # K1 (audit F1): lane i > 0 patches the ring tiles lane i - 1 left in cb_ring (exactly one lane: the write pointer wraps back to the same address), and the key hand-off
        # writes the rope core's cb_in_k / cb_rot_k at fixed addresses (exactly 2 pages pushed 2 at a time)
        raise ValueError(
            f"rows_per_user > 1 needs cb_ring (10) = {qb.INDEX_TILES} pages and cb_in_k / cb_rot_k (26 / 27) = 2 pages, got {ring_pages.get(10)} / {ring_pages.get(26)} / {ring_pages.get(27)}"
        )
    mesh = projection.device()
    out = fp.allocate((1, heads, rows, qb.INDEX_HEAD_DIM), qb.BF16, ttnn.TILE_LAYOUT, mesh)
    pair_rows = -(-npairs // qb.LANE_COLUMNS)
    qb._require_grid(mesh, min(npairs, qb.LANE_COLUMNS), first_row + 2 * pair_rows, "index_tail lanes")
    norm_cores, rope_cores = qb._lane_cores(npairs, first_row, 2), qb._lane_cores(npairs, first_row + 1, 2)
    coords = qb.noc_coords(mesh, [*norm_cores, *rope_cores])
    norm_set, rope_set = qb._core_rows(norm_cores), qb._core_rows(rope_cores)
    both = qb._rect(0, first_row, min(npairs, qb.LANE_COLUMNS) - 1, first_row + 2 * pair_rows - 1)
    cbs = [fp.cb_descriptor(i, dt, fp.TILE_BYTES[dt], pages, both) for i, dt, pages in qb._INDEX_TAIL_CBS]
    cbs.append(
        ttnn.CBDescriptor(
            total_size=qb.INDEX_TILES * qb.TILE_BF16,
            core_ranges=both,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=cb, data_format=qb.BF16, page_size=qb.TILE_BF16)
                for cb in (qb.CB_RINGC, qb.CB_RINGW)
            ],
        )
    )
    cbs += [fp.cb_descriptor(cb, ttnn.uint32, qb.POS_PAGE, 1, both) for cb in (qb.CB_POS_R, qb.CB_POS_W)]
    cbs += [fp.cb_descriptor(cb, ttnn.uint32, qb.POSC_BYTES, 1, both) for cb in (qb.CB_POSCR, qb.CB_POSCW)]
    eps_bits = qb._bits(eps)
    acc = fp.accessor_args
    xy = lambda c: coords[(c.x, c.y)]
    pairs = range(npairs)  # pair j: rpu lanes from lanes[j] (none for j >= users), query head j when j < heads
    q = lambda j: int(query and j < heads)
    lane_of = lambda j: (
        lanes[j] if j < users else (lanes[0] if users else 0)
    )  # key-less pairs: placeholder, never read (lane_count 0)
    count = lambda j: rpu if j < users else 0  # pair j runs lanes lane_of(j) .. + count(j) - 1, all of user user_of[j]
    base_of = lambda j: user_of[j] if j < users else (user_of[0] if users else 0)  # ring / cache user of pair j
    ring_args = lambda j: (
        [user_first[user_of[j]] if j < users else 0, pool] if ring_pos else []
    )  # RING_POS: reader args 14 / 15 = first tile row of this lane's user, users of the ring tensor
    kernels = [
        fp.reader_kernel(
            INDEX_TAIL["reader_norm"],
            norm_set,
            [
                eps_bits,
                *acc(projection),
                *acc(projection),
                *acc(block_start),
                *acc(index_q_norm),
                *acc(index_k_norm),
                *acc(ring),
                *acc(row_hit),
            ],
            [
                (
                    norm_cores[j],
                    [
                        projection.buffer_address(),
                        projection.buffer_address(),
                        block_start.buffer_address(),
                        index_q_norm.buffer_address(),
                        index_k_norm.buffer_address(),
                        ring.buffer_address(),
                        row_hit.buffer_address(),
                        rows,
                        index_q_first + qb.INDEX_TILES * j,
                        index_k_first,
                        lane_of(j),
                        count(j),
                        q(j),
                        base_of(j),
                        *ring_args(j),
                    ],
                )
                for j in pairs
            ],
            defines=ring_defines,
        ),
        fp.compute_kernel(
            qb.INDEX_TAIL["compute_norm"],
            norm_set,
            [],
            [(norm_cores[j], [count(j), q(j)]) for j in pairs],
            fp32_dest=True,
        ),
        fp.writer_kernel(
            INDEX_TAIL["writer_norm"],
            norm_set,
            [*acc(out), *acc(ring), *acc(compressed_cache), *acc(block_start), *acc(wr_hit)],
            [
                (
                    norm_cores[j],
                    [
                        out.buffer_address(),
                        ring.buffer_address(),
                        compressed_cache.buffer_address(),
                        block_start.buffer_address(),
                        wr_hit.buffer_address(),
                        rows,
                        lane_tile_rows,
                        *xy(rope_cores[j]),
                        lane_of(j),
                        count(j),
                        q(j),
                        base_of(j),
                        qb.INDEX_TILES * j,
                        *([pool] if ring_pos else []),
                    ],
                )
                for j in pairs
            ],
            defines=wr_defines,
        ),
        fp.reader_kernel(
            qb.INDEX_TAIL["reader_rope"],
            rope_set,
            [*acc(cos), *acc(sin), *acc(block_cos), *acc(block_sin)],
            [
                (
                    rope_cores[j],
                    [
                        cos.buffer_address(),
                        sin.buffer_address(),
                        block_cos.buffer_address(),
                        block_sin.buffer_address(),
                        rows,
                        *xy(norm_cores[j]),
                        lane_of(j),
                        count(j),
                        q(j),
                    ],
                )
                for j in pairs
            ],
        ),
        fp.compute_kernel(
            qb.INDEX_TAIL["compute_rope"],
            rope_set,
            [],
            [(rope_cores[j], [count(j), q(j)]) for j in pairs],
            fp32_dest=False,
        ),
        fp.writer_kernel(
            INDEX_TAIL["writer_rope"],
            rope_set,
            [*acc(out), *acc(compressed_cache), *acc(block_start), *acc(wr_hit)],
            [
                (
                    rope_cores[j],
                    [
                        out.buffer_address(),
                        compressed_cache.buffer_address(),
                        block_start.buffer_address(),
                        wr_hit.buffer_address(),
                        rows,
                        lane_tile_rows,
                        lane_of(j),
                        count(j),
                        q(j),
                        base_of(j),
                        qb.INDEX_TILES * j,
                    ],
                )
                for j in pairs
            ],
            defines=wr_defines,
        ),
    ]
    semaphores = [fp.semaphore_descriptor(i, both) for i in range(3)]
    io = qb._io(
        projection,
        block_start,
        row_hit,
        *([tile_ids] if paged else []),
        index_q_norm,
        index_k_norm,
        cos,
        sin,
        block_cos,
        block_sin,
        ring,
        compressed_cache,
        out,
    )
    parts = Parts(kernels, cbs, semaphores, io)
    return parts if build_only else parts.run()


MAIN_TAIL_LIVE = {
    "writer_norm": fp.kernel_source("qsa_q4", "main_tail_writer_norm_live.cpp"),
    "writer_rope": fp.kernel_source("qsa_q4", "main_tail_writer_rope_live.cpp"),
}
MAIN_TAIL_LIVE_KS = (
    {  # F-QSA (a): the query head writes the lane's q to its k virtual rows of the 544-wide sparse query
        "writer_norm": fp.kernel_source("qsa_q4", "main_tail_writer_norm_live_ks.cpp"),
        "writer_rope": fp.kernel_source("qsa_q4", "main_tail_writer_rope_live_ks.cpp"),
    }
)
CB_ROWBUF = 29  # scratch of the *_live_ks writers: the lane's gathered row pieces


def main_tail_live(
    qg_ws,
    k_ws,
    v_ws,
    q_norm,
    k_norm,
    cos,
    sin,
    query,
    *,
    live,
    kv_stage,
    eps: float = qb.EPS,
    qg_first=0,
    k_first=0,
    v_first=0,
    ks=None,
    q_cols: int | None = None,
    build_only: bool = False,
):
    """``qsa_block.main_tail`` (kv_stage form) into the PERSISTENT sparse-query buffer ``query`` [1, 32, rows, 512] bf16 ROW_MAJOR, which the caller zero-filled
    once: only the live lanes ``live = (lo, hi)`` of the 8 query heads are written, and only their non-zero bytes (the zero V half, the 24 absent heads
    and the dead lanes keep their zeros): the head's norm-core writer issues 192 instead of 512 NoC writes. Same cores, CBs, semaphores and
    handoffs as ``main_tail`` (the two writer kernels are the *_live copies with two more runtime args). Returns ``query``.
    ``ks`` (``ksplit.KSplit``, F-QSA a): ``query`` is [1, 32, ks.rows, ``q_cols``] (default 544; the raw fp8_e4m3 K-split pool: 576, ``kv_layout.KvLayout.q_cols``; q at byte 576 in both) and every live lane's q row is written to its ``ks.k`` virtual rows
    (*_live_ks writers: gather into scratch CB 29, one write per virtual row; same CB / semaphore protocol plus the scratch CB).
    ``build_only``: return the ``Parts`` of the launch instead of running it (``tails_fused``).
    """

    ttnn = qb.ttnn
    rows = fp.rows_of(qg_ws)
    if fp.rows_of(k_ws) != rows or fp.rows_of(v_ws) != rows:
        raise ValueError("main_tail takes qg, k and v as row tiles of the same rows")
    qb._window(qg_ws, qg_first, qb.QG_WIDTH, "qg")
    qb._window(k_ws, k_first, qb.HEAD_DIM, "k")
    qb._window(v_ws, v_first, qb.HEAD_DIM, "v")
    lo, hi = live
    want = (
        (1, qb.SPARSE_HEADS, ks.rows, q_cols or ksp.KV_WIDTH)
        if ks
        else (1, qb.SPARSE_HEADS, rows, q_cols or qb.KV_WIDTH)
    )
    if tuple(query.shape) != want or query.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"query must be ROW_MAJOR {list(want)}, got {tuple(query.shape)}")
    if ks and (ks.lanes != hi - lo or ks.k < 2):
        raise ValueError(f"K-split geometry {ks} does not match the live lanes {live}")
    for label, weight in (("q_norm", q_norm), ("k_norm", k_norm)):
        qb._expect(weight, (1, 1, 1, qb.HEAD_DIM), qb.BF16, ttnn.TILE_LAYOUT, label)
    for label, table in (("cos", cos), ("sin", sin)):
        qb._expect(table, (1, 1, rows, qb.ROPE_DIM), qb.BF16, ttnn.TILE_LAYOUT, label)
    mesh = qg_ws.device()
    q_norm_cores = [ttnn.CoreCoord(h, 0) for h in range(LOCAL_HEADS)]
    q_rope_cores = [ttnn.CoreCoord(h, 1) for h in range(LOCAL_HEADS)]
    k_norm_core, k_rope_core = ttnn.CoreCoord(LOCAL_HEADS, 0), ttnn.CoreCoord(LOCAL_HEADS, 1)
    staging_cores = kv_stage.cores
    staging_rows = max(c.y for c in staging_cores) - 1
    qb._require_grid(mesh, LOCAL_HEADS + 2, 2 + staging_rows, "main_tail lanes")
    every = [*q_norm_cores, *q_rope_cores, k_norm_core, k_rope_core, *staging_cores]
    coords = qb.noc_coords(mesh, every)
    xy = lambda c: coords[(c.x, c.y)]
    all_set = qb._rect(0, 0, LOCAL_HEADS + 1, 1 + staging_rows)
    staging_xy = [len(staging_cores)] + [v for c in staging_cores for v in xy(c)]
    cbs = [
        fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, all_set)
        for index, dtype, pages in qb._MAIN_TAIL_CBS
    ]
    cbs += kv_stage.cb_descriptors(all_set)
    cbs.append(
        qb.ttnn.CBDescriptor(
            total_size=qb.KV_TILES * qb.TILE_BF16,
            core_ranges=all_set,
            format_descriptors=[
                qb.ttnn.CBFormatDescriptor(buffer_index=cb, data_format=qb.BF16, page_size=qb.TILE_BF16)
                for cb in (qb.CB_STGC, qb.CB_STGW)
            ],
        )
    )
    cbs += [fp.cb_descriptor(cb, ttnn.uint32, qb.POS_PAGE, 1, all_set) for cb in (qb.CB_MT_POS_R, qb.CB_MT_POS_W)]
    cbs += [fp.cb_descriptor(cb, ttnn.uint32, qb.POSC_BYTES, 1, all_set) for cb in (qb.CB_MT_POSCR, qb.CB_MT_POSCW)]
    writers, extra = (MAIN_TAIL_LIVE_KS, [ks.k, ks.rows]) if ks else (MAIN_TAIL_LIVE, [])
    if ks:  # scratch of the *_ks writers: the gathered 384-byte (norm) / 128-byte (rope) row piece of every live lane
        cbs.append(fp.cb_descriptor(CB_ROWBUF, ttnn.uint32, -(-ks.lanes * 384 // 64) * 64, 1, all_set))
    eps_bits = qb._bits(eps)
    acc = fp.accessor_args
    norm_set, rope_set = qb._rect(0, 0, LOCAL_HEADS, 0), qb._rect(0, 1, LOCAL_HEADS, 1)
    q_norm_set, q_rope_set = qb._rect(0, 0, LOCAL_HEADS - 1, 0), qb._rect(0, 1, LOCAL_HEADS - 1, 1)
    k_norm_set, k_rope_set = qb._rect(LOCAL_HEADS, 0, LOCAL_HEADS, 0), qb._rect(LOCAL_HEADS, 1, LOCAL_HEADS, 1)
    staging_set = qb._core_rows(staging_cores)
    kernels = [
        fp.reader_kernel(
            qb.MAIN_TAIL["reader_norm"],
            q_norm_set,
            [eps_bits, *acc(qg_ws), *acc(q_norm)],
            [
                (c, [qg_ws.buffer_address(), q_norm.buffer_address(), qg_first + 2 * qb.HEAD_TILES * h])
                for h, c in enumerate(q_norm_cores)
            ],
        ),
        fp.reader_kernel(
            qb.MAIN_TAIL["reader_norm"],
            k_norm_set,
            [eps_bits, *acc(k_ws), *acc(k_norm)],
            [(k_norm_core, [k_ws.buffer_address(), k_norm.buffer_address(), k_first])],
        ),
        fp.compute_kernel(
            qb.MAIN_TAIL["compute_norm"], norm_set, [], [(c, []) for c in [*q_norm_cores, k_norm_core]], fp32_dest=True
        ),
        fp.writer_kernel(
            writers["writer_norm"],
            q_norm_set,
            [0, *acc(query)],
            [
                (c, [query.buffer_address(), rows, h, *xy(q_rope_cores[h]), 0, lo, hi, *extra])
                for h, c in enumerate(q_norm_cores)
            ],
        ),
        fp.writer_kernel(
            writers["writer_norm"],
            k_norm_set,
            [1, *acc(query)],
            [(k_norm_core, [query.buffer_address(), rows, 0, *xy(k_rope_core), *staging_xy])],
        ),
        fp.reader_kernel(
            qb.MAIN_TAIL["reader_rope"],
            rope_set,
            [*acc(cos), *acc(sin)],
            [(c, [cos.buffer_address(), sin.buffer_address()]) for c in [*q_rope_cores, k_rope_core]],
        ),
        fp.compute_kernel(
            qb.MAIN_TAIL["compute_rope"], rope_set, [], [(c, []) for c in [*q_rope_cores, k_rope_core]], fp32_dest=False
        ),
        fp.writer_kernel(
            writers["writer_rope"],
            q_rope_set,
            [0, *acc(query)],
            [(c, [query.buffer_address(), rows, h, 0, lo, hi, *extra]) for h, c in enumerate(q_rope_cores)],
        ),
        fp.writer_kernel(
            writers["writer_rope"],
            k_rope_set,
            [1, *acc(query)],
            [(k_rope_core, [query.buffer_address(), rows, 0, *staging_xy])],
        ),
    ]
    kernels += kv_stage.kernels({"acc": acc, "staging_set": staging_set, "xy": xy, "rows": rows})
    io = qb._io(
        qg_ws, k_ws, v_ws, q_norm, k_norm, cos, sin, *kv_stage.io, query
    )  # the query last: run_program returns it
    semaphores = [fp.semaphore_descriptor(i, all_set) for i in range(3)]
    parts = Parts(kernels, cbs, semaphores, io)
    return parts if build_only else parts.run()


def tails_fused(index_args, index_kw, main_args, main_kw, *, _mutant=None):
    """ONE program for ``index_tail4(*index_args, **index_kw)`` and ``main_tail_live(*main_args, **main_kw)`` (tail fusion): the two launches' kernels, CBs and semaphores
    in one descriptor. ``main_tail_live`` keeps core rows 0 .. ``main_tail_rows(lanes) - 1``, ``index_tail4`` runs on the rows below (``first_row``), so the two bodies have
    DISJOINT cores: CB indices and semaphore ids repeat across them but L1 is per core, every kernel sees only its own body's CBs / semaphores, and every cross-core NoC address
    (norm -> rope core, key -> staging cores) is a core of its own body. The two bodies read the projection and write disjoint buffers (ring / compressed cache / index query vs
    sparse query / KV rows), so the order of the two former programs does not matter. Returns ``(index query, main's query buffer)``; raises ValueError when the bodies would
    share a core (the grid is too small: ``tails_fit``).
    ``_mutant`` (sim ladder only; both skip the disjoint-cores check so the BUILD / RUN of a broken launch is exercised): ``"overlap"`` = the index body on row 0 (the rows of
    main_tail), ``"swap_resources"`` = the core ranges of the two bodies' CBs and semaphores exchanged (the kernels stay).
    """

    main = main_tail_live(*main_args, build_only=True, **main_kw)
    index = index_tail4(*index_args, first_row=0 if _mutant == "overlap" else main.top, build_only=True, **index_kw)
    if _mutant == "swap_resources":
        a, b = (
            qb.ttnn.CoreRangeSet(list(x.cbs[0].core_ranges.ranges())) for x in (main, index)
        )  # copies: the items alias their ranges
        for item in (*main.cbs, *main.semaphores):
            item.core_ranges = b
        for item in (*index.cbs, *index.semaphores):
            item.core_ranges = a
    elif _mutant is None and main.cores() & index.cores():
        raise ValueError(f"index_tail4 and main_tail_live share cores: {sorted(main.cores() & index.cores())[:4]} ...")
    elif _mutant not in (None, "overlap"):
        raise ValueError(f"unknown tail-fusion mutant {_mutant!r}")
    merged = Parts(
        [*main.kernels, *index.kernels],
        [*main.cbs, *index.cbs],
        [*main.semaphores, *index.semaphores],
        qb._io(
            *main.io[:-1], *index.io[:-1], main.io[-1], index.io[-1]
        ),  # the index query last: run_program returns it
    )
    return merged.run(), main.io[-1]
