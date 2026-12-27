# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_rows_scan``: the MTP verify rows' GDN body as one program per layer.

The program is ``gdn_step``'s serial fp32 recurrence in a row loop over the k + 1 verify rows, with the same LLK calls,
rounding points and DST accumulation order, so it is bitwise ``rows`` sequential ``gdn_step`` calls. Besides the gated
tile it writes the prefix states ``prefix[a]`` (the state after ``a + 1`` rows, ``[rows, 12, 128, 128]`` fp32), so the
commit copies slot ``accepted`` into ``state.recurrent`` (``pick``) and ``forward_rows`` returns ``final_state=None``.
Admission is fixed when the rows state is allocated (``attach``).
"""

from __future__ import annotations

import os

import torch

import ttnn

from ...contracts import TP_SIZE
from .. import program as fp
from .. import gdn_rows_wrap as wrap
from .. import gdn_step
from .. import gdn_in, gr_read, started
from ..gdn_step import (
    A_COLUMN,
    B_COLUMN,
    HEAD_DIM,
    HEADS,
    PROJECTION_WIDTH,
    QK_WIDTH,
    QKV_WIDTH,
    STATE_TILES,
    VALUE_WIDTH,
)
from ..registry import COMPONENT, FusedKernel, enabled, register

NAME = "gdn_rows_scan"
READER = fp.kernel_source(NAME, "reader.cpp")
WRITER = fp.kernel_source(NAME, "writer.cpp")
COMPUTE = fp.kernel_source(NAME, "compute.cpp")
PICK = fp.kernel_source(NAME, "pick.cpp")
# the lanes form (one (value head, lane) item per core, the whole head per core, compute.cpp shared)
READER_LANES = fp.kernel_source(NAME, "reader_lanes.cpp")
WRITER_LANES = fp.kernel_source(NAME, "writer_lanes.cpp")
PICK_LANES = fp.kernel_source(NAME, "pick_lanes.cpp")

TILE = fp.TILE  # the verify tile: 32 rows
HT = HEAD_DIM // TILE  # 4 column tiles per head
HISTORY_ROWS = 3  # the FIR history rows before row 0
# State column blocks per value head: 1 = one head per core (12 items), 4 = one 32-column block per core (48 items,
# the faster form on device); ``run(..., split=1)`` gives the 12-item form.
SPLIT = 4
# The most verify rows the fold admits (k + 1; the prefix states are rows x 786 KB per layer per device).
MAX_ROWS = 8
# The lanes form: B lanes x R rows (R = k + 1 <= MAX_ROWS) lane-major in one tile (B * R <= 32), one (value head,
# lane) item per core; prefix slot u * R + j is lane u after j + 1 rows.
MAX_LANES = 8
# The layer's verify segment with the fold on and its defaults: gdn_in_rows (gather, projection, qkv landing), this
# program with the out-projection, the reduce-scatter; the commit: the pick with the history advance.
PROGRAMS_PER_LAYER = 3
COMMIT_PROGRAMS_PER_LAYER = 1

BF16, FP32 = ttnn.bfloat16, ttnn.float32

# The out-projection inside the scan program (QWEN38_GDN_SCAN_OUT, default 1 at TP=4): 8 x OUT_WORKERS_PER_BANK cores next to
# the DRAM banks (not the scan's) stream their columns of the [1536, 2560] BF8 weight from program start and run gdn_in's
# fp32-dest matmul over the whole K once every scan item has written its gated columns: the DRAM-sharded linear's
# arithmetic (one fp32 K sum, one bf16 rounding per output), so the partial is that linear's bits.
OUT_ENV = "QWEN38_GDN_SCAN_OUT"
OUT_WRITER = fp.kernel_source(NAME, "out_writer.cpp")
OUT_WORKERS_PER_BANK = 5
OUT_BANK_TILES = 10  # decode_matmul's two-reader layout of the 1536 x 2560 weight: 320 columns per bank
OUT_NC, OUT_KB, OUT_DEPTH = 2, 8, 4
OUT_K_TILES = VALUE_WIDTH // TILE
OUT_TILES = 2560 // TILE
CB_OUT_IN0, CB_OUT_W, CB_OUT_OUT = 0, 1, 16  # on the out-projection workers, which run none of the scan's kernels


# The out-projection workers' weight stream starts this many us after their kernels (0: at once): it is off the
# critical path and, issued at program start, queues ahead of the scan readers' first conv inputs.
OUT_DELAY_ENV, OUT_DELAY_US = "QWEN38_GDN_SCAN_OUT_DELAY_US", 12
# 1 (default): the out-projection workers zero their in0 tiles while the scan runs and read only rows 0..R-1 of each
# gated tile (rows >= R are exact zeros); 0: whole tiles after the last gated write.
OUT_ROWS_ENV = "QWEN38_GDN_SCAN_OUT_ROWS"
# 1 (default): with the rows form and the row reduce-scatter on the valid rows, the out-projection workers also write
# row_ccl's packed partial, which the reduce-scatter then reads one run per slice (as the MoE half's); 0: it packs the
# L1 partial's rows itself.
OUT_PACKED_ENV = "QWEN38_GDN_SCAN_OUT_PACKED"
# 1 (default; TP=4 only): the commit-free form. The scan reads its state from prefix slot `accepted` of the previous pass and its FIR
# history from that slot's candidate history, which the previous scan wrote for every slot; the commit runs no program.
# The 1-row state is seeded into slot `accepted` when verify mode starts (``seed``) and materialized from it when it
# ends (``materialize``).
COMMIT_FREE_ENV = "QWEN38_GDN_COMMIT_FREE"
CB_SCRATCH = 32  # the commit-free reader's accept-count and candidate-row staging


def commit_free_on(environ=os.environ) -> bool:
    return environ.get(COMMIT_FREE_ENV, "1") == "1" and SPLIT == 4 and TP_SIZE == 4


def out_proj_on(environ=os.environ) -> bool:
    return environ.get(OUT_ENV, "1" if TP_SIZE == 4 else "0") != "0"


def out_delay_cycles(environ=os.environ) -> int:
    return int(float(environ.get(OUT_DELAY_ENV, "") or OUT_DELAY_US) * 1350)


def out_rows(rows: int, environ=os.environ) -> int:
    return rows if environ.get(OUT_ROWS_ENV, "1") != "0" else 0


def _out_workers(mesh, avoid, fewer: bool = False) -> list[tuple[tuple[int, int], int, int]]:
    """(core, bank, index) for OUT_WORKERS_PER_BANK cores nearest each bank's optimal worker, none in ``avoid``. Where
    the grid has too few cores left: an error, or with ``fewer`` the cores it has, spread evenly over the banks."""

    grid = mesh.compute_with_storage_grid_size()
    cores = [(x, y) for y in range(int(grid.y)) for x in range(int(grid.x))]
    assignment = mesh.get_optimal_dram_bank_to_logical_worker_assignment(
        ttnn.NOC.RISCV_0_default, ttnn.MeshCoordinate(0, 0)
    )
    used = set(avoid)
    banks, free = int(mesh.dram_grid_size().x), sum(c not in used for c in cores)
    if free < banks * (1 if fewer else OUT_WORKERS_PER_BANK):
        raise RuntimeError(f"{NAME}: {free} cores left for the out-projection of {banks} banks")
    workers = []
    for bank in range(banks):
        count = min(OUT_WORKERS_PER_BANK, free // banks + (bank < free % banks))
        origin = (int(assignment[bank].x), int(assignment[bank].y))
        near = sorted(
            (c for c in cores if c not in used),
            key=lambda c: (abs(c[0] - origin[0]) + abs(c[1] - origin[1]), abs(c[1] - origin[1])),
        )
        for index, core in enumerate(near[:count]):
            used.add(core)
            workers.append((core, bank, index))
    return workers


# Circular buffers of the scan program (index, dtype, pages), the indices shared with the three kernels; the state
# hand-off CB_SNEWC (30) / CB_OUTS (25) is one allocation under two indices (the compute reads the next row's state
# back, the writer drains it), at twice the item's state tiles so a row's pack overlaps the previous state's drain.
CB_STATE, CB_SNEW, CB_OUTS, CB_SNEWC, CB_OROWS, CB_OBF = 7, 24, 25, 30, 29, 31
# fp32 CBs consumed only by copy_tile (exact unpack to DST); matmul, reduce and broadcast operands stay Default
FP32_COPY_CBS = (5, 7, 21, 22, 30)


def dims_defines() -> list[tuple[str, str]]:
    """The kernels' per-device dimensions as compile-time defines, from the TP size (TP=4: 12 value heads, K / V / Z / A / B
    tile offsets 16 / 32 / 80 / 128 / 129; TP=8: 6 heads, 8 / 16 / 40 / 64 / 65)."""

    return [
        ("SCAN_HEADS", str(HEADS)),
        ("SCAN_K_TILE0", str(QK_WIDTH // TILE)),
        ("SCAN_V_TILE0", str(2 * QK_WIDTH // TILE)),
        ("SCAN_Z_TILE0", str(QKV_WIDTH // TILE)),
        ("SCAN_A_TILE", str(A_COLUMN // TILE)),
        ("SCAN_B_TILE", str(B_COLUMN // TILE)),
    ]


def cb_table(rows: int, vbt: int, share_qk: bool = False) -> tuple[tuple[int, object, int], ...]:
    """The plain CBs of the scan program for ``rows`` real rows and ``vbt`` state column tiles per item; ``share_qk``:
    the item convolves at most one q/k tile and the writer assembles the key head's eight in cb_qkv."""

    nt = (1 if share_qk else 2 * HT) + vbt  # conv tiles per item: own q/k (or all eight), the item's v tiles
    st = HT * vbt  # state tiles per item
    return (
        (0, BF16, nt),  # P: the projection's q|k|v tiles (conv slot 3)
        (1, BF16, 3 * nt),  # S: the three shifted slots per tile
        (2, BF16, 4 * nt),  # T: the four taps per tile
        (3, BF16, vbt),  # Z: the item's columns
        (4, BF16, 2),  # AB: the a and b tiles (every row's gate scalars; the gates take all rows in one pass)
        (5, FP32, 2),  # DTNA
        (6, BF16, HT),  # W
        (7, FP32, st),  # STATE (S at pass start)
        (8, BF16, rows),  # MASK: one-hot row masks
        (9, FP32, 2),  # SCALER
        (10, BF16, 4),  # CONVSUM
        (11, BF16, 2 * HT),  # QKV: the key head's q and k tiles after conv + SiLU
        (12, BF16, HT),  # SQ / NRMW
        (13, FP32, 2),  # GALL: beta_all / decay_all (each row's (row, head) element read as an fp32 scalar)
        (14, BF16, HT),  # UNIT / NRM
        (15, FP32, HT),  # QROW
        (16, FP32, HT),  # KROW
        (17, FP32, HT),  # KCOL
        (18, BF16, 1),  # QKOWN: the item's own q/k tile (compute -> writer, share_qk)
        (19, BF16, vbt),  # V: the item's v tiles after conv + SiLU
        (20, FP32, st),  # SDEC
        (21, FP32, st),  # SDECC
        (22, FP32, HT),  # VREAD / SIG
        (23, FP32, HT),  # DELTAB / SQO
        (24, FP32, st),  # SNEW (the o matmul's operand)
        (26, BF16, vbt),  # OUTG: the item's gated columns
        (27, FP32, 1),  # RS
        (29, BF16, HT),  # OROWS: the assembled o rows (writer -> compute)
        (31, BF16, 2 * vbt),  # OBF: each row's o tiles (compute -> writer)
    )


def _release(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _items(split: int) -> list[tuple[int, int]]:
    return [(head, vb) for head in range(HEADS) for vb in range(split)]


def run(
    projected,
    history,
    taps,
    constants,
    norm,
    recurrent,
    prefix,
    out,
    *,
    split: int | None = None,
    out_weight=None,
    partial=None,
    packed=None,
    accepted=None,
    cand=None,
):
    """The scan program on explicit tensors (local shapes). With ``out_weight`` (the 2-reader DRAM-sharded [1536, 2560]
    BF8 out-projection) and ``partial`` ([1,1,32,2560] bf16 interleaved) the program also writes ``out @ out_weight``
    into ``partial`` (the out-projection workers); with ``packed`` (``row_ccl.packed_partial``, rows form only) also its
    valid rows as the row reduce-scatter's packed rows. With ``accepted`` and ``cand`` ([rows, 1, 32, 2560] bf16, the
    commit-free form) the state and history are read from slot ``accepted`` of ``prefix`` and ``cand`` and every slot of
    ``cand`` is rewritten.

    ``projected`` [1,1,32,4160] bf16 TILE (rows past the real ones finite); ``history`` [1,1,32,2560] bf16 (rows 0..2
    valid); ``taps`` 4 x [1,1,1,2560] bf16; ``constants`` from ``gdn_step.constant_tiles``; ``norm`` [1,1,1,128] bf16;
    ``recurrent`` [1,12,128,128] fp32 (read only); ``prefix`` [rows,12,128,128] fp32 (slot a = the state after a + 1
    rows); ``out`` [1,1,32,1536] bf16 (rows >= rows exact zeros). ``split`` overrides ``SPLIT``."""

    rows = int(prefix.shape[0])
    split = SPLIT if split is None else int(split)
    if split not in (1, 4):
        raise ValueError(f"{NAME} split is 1 (one head per core) or 4 (one column block per core), got {split}")
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"{NAME} admits 1..{MAX_ROWS} rows, got {rows}")
    if not fp.is_row_tile(projected) or fp.tile_width_of(projected) != PROJECTION_WIDTH:
        raise ValueError(f"{NAME} projection must be one row tile of width {PROJECTION_WIDTH}, got {projected.shape}")
    if tuple(recurrent.shape) != (1, HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(f"{NAME} state must be [1, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}")
    if tuple(prefix.shape) != (rows, HEADS, HEAD_DIM, HEAD_DIM) or prefix.dtype != FP32:
        raise ValueError(
            f"{NAME} prefix states must be [rows, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {prefix.shape}"
        )
    if tuple(history.shape) != (1, 1, TILE, QKV_WIDTH) or history.dtype != BF16:
        raise ValueError(f"{NAME} history must be [1, 1, {TILE}, {QKV_WIDTH}] bf16, got {history.shape}")
    if len(taps) != 4:
        raise ValueError(f"{NAME} takes four conv taps")
    mesh = projected.device()
    vbt = HT // split
    items = _items(split)
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)
    if len(work) != len(items):
        raise RuntimeError(f"{NAME} places one item per core; {len(items)} items got {len(work)} cores")

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    # The column-block form: the four cores of a head exchange their o-row tiles through L1, so each item's writer
    # takes its three peers' NoC coordinates (read from the mesh: the logical -> NoC map is not linear).
    peers_of = {}
    if split > 1:
        noc = gr_read.noc_map(mesh)
        core_of = {item: w.core for item, w in zip(items, work)}
        for head, vb in items:
            peers_of[(head, vb)] = [
                value
                for other in range(split)
                if other != vb
                for value in noc[(core_of[(head, other)].x, core_of[(head, other)].y)]
            ]

    # the q/k exchange: each of the key head's eight q/k tiles is convolved once (gdn_step.own_qk_tile) and sent to
    # the key head's other eleven items (TP=4; at TP=8 every item convolves all eight)
    share_qk = split > 1 and TP_SIZE == 4
    group_of = {}
    if share_qk:
        group = HEADS // gdn_step.QK_HEADS
        for head, vb in items:
            group_of[(head, vb)] = [
                value
                for other_head in range(head // group * group, head // group * group + group)
                for other in range(split)
                if (other_head, other) != (head, vb)
                for value in noc[(core_of[(other_head, other)].x, core_of[(other_head, other)].y)]
            ]

    def own(head, vb):
        return gdn_step.own_qk_tile(head, vb, split)

    def reader_args(w):
        return [value for head, vb in items[w.start : w.start + w.count] for value in (head, vb, own(head, vb))]

    def writer_args(w):
        return [
            value
            for item in items[w.start : w.start + w.count]
            for value in (*item, own(*item), *peers_of.get(item, ()), *group_of.get(item, ()))
        ]

    def compute_args(w):
        return [value for head, vb in items[w.start : w.start + w.count] for value in (vb, own(head, vb), head, 0)]

    deferred = cand is not None
    if deferred:
        if not share_qk or any(w.count != 1 for w in work):
            raise ValueError(f"{NAME} commit-free form needs one item per core and one item per conv tile (split 4)")
        if tuple(cand.shape) != (rows, 1, TILE, QKV_WIDTH) or cand.dtype != BF16:
            raise ValueError(
                f"{NAME} candidate histories must be [{rows}, 1, {TILE}, {QKV_WIDTH}] bf16, got {cand.shape}"
            )
    state_source, history_source = (prefix, cand) if deferred else (recurrent, history)
    reader_cta = [rows, vbt, int(share_qk)]
    for tensor in (projected, history_source, *taps, constants, norm, state_source):
        reader_cta.extend(fp.accessor_args(tensor))
    if deferred:
        reader_cta.extend(fp.accessor_args(accepted))
    reader_addrs = [
        projected.buffer_address(),
        history_source.buffer_address(),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        state_source.buffer_address(),
    ]
    reader_tail = [accepted.buffer_address()] if deferred else []
    writer_cta = [rows, vbt, int(share_qk), *fp.accessor_args(prefix), *fp.accessor_args(out)]
    # the peers-started handshake (kernels/started.h): one key per program and core set, 11 raisers per waiter
    started_addr, calls_addr = (
        started.started_globals(mesh, ("gdn_rows_scan", tuple((w.core.x, w.core.y) for w in work)), cores)
        if share_qk
        else (0, 0)
    )
    writer_addrs = [prefix.buffer_address(), out.buffer_address(), started_addr, calls_addr]
    defines = [("INP_FLOAT32", "1"), *dims_defines()]
    writer_defines = list(defines)
    out_kernels, out_cbs = [], []
    if out_weight is not None:
        if len(work) != len(items) or any(w.count != 1 for w in work):
            raise RuntimeError(f"{NAME} out-projection counts one raise per scan core: one item per core")
        workers = _out_workers(mesh, [(w.core.x, w.core.y) for w in work])
        w_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c, _, _ in workers])
        count_addr, count_calls = started.started_globals(
            mesh, ("gdn_rows_scan_out", tuple(c for c, _, _ in workers)), w_set
        )
        noc = gr_read.noc_map(mesh)
        post = [count_addr, len(workers), *(v for c, _, _ in workers for v in noc[c])]
        writer_addrs += post
        writer_defines.append(("SCAN_OUT_POST", "1"))
        per = OUT_BANK_TILES // OUT_WORKERS_PER_BANK
        chunks = per // OUT_NC
        bf8 = fp.TILE_BYTES[ttnn.bfloat8_b]
        out_cbs = [
            fp.cb_descriptor(CB_OUT_IN0, BF16, fp.TILE_BYTES[BF16], OUT_K_TILES, w_set),
            fp.cb_descriptor(CB_OUT_W, ttnn.bfloat8_b, bf8, OUT_K_TILES * per, w_set),
            fp.cb_descriptor(CB_OUT_OUT, BF16, fp.TILE_BYTES[BF16], 2 * OUT_NC, w_set),
        ]
        reader_ct = [CB_OUT_W, OUT_K_TILES, OUT_KB, chunks, OUT_NC, OUT_BANK_TILES, bf8, 1, gdn_in.NONE, gdn_in.NONE]
        row_form = out_rows(rows)
        if packed is not None and not row_form:
            raise ValueError(f"{NAME} writes the packed rows only in the rows form ({OUT_ROWS_ENV}=1)")
        writer_ct = [CB_OUT_IN0, CB_OUT_OUT, OUT_K_TILES, OUT_KB, chunks, OUT_NC, OUT_TILES, row_form]
        writer_ct += [int(packed is not None), *fp.accessor_args(out), *fp.accessor_args(partial)]
        writer_ct += fp.accessor_args(partial if packed is None else packed)
        delay = out_delay_cycles()
        out_kernels = [
            fp.reader_kernel(
                gdn_in.MM_READER,
                w_set,
                reader_ct,
                [(ttnn.CoreCoord(*c), [out_weight.buffer_address(), b, i * per, 0, 0]) for c, b, i in workers],
                defines=[("GDN_W_START_DELAY", str(delay))] if delay > 0 else (),
                named={"start_semaphore": gdn_in.NONE, "blocked": 0, "depth": OUT_DEPTH},
            ),
            fp.compute_kernel(
                gdn_in.MM_COMPUTE,
                w_set,
                [CB_OUT_IN0, CB_OUT_W, CB_OUT_OUT, OUT_K_TILES, OUT_KB, chunks, OUT_NC, 1],
                fidelity=ttnn.MathFidelity.HiFi2,
                fp32_dest=True,
            ),
            fp.writer_kernel(
                OUT_WRITER,
                w_set,
                writer_ct,
                [
                    (
                        ttnn.CoreCoord(*c),
                        [
                            out.buffer_address(),
                            partial.buffer_address(),
                            b * OUT_BANK_TILES + i * per,
                            count_addr,
                            count_calls,
                            len(work),
                            (partial if packed is None else packed).buffer_address(),
                        ],
                    )
                    for c, b, i in workers
                ],
            ),
        ]
    cbs = [
        fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores)
        for index, dtype, pages in cb_table(rows, vbt, share_qk)
    ]
    cbs.append(
        ttnn.CBDescriptor(
            total_size=2 * HT * vbt * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEWC, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )
    if deferred:
        cbs.append(fp.cb_descriptor(CB_SCRATCH, BF16, 512, 1, cores))
    reader = fp.reader_kernel(
        READER,
        cores,
        reader_cta,
        [(w.core, [*reader_addrs, w.count, *reader_args(w), *reader_tail]) for w in work],
        defines=defines + ([("SCAN_DEFERRED", "1")] if deferred else []),
    )
    writer = fp.writer_kernel(
        WRITER,
        cores,
        writer_cta,
        [(w.core, [*writer_addrs, w.count, *writer_args(w)]) for w in work],
        defines=writer_defines,
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [rows, vbt, int(share_qk)],
        [(w.core, [w.count, *compute_args(w)]) for w in work],
        defines=defines,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    io = [projected, history, *taps, constants, norm, recurrent, prefix, out]
    # the gated tile head-sharded on dim 3 as the wrap stamps it, the prefix states on the heads (dim 1) as the
    # recurrent state is
    outputs = [(out, 3), (prefix, 1)]
    if deferred:
        io = [accepted, *io, cand]
        outputs.append((cand, 3))
    if out_weight is not None:
        io = [out_weight, *io, partial] + ([] if packed is None else [packed])
        outputs.append((partial, None))  # a local partial sum of the replicated hidden row
    meta = fp.program_meta(
        NAME,
        "verify_rows",
        outputs=tuple(outputs),
    )
    # semaphore 0: the o-rows exchange, 1: the q/k exchange
    descriptor = fp.program_descriptor(
        [reader, writer, compute, *out_kernels],
        cbs + out_cbs,
        semaphores=[fp.semaphore_descriptor(0, cores), fp.semaphore_descriptor(1, cores)],
    )
    fp.run_program(io, descriptor, meta=meta)
    return out


def run_pick(accepted, prefix, recurrent, history=None, qkv=None, *, cand=None, reverse: bool = False):
    """The commit under the fold: ``recurrent[...] = prefix[accepted]`` for the pass's fp32 ``[1,1,1,1]`` device accept
    count (``0 <= accepted < rows``; the kernel clamps), one data-movement program on 48 cores. With ``history`` and
    ``qkv`` ([1,1,32,2560] bf16 tiles) it also advances the FIR history in place by ``accepted + 1`` rows, as the
    chain's window concat and 0/1 selection matmul do. With ``cand`` (the commit-free form's candidate histories) the
    history is slot ``accepted``'s candidate; ``reverse`` copies the other way (state and history into the slot)."""

    rows = int(prefix.shape[0])
    if tuple(accepted.shape) != (1, 1, 1, 1) or accepted.dtype != FP32:
        raise ValueError(f"{NAME} pick needs the fp32 [1, 1, 1, 1] accept count, got {accepted.shape} {accepted.dtype}")
    if tuple(prefix.shape) != (rows, HEADS, HEAD_DIM, HEAD_DIM) or prefix.dtype != FP32:
        raise ValueError(
            f"{NAME} prefix states must be [rows, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {prefix.shape}"
        )
    if tuple(recurrent.shape) != (1, HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(f"{NAME} state must be [1, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}")
    mesh = prefix.device()
    items = [(head, col) for head in range(HEADS) for col in range(HT)]
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    cta = [rows, *fp.accessor_args(accepted), *fp.accessor_args(prefix), *fp.accessor_args(recurrent)]
    addrs = [accepted.buffer_address(), prefix.buffer_address(), recurrent.buffer_address()]
    cbs = [
        fp.cb_descriptor(0, FP32, fp.TILE_BYTES[FP32], 1, cores),
        fp.cb_descriptor(1, FP32, fp.TILE_BYTES[FP32], HT, cores),
    ]
    tail = {w.core: [] for w in work}
    defines = []
    io = [accepted, prefix]
    outputs = [(recurrent, 1)]  # the state slot written in place: head-sharded on dim 1, as allocated
    if cand is not None:
        if history is None or tuple(cand.shape) != (rows, 1, TILE, QKV_WIDTH) or cand.dtype != BF16:
            raise ValueError(f"{NAME} pick from candidates needs the history and [{rows}, 1, {TILE}, {QKV_WIDTH}] bf16")
        cta += [*fp.accessor_args(history), *fp.accessor_args(cand)]
        defines.append(("PICK_CAND", "1"))
        cbs.append(fp.cb_descriptor(2, BF16, fp.TILE_BYTES[BF16], 1, cores))
        tiles = {w.core: [] for w in work}
        for tile in range(QKV_WIDTH // TILE):
            tiles[work[tile % len(work)].core].append(tile)
        for w in work:
            tail[w.core] = [history.buffer_address(), cand.buffer_address(), len(tiles[w.core]), *tiles[w.core]]
    if reverse:
        defines.append(("PICK_REVERSE", "1"))
    if history is not None and cand is None:
        for tensor in (history, qkv):
            if tuple(tensor.shape) != (1, 1, TILE, QKV_WIDTH) or tensor.dtype != BF16 or tensor.is_sharded():
                raise ValueError(f"{NAME} pick history / qkv must be [1, 1, {TILE}, {QKV_WIDTH}] bf16 interleaved")
        if rows > 8:
            raise ValueError(f"{NAME} pick advances the history for at most 8 rows, got {rows}")
        cta += [*fp.accessor_args(history), *fp.accessor_args(qkv)]
        defines.append(("PICK_HISTORY", "1"))
        cbs.append(fp.cb_descriptor(2, BF16, fp.TILE_BYTES[BF16], 2, cores))
        tiles = {w.core: [] for w in work}
        for tile in range(QKV_WIDTH // TILE):
            tiles[work[tile % len(work)].core].append(tile)
        for w in work:
            tail[w.core] = [history.buffer_address(), qkv.buffer_address(), len(tiles[w.core]), *tiles[w.core]]
        io.append(qkv)
        outputs.append((history, 3))
    kernel = fp.reader_kernel(
        PICK,
        cores,
        cta,
        [(w.core, [*addrs, w.count, *pairs(w), *tail[w.core]]) for w in work],
        defines=dims_defines() + defines,
    )
    if cand is not None:
        outputs = [(prefix, 1), (cand, 3)] if reverse else [(recurrent, 1), (history, 3)]
        io = [accepted, recurrent, history, prefix, cand] if reverse else [accepted, prefix, cand, history, recurrent]
    else:
        io += [history, recurrent] if history is not None else [recurrent]
    meta = fp.program_meta(
        NAME,
        "commit_pick",
        outputs=tuple(outputs),
    )
    fp.run_program(io, fp.program_descriptor([kernel], cbs), meta=meta)
    return recurrent


# ------------------------------------------------------------------------------------------ the lanes form


def lanes_admitted(lanes: int, rows: int) -> bool:
    """Whether ``lanes`` x ``rows`` fits the lanes form: 1..MAX_LANES lanes of 1..MAX_ROWS rows in one tile."""

    return 1 <= lanes <= MAX_LANES and 1 <= rows <= MAX_ROWS and lanes * rows <= TILE


def lanes_prefix_shape(lanes: int, rows: int) -> tuple[int, int, int, int]:
    return (lanes * rows, HEADS, HEAD_DIM, HEAD_DIM)


def prefix_states_bytes(rows: int, layers: int = 1) -> int:
    """The prefix states' bytes per device for ``rows`` slots (the lanes form: rows = B * R) over ``layers`` GDN
    layers: rows x 12 x 16 tile pages of 4 KiB per layer (786,432 B per slot)."""

    return layers * rows * HEADS * STATE_TILES * fp.TILE_BYTES[FP32]


def _lane_items(lanes: int) -> list[tuple[int, int]]:
    return [(head, lane) for lane in range(lanes) for head in range(HEADS)]


def run_lanes(projected, history, taps, constants, norm, recurrent, prefix, out, *, lanes: int, rows: int):
    """The scan program's lanes form on explicit tensors (local shapes); one (value head, lane) item per core.

    ``projected`` [1,1,32,4160] bf16 TILE is lane-major (tile row u * rows + j = lane u's row j; every row finite);
    ``history`` [1,lanes,32,2560] bf16 (rows 0..2 of every lane valid, the rest finite); ``recurrent``
    [lanes,12,128,128] fp32 (read only); ``prefix`` [lanes*rows,12,128,128] fp32 (slot u*rows + j = lane u's state
    after j + 1 rows); ``out`` [1,1,32,1536] bf16 (rows >= lanes*rows exact zeros). Other arguments as ``run``."""

    lanes, rows = int(lanes), int(rows)
    if not lanes_admitted(lanes, rows):
        raise ValueError(
            f"{NAME} lanes form admits 1..{MAX_LANES} lanes x 1..{MAX_ROWS} rows within one tile, got {lanes} x {rows}"
        )
    if not fp.is_row_tile(projected) or fp.tile_width_of(projected) != PROJECTION_WIDTH:
        raise ValueError(f"{NAME} projection must be one row tile of width {PROJECTION_WIDTH}, got {projected.shape}")
    if tuple(recurrent.shape) != (lanes, HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(
            f"{NAME} lanes state must be [{lanes}, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}"
        )
    if tuple(prefix.shape) != lanes_prefix_shape(lanes, rows) or prefix.dtype != FP32:
        raise ValueError(
            f"{NAME} lanes prefix states must be {lanes_prefix_shape(lanes, rows)} fp32, got {prefix.shape} {prefix.dtype}"
        )
    if tuple(history.shape) != (1, lanes, TILE, QKV_WIDTH) or history.dtype != BF16:
        raise ValueError(f"{NAME} lanes history must be [1, {lanes}, {TILE}, {QKV_WIDTH}] bf16, got {history.shape}")
    if len(taps) != 4:
        raise ValueError(f"{NAME} takes four conv taps")
    mesh = projected.device()
    vbt = HT  # the whole head per core
    items = _lane_items(lanes)
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)
    if len(work) != len(items):
        raise RuntimeError(f"{NAME} lanes form places one item per core; {len(items)} items got {len(work)} cores")

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    reader_cta = [rows, vbt, lanes]
    for tensor in (projected, history, *taps, constants, norm, recurrent):
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [
        projected.buffer_address(),
        history.buffer_address(),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
    ]
    writer_cta = [rows, vbt, lanes, *fp.accessor_args(prefix), *fp.accessor_args(out)]
    writer_addrs = [prefix.buffer_address(), out.buffer_address()]
    defines = [("INP_FLOAT32", "1"), *dims_defines()]
    cbs = [
        fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores)
        for index, dtype, pages in cb_table(rows, vbt)
    ]
    cbs.append(
        ttnn.CBDescriptor(
            total_size=2 * HT * vbt * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEWC, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )
    reader = fp.reader_kernel(
        READER_LANES, cores, reader_cta, [(w.core, [*reader_addrs, w.count, *pairs(w)]) for w in work], defines=defines
    )
    writer = fp.writer_kernel(
        WRITER_LANES, cores, writer_cta, [(w.core, [*writer_addrs, w.count, *pairs(w)]) for w in work], defines=defines
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [rows, vbt, 0],
        [
            (
                w.core,
                [w.count, *[v for head, lane in items[w.start : w.start + w.count] for v in (0, 8, head, lane * rows)]],
            )
            for w in work
        ],
        defines=defines,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    io = [projected, history, *taps, constants, norm, recurrent, prefix, out]
    meta = fp.program_meta(
        NAME,
        "verify_rows_lanes",
        outputs=((out, 3), (prefix, 1)),
    )
    descriptor = fp.program_descriptor([reader, writer, compute], cbs)
    fp.run_program(io, descriptor, meta=meta)
    return out


def run_pick_lanes(counts, prefix, recurrent, *, lanes: int, rows: int):
    """The lanes commit: ``recurrent[u] = prefix[u * rows + c_u - 1]`` for every lane with ``c_u >= 1``.

    ``c_u == 0`` keeps the lane's state. ``counts`` is the pass's fp32 TILE ``[1, lanes, 1, 1]`` committed-rows tensor,
    read on device (the kernel clamps to ``rows``)."""

    lanes, rows = int(lanes), int(rows)
    if not lanes_admitted(lanes, rows):
        raise ValueError(
            f"{NAME} lanes pick admits 1..{MAX_LANES} lanes x 1..{MAX_ROWS} rows within one tile, got {lanes} x {rows}"
        )
    if tuple(counts.shape) != (1, lanes, 1, 1) or counts.dtype != FP32 or counts.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"{NAME} lanes pick needs the fp32 TILE [1, {lanes}, 1, 1] committed counts, got {counts.shape} {counts.dtype}"
        )
    if tuple(prefix.shape) != lanes_prefix_shape(lanes, rows) or prefix.dtype != FP32:
        raise ValueError(
            f"{NAME} lanes prefix states must be {lanes_prefix_shape(lanes, rows)} fp32, got {prefix.shape}"
        )
    if tuple(recurrent.shape) != (lanes, HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(
            f"{NAME} lanes state must be [{lanes}, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}"
        )
    mesh = prefix.device()
    items = [(lane, head, col) for lane in range(lanes) for head in range(HEADS) for col in range(HT)]
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)

    def triples(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    cta = [rows, lanes, *fp.accessor_args(counts), *fp.accessor_args(prefix), *fp.accessor_args(recurrent)]
    addrs = [counts.buffer_address(), prefix.buffer_address(), recurrent.buffer_address()]
    cbs = [
        fp.cb_descriptor(0, FP32, fp.TILE_BYTES[FP32], lanes, cores),
        fp.cb_descriptor(1, FP32, fp.TILE_BYTES[FP32], HT, cores),
    ]
    kernel = fp.reader_kernel(
        PICK_LANES, cores, cta, [(w.core, [*addrs, w.count, *triples(w)]) for w in work], defines=dims_defines()
    )
    meta = fp.program_meta(
        NAME,
        "commit_pick_lanes",
        outputs=((recurrent, 1),),
    )
    fp.run_program([counts, prefix, recurrent], fp.program_descriptor([kernel], cbs), meta=meta)
    return recurrent


# ------------------------------------------------------------------------------- the per-layer buffers (the rows state)


class Buffers:
    """The fold's per-layer tensors, allocated with the rows state and freed with it.

    ``constants`` are gdn_step's dt_bias / neg_exp_A tiles from the layer's own cache, not owned here."""

    __slots__ = ("prefix", "constants", "gated_memory_config", "cand", "accepted")

    def __init__(self, *, prefix, constants, gated_memory_config, cand=None):
        self.prefix, self.constants, self.gated_memory_config = prefix, constants, gated_memory_config
        self.cand = cand  # the commit-free form's candidate histories, else None
        self.accepted = None  # the commit-free form's accept count (the verify's device scalar), set by seed

    @property
    def rows(self) -> int:
        return int(self.prefix.shape[0])

    def deallocate(self) -> None:
        _release(self.prefix)
        if self.cand is not None:
            _release(self.cand)


def qualifies(rows_state) -> bool:
    """Whether a rows state is the fold's form: the 32-row verify tile with its own body, up to MAX_ROWS real rows,
    device tensors. Shapes only."""

    constants = getattr(rows_state, "constants", None)
    if constants is None or not getattr(rows_state, "owns_body", True):
        return False
    if not callable(getattr(getattr(rows_state, "v", None), "buffer_address", None)):
        return False
    return getattr(constants, "tile_rows", 0) == TILE and 1 <= getattr(constants, "rows", 0) <= MAX_ROWS


def attach(gdn, rows_state, environ=None) -> Buffers | None:
    """Allocate the fold's buffers onto a new rows state; None when the fold is off or the state does not qualify.

    Called from ``allocate_rows_state`` before the wrap's ``attach``, so the form is fixed before the warm pass and the
    commit sees the same form as the forward pass."""

    environ = os.environ if environ is None else environ
    if not enabled(NAME, environ) or not qualifies(rows_state):
        return None
    mesh = gdn.mesh_device
    from .. import gdn_rows_solve

    if commit_free_on(environ) and gdn_rows_solve.serves(mesh, rows_state.constants.rows):
        rows_state.scan_buffers = gdn_rows_solve.Buffers(gdn, rows_state, gdn_step._constants(gdn))
        return rows_state.scan_buffers
    prefix = fp.allocate((rows_state.constants.rows, HEADS, HEAD_DIM, HEAD_DIM), FP32, ttnn.TILE_LAYOUT, mesh)
    fp.stamp_topology(prefix, rows_state.v, shard_dim=1)
    cand = None
    if commit_free_on(environ):
        rows = rows_state.constants.rows
        cand = ttnn.zeros((rows, 1, TILE, QKV_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        fp.stamp_topology(cand, rows_state.history, shard_dim=3)
    buffers = Buffers(
        prefix=prefix,
        constants=gdn_step._constants(gdn),
        gated_memory_config=gdn.out_proj_act_memory_config,
        cand=cand,
    )
    rows_state.scan_buffers = buffers
    return buffers


def buffers_of(rows_state) -> Buffers | None:
    """The fold's buffers of a rows state, or None when it runs the wrap or the chain."""

    return getattr(rows_state, "scan_buffers", None)


def solves(buffers) -> bool:
    """Whether the rows state's buffers are ``gdn_rows_solve``'s (the commit-free life cycle on its own record)."""

    return getattr(buffers, "solve", False)


class LaneBuffers:
    """The lanes form's per-layer tensors, allocated with the lane rows state and freed with it.

    ``prefix`` is ``[B * R, 12, 128, 128]`` fp32; ``constants`` are shared with the decode step, not owned here."""

    __slots__ = ("prefix", "constants", "gated_memory_config", "lanes", "rows", "is_view")

    def __init__(self, *, prefix, constants, gated_memory_config, lanes: int, rows: int, is_view: bool = False):
        self.prefix, self.constants, self.gated_memory_config = prefix, constants, gated_memory_config
        self.lanes, self.rows = int(lanes), int(rows)
        self.is_view = bool(is_view)

    def view(self, lanes: int, prefix) -> "LaneBuffers":
        """The buffers of a ``lanes``-lane width view: ``prefix`` is the caller's lane-prefix alias of this buffer's
        prefix states (``[lanes * rows, 12, 128, 128]``, the same device buffer); the constants are shared.  The view
        never frees ``prefix``: it is a reference into this buffer, and freeing it would free this buffer."""

        if self.is_view:
            raise ValueError("a lanes-form buffer view cannot be viewed again")
        lanes = int(lanes)
        if not 1 <= lanes < self.lanes:
            raise ValueError(f"a lanes-form buffer view takes 1 <= lanes < {self.lanes}, got {lanes}")
        if tuple(prefix.shape) != lanes_prefix_shape(lanes, self.rows):
            raise ValueError(
                f"{NAME} lanes view prefix must be {lanes_prefix_shape(lanes, self.rows)}, got {tuple(prefix.shape)}"
            )
        return LaneBuffers(
            prefix=prefix,
            constants=self.constants,
            gated_memory_config=self.gated_memory_config,
            lanes=lanes,
            rows=self.rows,
            is_view=True,
        )

    def deallocate(self) -> None:
        if self.is_view:
            return  # the prefix alias belongs to the parent buffers; a deallocate on it frees the parent
        _release(self.prefix)


def qualifies_lanes(rows_state) -> bool:
    """Whether a lane rows state is the lanes fold's form: the 32-row lane-major verify tile within the admission,
    device tensors. Shapes only."""

    constants = getattr(rows_state, "constants", None)
    lane_constants = getattr(rows_state, "lane_constants", None)
    if constants is None or lane_constants is None:
        return False
    if not callable(getattr(getattr(rows_state, "v", None), "buffer_address", None)):
        return False
    lanes, rows = getattr(rows_state, "lanes", 0), getattr(constants, "rows", 0)
    if getattr(lane_constants, "lanes", None) != lanes or getattr(lane_constants, "rows", None) != rows:
        return False
    return getattr(constants, "tile_rows", 0) == TILE and lanes_admitted(lanes, rows)


def attach_lanes(gdn, rows_state, environ=None) -> LaneBuffers | None:
    """Allocate the lanes form's buffers onto a new lane rows state; None when the fold is off or the state does not
    qualify. Called from ``allocate_lane_rows_state``, so the form is fixed before the warm pass and the capture."""

    environ = os.environ if environ is None else environ
    if not enabled(NAME, environ) or not qualifies_lanes(rows_state):
        return None
    mesh = gdn.mesh_device
    lanes, rows = rows_state.lanes, rows_state.constants.rows
    prefix = fp.allocate(lanes_prefix_shape(lanes, rows), FP32, ttnn.TILE_LAYOUT, mesh)
    fp.stamp_topology(prefix, rows_state.v, shard_dim=1)
    buffers = LaneBuffers(
        prefix=prefix,
        constants=gdn_step._constants(gdn),
        gated_memory_config=gdn.out_proj_act_memory_config,
        lanes=lanes,
        rows=rows,
    )
    rows_state.scan_buffers = buffers
    return buffers


def lane_buffers_of(rows_state) -> LaneBuffers | None:
    """The lanes form's buffers of a lane rows state, or None when it runs the chain."""

    buffers = getattr(rows_state, "scan_buffers", None)
    return buffers if isinstance(buffers, LaneBuffers) else None


# ---------------------------------------------------------------------------------------------- the bodies


def rows_body_scan(gdn, full_hidden, rows_state, state, *, full_tile: bool = False):
    """The folded body: projection linear and S2I, qkv landing, the scan program, then the out-projection.

    Returns ``(output, None)``: the state after all rows is prefix slot ``rows - 1``. A lane rows state with lanes
    buffers runs ``rows_body_scan_lanes``."""

    if lane_buffers_of(rows_state) is not None:
        return rows_body_scan_lanes(gdn, full_hidden, rows_state, state)
    projected = gdn._project_rows_linear(full_hidden, rows_state)
    gdn._land_rows_qkv(projected, rows_state)
    return scan_and_project(gdn, projected, full_hidden, rows_state, state, full_tile=full_tile)


def scan_and_project(
    gdn,
    projected,
    full_hidden,
    rows_state,
    state,
    *,
    full_tile: bool = False,
    release_reference: bool = True,
    defer: bool = False,
    prediction=None,
    held=None,
    packed=None,
):
    """The scan program on the landed projection (released here), then the out-projection; ``full_hidden`` is the
    collectives' replicated reference, released when ``release_reference``. ``defer``: the output is None, the local
    partial's valid rows are left in ``row_ccl.packed_partial`` for the next program's reduce-scatter. ``prediction``,
    ``held``: ``gdn_rows_solve.run``'s, with another ``packed`` than row_ccl's."""

    buffers = buffers_of(rows_state)
    if solves(buffers):
        from .. import gdn_rows_solve, row_ccl

        packed = row_ccl.packed_partial(gdn.mesh_device) if packed is None else packed
        gdn_rows_solve.run(projected, buffers, gdn.weights.out, packed, prediction, held)
        _release(projected)
        if defer:
            return None, None
        partial = fp.allocate(
            (1, 1, TILE, OUT_TILES * TILE), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, ttnn.L1_MEMORY_CONFIG
        )
        output = gdn._reduce_scatter_tile(partial, full_hidden, valid_rows=buffers.rows, packed=packed)
        if release_reference:
            _release(full_hidden)
        return gdn._rows_output_tile(output, rows_state, full_tile=full_tile), None
    gated = fp.allocate((1, 1, TILE, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, buffers.gated_memory_config)
    fold_out = out_proj_on() and _out_proj_admits(gdn)
    partial = (
        fp.allocate((1, 1, TILE, OUT_TILES * TILE), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, ttnn.L1_MEMORY_CONFIG)
        if fold_out
        else None
    )
    valid_rows = rows_state.constants.rows if rows_state.output_rows_only else None
    packed = _packed_partial(gdn, valid_rows) if fold_out else None
    if getattr(buffers, "cand", None) is not None and buffers.accepted is None:
        raise RuntimeError(f"the {NAME} commit-free form reads slot `accepted`: seed the rows state first")
    run(
        projected,
        rows_state.history,
        gdn.weights.conv_taps,
        buffers.constants,
        gdn.weights.norm,
        state.recurrent,
        buffers.prefix,
        gated,
        out_weight=gdn.weights.out if fold_out else None,
        partial=partial,
        packed=packed,
        accepted=getattr(buffers, "accepted", None),
        cand=getattr(buffers, "cand", None),
    )
    _release(projected)
    # the gated tile and the prefix states carry their placements from the launch (the program meta's outputs)
    if defer:
        if packed is None:
            raise RuntimeError(f"{NAME}: the out-projection does not write the packed partial of this rows state")
        _release(gated, partial)
        return None, None
    if fold_out:
        _release(gated)
        # consumes the partial
        output = gdn._reduce_scatter_tile(partial, full_hidden, valid_rows=valid_rows, packed=packed)
    else:
        output = gdn._out_proj_tile(gated, full_hidden, valid_rows=valid_rows)  # consumes the gated tile
    if release_reference:
        _release(full_hidden)
    return gdn._rows_output_tile(output, rows_state, full_tile=full_tile), None


def _packed_partial(gdn, valid_rows):
    """row_ccl's packed partial when the out-projection workers write it: the rows form, the row reduce-scatter on
    ``valid_rows`` (2 .. row_ccl.ROWS_MAX: whole 64 B DRAM runs), packed inputs on; else None."""

    from .. import row_ccl

    if (
        valid_rows is None
        or not 2 <= valid_rows <= row_ccl.ROWS_MAX
        or not out_rows(valid_rows)
        or not row_ccl.packed_input()
        or os.environ.get(OUT_PACKED_ENV, "1") == "0"
    ):
        return None
    return row_ccl.packed_partial(gdn.mesh_device)


def _out_proj_admits(gdn) -> bool:
    """The out-projection workers' weight contract: the 2-reader DRAM-sharded BF8 [1536, 2560] on 8 banks."""

    weights = gdn.weights
    mesh = gdn.mesh_device
    try:
        return (
            weights.projection_dtype == ttnn.bfloat8_b
            and weights.decode_dram_workers_per_bank == 2
            and int(mesh.dram_grid_size().x) == 8
            and callable(getattr(weights.out, "buffer_address", None))
        )
    except (AttributeError, TypeError):
        return False


def rows_body_fallback(gdn, full_hidden, rows_state, state, *, full_tile: bool = False):
    """Where the fold does not serve: the layer's wrap-or-chain body, or the lanes chain on a lane rows state."""

    if is_lane_rows_state(rows_state):
        return gdn._rows_body_lanes_chain(full_hidden, rows_state, state)
    return gdn._rows_body_wrap()(gdn, full_hidden, rows_state, state, full_tile=full_tile)


def is_lane_rows_state(rows_state) -> bool:
    """Whether ``rows_state`` is the lane rows form: it carries a lane count and the lane constants."""

    return getattr(rows_state, "lane_constants", None) is not None and getattr(rows_state, "lanes", None) is not None


def admits(gdn, full_hidden, rows_state, state, *, full_tile: bool = False) -> bool:
    """The fold's input contract: the rows state carries the fold's buffers and the state is the single-lane fp32
    recurrent tensor; a lane rows state uses ``admits_lanes``. Shapes only."""

    if is_lane_rows_state(rows_state):
        return admits_lanes(rows_state, state)
    if buffers_of(rows_state) is None or not qualifies(rows_state):
        return False
    recurrent = getattr(state, "recurrent", None)
    if recurrent is None:
        return False
    try:
        return tuple(recurrent.shape) == (1, HEADS, HEAD_DIM, HEAD_DIM) and recurrent.dtype == FP32
    except (AttributeError, TypeError):
        return False


def pick_history_on(environ=os.environ) -> bool:
    """The pick advances the FIR history too (QWEN38_GDN_PICK_HISTORY, default 1 at TP=4); 0: the window concat and the
    selection matmul after it."""

    return environ.get("QWEN38_GDN_PICK_HISTORY", "1" if TP_SIZE == 4 else "0") != "0"


def commit(gdn, rows_state, buffers, state, selectors, *, history: bool = False) -> None:
    """The commit under the fold: prefix slot ``accepted`` into ``state.recurrent`` by the pick program, and with
    ``history`` the FIR history advance in the same program.  The accept count is the pass's device scalar the
    selectors were built from."""

    accepted = getattr(selectors, "accepted", None)
    if accepted is None:
        raise RuntimeError(
            f"the {NAME} commit needs the pass's accept count on its selectors (build_rows_selectors sets it)"
        )
    if getattr(buffers, "cand", None) is not None:
        # the commit-free form: the next scan reads slot `accepted` itself
        if buffers.accepted is not None and buffers.accepted.buffer_address() != accepted.buffer_address():
            raise RuntimeError(f"the {NAME} commit-free form reads one accept count, got a second one")
        buffers.accepted = accepted
        return
    if history:
        run_pick(accepted, buffers.prefix, state.recurrent, rows_state.history, rows_state.qkv)
    else:
        run_pick(accepted, buffers.prefix, state.recurrent)


def seed(rows_state, buffers, state, accepted) -> None:
    """The commit-free form's start: the committed state and history into slot ``accepted`` (the device scalar the
    passes then rewrite), which the next scan reads."""

    if solves(buffers):
        from .. import gdn_rows_solve

        gdn_rows_solve.seed(rows_state, buffers, state, accepted)
        return
    buffers.accepted = accepted
    run_pick(accepted, buffers.prefix, state.recurrent, rows_state.history, cand=buffers.cand, reverse=True)


def materialize(rows_state, buffers, state) -> None:
    """The commit-free form's end: slot ``accepted`` into ``state.recurrent`` and the history (the pick)."""

    if solves(buffers):
        from .. import gdn_rows_solve

        gdn_rows_solve.materialize(rows_state, buffers, state)
        return
    if buffers.accepted is None:
        raise RuntimeError(f"the {NAME} commit-free form was never seeded")
    run_pick(buffers.accepted, buffers.prefix, state.recurrent, rows_state.history, cand=buffers.cand)


def commit_all_rows(buffers, state) -> None:
    """Every row committed (``commit_rows_full`` under the fold): prefix slot ``rows - 1`` into ``state.recurrent``."""

    if getattr(buffers, "cand", None) is not None:
        raise NotImplementedError(f"the {NAME} commit-free form commits through the accept count only")
    rows = buffers.rows
    landed = ttnn.slice(
        buffers.prefix, (rows - 1, 0, 0, 0), (rows, HEADS, HEAD_DIM, HEAD_DIM), output_tensor=state.recurrent
    )
    if landed is not None and landed.buffer_address() != state.recurrent.buffer_address():
        raise RuntimeError(f"{NAME} committed-state slice did not land in the recurrent state")


def admits_lanes(rows_state, state) -> bool:
    """The lanes form's input contract: the lane rows state carries the lanes buffers and the state is the
    ``[B, 12, 128, 128]`` fp32 lane recurrent tensor."""

    buffers = lane_buffers_of(rows_state)
    if buffers is None or not qualifies_lanes(rows_state):
        return False
    recurrent = getattr(state, "recurrent", None)
    if recurrent is None:
        return False
    try:
        return tuple(recurrent.shape) == (buffers.lanes, HEADS, HEAD_DIM, HEAD_DIM) and recurrent.dtype == FP32
    except (AttributeError, TypeError):
        return False


def rows_body_scan_lanes(gdn, full_hidden, rows_state, state):
    """The folded lane body: projection linear and S2I, q|k|v landing and per-lane expand, the lanes scan program, then
    the out-projection. Returns ``(output, None)``: lane u's final state is prefix slot ``u * R + R - 1``.

    The state must be the lane state the buffers were attached for; anything else raises (a wiring error)."""

    buffers = lane_buffers_of(rows_state)
    if buffers is None or not admits_lanes(rows_state, state):
        raise RuntimeError(
            f"{NAME} lanes body called on a state outside its contract (lanes {getattr(rows_state, 'lanes', None)})"
        )
    projected = gdn._project_rows_linear(full_hidden, rows_state)
    gdn._land_rows_qkv(projected, rows_state)
    gdn._select_rows(
        rows_state.lane_constants.expand_select,
        rows_state.qkv,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        label="GDN lane rows expand",
        output_tensor=rows_state.qkv_lanes,
    )
    gated = fp.allocate((1, 1, TILE, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, buffers.gated_memory_config)
    run_lanes(
        projected,
        rows_state.history,
        gdn.weights.conv_taps,
        buffers.constants,
        gdn.weights.norm,
        state.recurrent,
        buffers.prefix,
        gated,
        lanes=buffers.lanes,
        rows=buffers.rows,
    )
    _release(projected)
    output = gdn._out_proj_tile(gated, full_hidden)  # consumes the gated tile
    _release(full_hidden)
    return output, None


def commit_lanes(gdn, rows_state, buffers, state, selectors) -> None:
    """The lanes commit under the fold: lane u's prefix slot ``u * R + c_u - 1`` into ``state.recurrent[u]``.

    ``c_u == 0`` keeps the lane's state; the counts come from ``build_rows_selectors_lanes``."""

    counts = getattr(selectors, "committed_counts", None)
    if counts is None:
        raise RuntimeError(
            f"the {NAME} lanes commit needs the per-lane committed counts on its selectors "
            "(build_rows_selectors_lanes sets committed_counts)"
        )
    run_pick_lanes(counts, buffers.prefix, state.recurrent, lanes=buffers.lanes, rows=buffers.rows)


# ---------------------------------------------------------------------------------------------- the reference


def reference_rows(projected, history, taps, dt_bias, neg_exp_A, norm, state, rows: int):
    """The program in torch: ``rows`` sequential ``gdn_step.reference_step`` calls with the FIR ring emulated from the
    history rows.  ``projected`` [32, 4160] bf16 (rows >= ``rows`` unused),
    ``history`` [32, 2560] bf16 (rows 0..2), ``taps`` 4 x [2560] bf16, ``dt_bias`` / ``neg_exp_A`` [12] fp32, ``norm``
    [128] bf16, ``state`` [12, 128, 128] fp32.  Returns (prefix [rows, 12, 128, 128] fp32: slot a = the state after
    a + 1 rows; gated [rows, 1536] bf16)."""

    window = torch.cat([history[:HISTORY_ROWS], projected[:, :QKV_WIDTH]], dim=0)  # rows before row 0, then the rows
    current = state.unsqueeze(0)
    states, gated_rows = [], []
    for row in range(rows):
        older = [window[row + i : row + i + 1] for i in range(HISTORY_ROWS)]
        current, gated, *_ = gdn_step.reference_step(
            projected[row : row + 1], older, taps, dt_bias, neg_exp_A, norm, current
        )
        states.append(current[0])
        gated_rows.append(gated[0])
    return torch.stack(states), torch.stack(gated_rows)


def reference_rows_lanes(projected, history, taps, dt_bias, neg_exp_A, norm, state, lanes: int, rows: int):
    """The lanes form's claim in torch: per lane, ``reference_rows`` on that lane's rows (tile rows u*rows .. u*rows +
    rows - 1 of the lane-major ``projected`` [32, 4160]), its history ``history[u]`` [32, 2560] (rows 0..2) and its
    state ``state[u]`` [12, 128, 128].  Returns (prefix [lanes*rows, 12, 128, 128] fp32: slot u*rows + j = lane u
    after j + 1 rows; gated [lanes*rows, 1536] bf16)."""

    states, gated_rows = [], []
    for lane in range(lanes):
        lane_tile = torch.zeros_like(projected)
        lane_tile[:rows] = projected[lane * rows : (lane + 1) * rows]
        prefix, gated = reference_rows(lane_tile, history[lane], taps, dt_bias, neg_exp_A, norm, state[lane], rows)
        states.append(prefix)
        gated_rows.append(gated)
    return torch.cat(states), torch.cat(gated_rows)


register(
    FusedKernel(
        name=NAME,
        replaces="the GDN verify-rows body between the projection's sharded-to-interleaved and the out-projection "
        "matmul (the wrap's gdn_pre_rows, the public chunk_gated_delta_rule, post_cast and post_norm, or the composed "
        "chain) as one serial-recurrence program with every prefix state, and the commit's masked recurrence re-run "
        "as one prefix-state pick",
        tolerance=COMPONENT,
        fused=rows_body_scan,
        composed=rows_body_fallback,
        admits=admits,
        # COMPONENT against the wrap's chunk form; component_proof records the gate run against the CPU oracle.
        component_proof="per-row state and gated output against the CPU oracle; bitwise the fused step run row by row",
        gate=None,
    )
)
