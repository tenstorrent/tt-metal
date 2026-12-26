# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_attend``: the QSA decode step's sparse attention and gated output as one program.

Replaces ``sparse_sdpa`` (one core does all the work: 17 µs short, 252 µs at 16k) and the fused ``post_attention``.
Flash-decode over many cores, with a global softmax shift (``kernels/qsa_attend.h`` states the roles and the sync):
33 part cores take 64 selection entries each, a max core reduces the row maxima, 9 merge cores sum the parts' outputs
and row sums, divide, gate and write the head-major ``[1, 1, 1, 1536]`` row. Each role is one rectangle of logical
cores; every kernel takes common runtime args and derives its index from its logical coordinates. Circular buffers
are identical on every core of the program, so a buffer has one address on all of them (the landing targets).

Short selections: a part with no valid entry is empty (no reads, no compute, no tile to the merges), and the merges
sum only the parts that sent a tile, so the cost follows the selected rows.

Tier 2: the part sums, the shift and the fp32 merge change the accumulation order of the softmax and the output.
"""

from __future__ import annotations

import os

import struct

import ttnn

from .. import program as fp
from .. import started
from ..gr_read import noc_map
from ..registry import COMPONENT, FusedKernel, register

NAME = "qsa_attend"
BF16, FP32, U32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
HEADS = 6
HEAD_DIM = 256
ROW_WIDTH = 2 * HEAD_DIM
QUERY_ROWS = 32
OUT_WIDTH = HEADS * HEAD_DIM
SELECTION = 2080  # qsa.SPARSE_INDEX_CAPACITY
EXPANDED = 2048  # qsa.TOKEN_BUDGET: the block-expanded entries
SELECTION_BLOCKS = 512  # qsa.BLOCK_TOPK
CHUNKS = 2
PART_ENTRIES = 32 * CHUNKS
# Every role lies in logical columns 0-6: on Blackhole they are NoC-contiguous worker columns (1-7); logical column 7
# follows the DRAM columns, so a rectangle across it is no NoC rectangle and a multicast cannot cover it.
PARTS_X, PARTS_Y = 7, 5
PARTS = PARTS_X * PARTS_Y  # 35 x 64 entries >= 2080
MERGE_X0, MERGE_Y0, MERGE_W = 0, PARTS_Y, 4  # merges 0-7: logical (0..3, 5..6)
MERGE8 = (4, PARTS_Y)
MAX_CORE = (5, PARTS_Y)
MERGES = 9
READY_CORES = MERGES + 1
SCALE_BITS = struct.unpack("<I", struct.pack("<f", HEAD_DIM**-0.5))[0]
TILE_BF16, TILE_FP32 = 2048, 4096
QG_HEAD_TILES = 2 * HEAD_DIM // 32  # each head's [q | gate] in the qg projection
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in (
        "part_reader",
        "part_compute",
        "part_writer",
        "max_core",
        "merge_reader",
        "merge_compute",
        "merge_writer",
    )
}
# kernels/qsa_attend.h: (index, dtype, page bytes, pages)
CBS = (
    (0, BF16, TILE_BF16, 16),
    (1, BF16, TILE_BF16, 16 * CHUNKS),
    (2, BF16, TILE_BF16, CHUNKS),
    (3, BF16, TILE_BF16, 1),
    (4, FP32, TILE_FP32, 1),
    (5, BF16, 1024, 1),
    (6, BF16, PART_ENTRIES * 4, 1),
    (7, BF16, 32, PARTS),
    (8, FP32, TILE_FP32, PARTS),
    (9, BF16, TILE_BF16, 1),
    (10, FP32, TILE_FP32, 1),
    (11, FP32, TILE_FP32, 1),
    (12, BF16, 1024, 1),
    (14, U32, 4, 2 * 256 + 2 * 64),
    (15, U32, 4, 8 + 2 * 64),
    (23, U32, 4, SELECTION_BLOCKS),
    (24, U32, 32, 1),
    (25, U32, 4 * (-(-PARTS // 4) * 4), 1),
    (26, U32, 256, 1),
    (27, FP32, TILE_FP32, CHUNKS),
    (28, U32, 32, 1),
    (29, U32, 128, 1),  # stage stamps (kernels/stamps.h)
    (16, BF16, TILE_BF16, 16),
    (17, BF16, TILE_BF16, 16 * CHUNKS),
    (18, FP32, TILE_FP32, CHUNKS),
    (19, BF16, TILE_BF16, CHUNKS),
    (20, FP32, TILE_FP32, 9),
    (21, BF16, TILE_BF16, 1),
    (22, FP32, TILE_FP32, 1),
)
CB_S, CB_MSTAR, CB_LAND, CB_L = 18, 4, 8, 10
SEMAPHORES = 8
CB_SCORES = 13
STAMP_WORDS = 8 * 8 * 2 * 16  # kernels/stamps.h: 16 words per data-movement RISC of logical core (x, y), x, y < 8
# the part writer's row maxima as contiguous face runs, the max core's reduction part by part through a plain pointer
# (QWEN38_QSA_ATTEND_RUN_MAXIMA=0: per element, volatile)
RUN_MAXIMA_ENV = "QWEN38_QSA_ATTEND_RUN_MAXIMA"
# the part reader clears its zero row and mask tiles by NoC reads of the core's zero region and builds the ones tile from
# one 512 B store run (QWEN38_QSA_ATTEND_NOC_FILL=0: word stores)
NOC_FILL_ENV = "QWEN38_QSA_ATTEND_NOC_FILL"
# the max core folds each part's maxima as they land (0: after the last part)
FOLD_LANDING_ENV = "QWEN38_QSA_ATTEND_FOLD_LANDING"
# the part and merge cores' SFPU ops on tile rows 0-7 only, the heads' rows (0: whole tiles)
ROW_SFPU_ENV = "QWEN38_QSA_ATTEND_ROW_SFPU"
_STAMPS: list = []  # measurement: the stamp buffer the next programs mark into (set_stamps), none in the model


def _range(x0, y0, x1, y1) -> ttnn.CoreRange:
    return ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))


PART_CORES = ttnn.CoreRangeSet([_range(0, 0, PARTS_X - 1, PARTS_Y - 1)])
MERGE_CORES = ttnn.CoreRangeSet(
    [_range(MERGE_X0, MERGE_Y0, MERGE_X0 + MERGE_W - 1, MERGE_Y0 + 1), _range(*MERGE8, *MERGE8)]
)
MAX_CORES = ttnn.CoreRangeSet([_range(*MAX_CORE, *MAX_CORE)])
ALL_CORES = ttnn.CoreRangeSet(
    [
        _range(0, 0, PARTS_X - 1, PARTS_Y - 1),
        _range(MERGE_X0, MERGE_Y0, MERGE_X0 + MERGE_W - 1, MERGE_Y0 + 1),
        _range(MERGE8[0], MERGE8[1], MAX_CORE[0], MAX_CORE[1]),
    ]
)
MERGE_LAYOUT = [MERGE_X0, MERGE_Y0, MERGE_W, *MERGE8]


def _merge_core(j: int):
    return MERGE8 if j == 8 else (MERGE_X0 + j % MERGE_W, MERGE_Y0 + j // MERGE_W)


def fits(mesh) -> bool:
    grid = mesh.compute_with_storage_grid_size()
    return grid.x >= PARTS_X and grid.y >= MERGE_Y0 + 2


def _noc_rect(noc, x0, y0, x1, y1) -> list[int]:
    """The NoC rectangle of logical cores [x0, x1] x [y0, y1]; it must be contiguous in NoC coordinates."""

    xs = sorted({noc[(x, y)][0] for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)})
    ys = sorted({noc[(x, y)][1] for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)})
    if xs != list(range(xs[0], xs[0] + x1 - x0 + 1)) or ys != list(range(ys[0], ys[0] + y1 - y0 + 1)):
        raise RuntimeError(f"logical cores ({x0},{y0})-({x1},{y1}) are not a contiguous NoC rectangle: x {xs} y {ys}")
    return [xs[0], ys[0], xs[-1], ys[-1], (x1 - x0 + 1) * (y1 - y0 + 1)]


def started_args(mesh) -> dict[str, int]:
    """The two started handshakes (kernels/qsa_attend.h; fused/started.py): READY (merges + max core -> parts) and
    LREADY (merges 0-7 -> merge 8), one (count, calls) pair each, as named compile-time args of every data-movement
    kernel.  Created once per mesh (before any trace capture)."""

    ready = started.started_globals(mesh, ("qsa_attend", "ready"), ALL_CORES)
    lready = started.started_globals(mesh, ("qsa_attend", "lready"), ALL_CORES)
    return {"ready_count": ready[0], "ready_calls": ready[1], "lready_count": lready[0], "lready_calls": lready[1]}


def prepare(mesh) -> None:
    """The NoC map (a probe program) and the started pairs: call before any trace capture."""

    noc_map(mesh)
    started_args(mesh)


def _kernel(source, cores, compile_args, common_args, config, named=None) -> ttnn.KernelDescriptor:
    return ttnn.KernelDescriptor(
        kernel_source=source,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[int(a) for a in compile_args],
        named_compile_time_args=[(str(k), int(v)) for k, v in (named or {}).items()],
        common_runtime_args=[int(a) for a in common_args],
        config=config,
    )


def _expect(tensor, shape, dtype, layout, label) -> None:
    if tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype or tensor.layout != layout:
        raise ValueError(
            f"{label} must be {layout} {dtype} {shape}, got {tensor.layout} {tensor.dtype} {tuple(tensor.shape)}"
        )


def admits(sparse_query, qg_ws, sparse_indices, kv_cache, *, memory_config=None, qg_first: int = 0) -> bool:
    mesh = qg_ws.device()
    return (
        mesh is not None
        and fits(mesh)
        and tuple(sparse_query.shape) == (1, QUERY_ROWS, 1, ROW_WIDTH)
        and tuple(sparse_indices.shape) == (1, 1, 1, SELECTION)
        and fp.rows_of(qg_ws) == 1
    )


def qsa_attend(sparse_query, qg_ws, sparse_indices, kv_cache, *, memory_config=None, qg_first: int = 0):
    """sparse_sdpa(sparse_query, kv_cache, sparse_indices) then sigmoid(gate) x attention -> the head-major
    ``[1, 1, 1, 1536]`` bf16 TILE row (row 0 valid) in ``memory_config``.

    ``sparse_query`` [1, 32, 1, 512] ROW_MAJOR (heads 0-5 = [0 | Q]); ``kv_cache`` [1, 1, C, 512] ROW_MAJOR rows
    [V | K]; ``sparse_indices`` [1, 1, 1, 2080] uint32 ROW_MAJOR (0xFFFFFFFF = masked); the gates are the second 256
    columns of each head's 512 in ``qg_ws`` from tile ``qg_first``."""

    _expect(sparse_indices, (1, 1, 1, SELECTION), U32, ttnn.ROW_MAJOR_LAYOUT, "sparse indices")
    return _attend(sparse_query, qg_ws, kv_cache, (sparse_indices,), memory_config, qg_first, 0)


def qsa_attend_select(
    sparse_query,
    qg_ws,
    block_ids,
    block_offsets,
    sentinel_pad,
    row_keep_bits,
    row_fill,
    kv_cache,
    *,
    memory_config=None,
    qg_first: int = 0,
):
    """``qsa_attend`` with the selection built in the parts as ``selection_row`` builds it (the same uint32 formula,
    so the same entries): ``block_ids`` [1, 1, 1, 512] (the top-k), ``block_offsets`` [1, 1, 1, 2048],
    ``sentinel_pad`` [1, 1, 1, 32], row 0 of ``row_keep_bits`` / ``row_fill`` [1, 1, >= 1, 2080]; all uint32
    ROW_MAJOR."""

    for label, tensor, width in (
        ("block ids", block_ids, SELECTION_BLOCKS),
        ("block offsets", block_offsets, EXPANDED),
        ("sentinel pad", sentinel_pad, SELECTION - EXPANDED),
    ):
        _expect(tensor, (1, 1, 1, width), U32, ttnn.ROW_MAJOR_LAYOUT, label)
    for label, tensor in (("row keep bits", row_keep_bits), ("row fill", row_fill)):
        if tensor.shape[-1] != SELECTION or tensor.dtype != U32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError(f"{label} must be uint32 ROW_MAJOR [..., {SELECTION}], got {tuple(tensor.shape)}")
    rows = (block_ids, block_offsets, sentinel_pad, row_keep_bits, row_fill)
    return _attend(sparse_query, qg_ws, kv_cache, rows, memory_config, qg_first, 1)


def qsa_attend_topk(
    sparse_query,
    qg_ws,
    block_scores,
    block_offsets,
    sentinel_pad,
    row_keep_bits,
    row_fill,
    kv_cache,
    *,
    memory_config=None,
    qg_first: int = 0,
):
    """``qsa_attend_select`` with the top-512 of ``block_scores`` (the masked block-score row [1, 1, 1, blocks] bf16
    ROW_MAJOR, the score merge's output) selected inside the program (kernels/select_topk.h) instead of by
    TopkLargeIndices.  Ties at the 512th score go to the lowest block index (TopkLargeIndices' choice may differ);
    the ids are a set for attention."""

    blocks = int(block_scores.shape[-1])
    _expect(block_scores, (1, 1, 1, blocks), BF16, ttnn.ROW_MAJOR_LAYOUT, "block scores")
    if blocks < SELECTION_BLOCKS:
        raise ValueError(f"block scores need at least {SELECTION_BLOCKS} columns, got {blocks}")
    for label, tensor, width in (
        ("block offsets", block_offsets, EXPANDED),
        ("sentinel pad", sentinel_pad, SELECTION - EXPANDED),
    ):
        _expect(tensor, (1, 1, 1, width), U32, ttnn.ROW_MAJOR_LAYOUT, label)
    rows = (block_scores, block_offsets, sentinel_pad, row_keep_bits, row_fill)
    return _attend(sparse_query, qg_ws, kv_cache, rows, memory_config, qg_first, 2, blocks)


def set_stamps(stamps) -> None:
    """Measurement: programs built from now on write their stage stamps into ``stamps`` (``stamp_buffer``); None stops."""

    _STAMPS[:] = [] if stamps is None else [stamps]


def stamp_buffer(mesh):
    """The stage-stamp buffer: one ROW_MAJOR uint32 row = one DRAM page in bank 0."""

    import torch

    return ttnn.from_torch(
        torch.zeros(1, 1, 1, STAMP_WORDS, dtype=torch.int32),
        dtype=U32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def read_stamps(stamps, aiclk_mhz: float = 1350.0) -> list[dict]:
    """Per device, per role, per mark: median and max µs after the chip's earliest first mark (live parts only for the
    part roles' later marks: an empty part flushes after its selection)."""

    import statistics

    import torch

    parts = [(x, y) for y in range(PARTS_Y) for x in range(PARTS_X)]
    merges = [_merge_core(j) for j in range(MERGES)]
    roles = {
        "part_reader": [(x, y, 0) for x, y in parts],
        "part_writer": [(x, y, 1) for x, y in parts],
        "max_core": [(*MAX_CORE, 0)],
        "merge_reader": [(x, y, 0) for x, y in merges],
        "merge_writer": [(x, y, 1) for x, y in merges],
    }
    out = []
    for device in ttnn.get_device_tensors(stamps):
        words = (ttnn.to_torch(device).reshape(-1).to(torch.int64) & 0xFFFFFFFF).tolist()
        rows = {key: words[((key[1] * 8 + key[0]) * 2 + key[2]) * 16 :][:16] for r in roles.values() for key in r}
        firsts = [row[0] for row in rows.values() if row[15] > 0]
        t0 = min(firsts) if firsts else 0
        report = {}
        for name, keys in roles.items():
            marked = [rows[k] for k in keys if rows[k][15] > 0]
            if not marked:
                continue
            count = max(r[15] for r in marked)
            report[name] = [
                (
                    statistics.median(((r[i] - t0) & 0xFFFFFFFF) / aiclk_mhz for r in marked if r[15] > i),
                    max(((r[i] - t0) & 0xFFFFFFFF) / aiclk_mhz for r in marked if r[15] > i),
                    sum(1 for r in marked if r[15] > i),
                )
                for i in range(count)
            ]
        out.append(report)
    return out


def _attend(sparse_query, qg_ws, kv_cache, selection, memory_config, qg_first, mode, blocks=0):
    _expect(sparse_query, (1, QUERY_ROWS, 1, ROW_WIDTH), BF16, ttnn.ROW_MAJOR_LAYOUT, "sparse query")
    cache_rows = int(kv_cache.shape[2])
    _expect(kv_cache, (1, 1, cache_rows, ROW_WIDTH), BF16, ttnn.ROW_MAJOR_LAYOUT, "packed KV cache")
    if fp.rows_of(qg_ws) != 1 or qg_ws.dtype != BF16 or qg_ws.layout != ttnn.TILE_LAYOUT:
        raise ValueError("qg_ws must be one bf16 tile row")
    if fp.tile_width_of(qg_ws) < (qg_first + HEADS * QG_HEAD_TILES) * 32:
        raise ValueError(f"qg_ws holds no qg window at tile {qg_first}")
    mesh = qg_ws.device()
    if not fits(mesh):
        raise ValueError(f"qsa_attend needs a {PARTS_X} x {MERGE_Y0 + 2} compute grid")
    noc = noc_map(mesh)
    named_r = {
        **started_args(mesh),
        "stamps": _STAMPS[0].buffer_address() if _STAMPS else 0,
        "noc_fill": int(os.environ.get(NOC_FILL_ENV, "1") != "0"),
    }
    named_w = named_c = {
        **named_r,
        "run_maxima": int(os.environ.get(RUN_MAXIMA_ENV, "1") != "0"),
        "fold_landing": int(os.environ.get(FOLD_LANDING_ENV, "1") != "0"),
    }
    row_sfpu = int(os.environ.get(ROW_SFPU_ENV, "1") != "0")
    parts_rect = _noc_rect(noc, 0, 0, PARTS_X - 1, PARTS_Y - 1)
    merges_rect = _noc_rect(noc, MERGE_X0, MERGE_Y0, MERGE_X0 + MERGE_W - 1, MERGE_Y0 + 1)
    max_noc = noc[MAX_CORE]
    merge_nocs = [v for j in range(MERGES) for v in noc[_merge_core(j)]]
    out = fp.allocate((1, 1, 1, OUT_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, memory_config or ttnn.DRAM_MEMORY_CONFIG)

    per_part = -(-blocks // PARTS)
    score_slice = -(-per_part // 32) * 32 if mode == 2 else 32
    cbs = [fp.cb_descriptor(index, dtype, page, pages, ALL_CORES) for index, dtype, page, pages in CBS]
    cbs.append(fp.cb_descriptor(CB_SCORES, BF16, score_slice * 2, 1, ALL_CORES))
    semaphores = [fp.semaphore_descriptor(s, ALL_CORES) for s in range(SEMAPHORES)]
    reader, writer = ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()
    kernels = [
        _kernel(
            KERNELS["part_reader"],
            PART_CORES,
            [CHUNKS, PARTS_X, 0, 0, cache_rows, SELECTION, mode, blocks, score_slice]
            + fp.accessor_args(sparse_query)
            + fp.accessor_args(kv_cache)
            + [a for t in selection for a in fp.accessor_args(t)],
            [sparse_query.buffer_address(), kv_cache.buffer_address()]
            + [t.buffer_address() for t in selection]
            + (list(max_noc) if mode == 2 else []),
            reader,
            named_r,
        ),
        fp.compute_kernel(
            KERNELS["part_compute"],
            PART_CORES,
            [CHUNKS, SCALE_BITS, row_sfpu],
            fp32_dest=True,
            unpack_to_dest_fp32=(CB_S, CB_MSTAR),
        ),
        _kernel(
            KERNELS["part_writer"],
            PART_CORES,
            [CHUNKS, PARTS_X, 0, 0, READY_CORES],
            [*max_noc, *merge_nocs],
            writer,
            named_w,
        ),
        _kernel(KERNELS["max_core"], MAX_CORES, [PARTS, mode], parts_rect, writer, named_c),
        _kernel(
            KERNELS["merge_reader"],
            MERGE_CORES,
            [PARTS, qg_first, *MERGE_LAYOUT] + fp.accessor_args(qg_ws),
            [qg_ws.buffer_address(), *parts_rect, *noc[MERGE8]],
            reader,
            named_c,
        ),
        fp.compute_kernel(
            KERNELS["merge_compute"],
            MERGE_CORES,
            [PARTS, *MERGE_LAYOUT, row_sfpu],
            fp32_dest=True,
            unpack_to_dest_fp32=(CB_LAND, CB_L),
        ),
        _kernel(
            KERNELS["merge_writer"],
            MERGE_CORES,
            [*MERGE_LAYOUT] + fp.accessor_args(out),
            [out.buffer_address(), *merges_rect],
            writer,
            named_w,
        ),
    ]
    meta = fp.program_meta(NAME, "decode", outputs=((out, 3),))
    fp.run_program(
        [sparse_query, qg_ws, *selection, kv_cache, out],
        fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores),
        meta=meta,
    )
    return out


def qsa_attend_composed(sparse_query, qg_ws, sparse_indices, kv_cache, *, memory_config=None, qg_first: int = 0):
    """The served chain: sparse_sdpa, then the fused post-attention (ttnn/qsa.py ``_sparse_value_attention_fused``)."""

    from ..qsa_block import post_attention

    attention = ttnn.transformer.sparse_sdpa(
        sparse_query,
        kv_cache,
        sparse_indices,
        HEAD_DIM,
        kv_format=ttnn.transformer.SparseKVFormat.BF16,
        scale=HEAD_DIM**-0.5,
        k_chunk_size=ttnn.TILE_SIZE,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            qg_ws.device().arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        ),
    )
    out = post_attention(attention, qg_ws, memory_config=memory_config, qg_first=qg_first)
    ttnn.deallocate(attention)
    return out


def qsa_attend_select_composed(
    sparse_query,
    qg_ws,
    block_ids,
    block_offsets,
    sentinel_pad,
    row_keep_bits,
    row_fill,
    kv_cache,
    *,
    memory_config=None,
    qg_first: int = 0,
):
    """The served chain: selection_row, sparse_sdpa, the fused post-attention."""

    from ..qsa_block import selection_row

    sparse_indices = selection_row(block_ids, sentinel_pad, block_offsets, row_keep_bits, row_fill)
    out = qsa_attend_composed(
        sparse_query, qg_ws, sparse_indices, kv_cache, memory_config=memory_config, qg_first=qg_first
    )
    ttnn.deallocate(sparse_indices)
    return out


register(
    FusedKernel(
        name=NAME,
        replaces="QSA selection_row + sparse_sdpa (one working core) + post_attention (3 programs/layer)",
        tolerance=COMPONENT,
        fused=qsa_attend,
        composed=qsa_attend_composed,
        component_proof="flash-decode part sums and fp32 merge; judged end to end",
        admits=admits,
    )
)
