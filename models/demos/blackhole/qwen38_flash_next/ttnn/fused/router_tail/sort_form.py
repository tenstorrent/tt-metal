# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``router_tail``'s sort form: the chain's softmax, LLK top-k, sum and division as one program (BITWISE with the chain).

``rows`` 1..32, one tile. The compute kernel issues each replaced op's instruction sequence on CBs of that op's data
format and unpack mode, so the values and the top-k tie order are the chain's. The top-k LLK sorts a tile's 32 token
columns in four independent passes of eight tokens (``kernels/topk_lanes.h``); there is one core per pass that holds a
live token, and each core runs only its pass of every sort and writes only its tokens. Each core's sort is the 1-row
form's comparator tree (``router_tail_sc``): four folds of the row's tiles, then their merge. The router tail at TP=8,
and the form ``router_tail_sc`` and ``moe_dense`` build on.
"""

from __future__ import annotations

import torch

import ttnn

from .. import placement
from .. import program as fp
from . import EXPERTS, NAME, RECTANGLE, STAGE_PAGES, TOP_K, WIDTH_TILES, _check_outputs, _rows_of

KERNELS = {name: fp.kernel_source(NAME, f"{name}_sort.cpp") for name in ("reader", "compute", "writer")}
LANES_HEADER = fp.kernel_source(NAME, "topk_lanes.h")
EXP_LIVE_HEADER = fp.kernel_source(NAME, "exp_live.h")
PASSES = 4  # the LLK local sort's (face, col) passes; pass p = bit p of the compute kernel's pass_mask
# The eight token rows each sort pass covers: pass (face, col) = rows of face `face` with row parity `col`; from a
# device measurement. The four sets partition the tile; a change here moves rows between cores, not the arithmetic.
PASS_TOKENS: tuple[frozenset[int], ...] = tuple(
    frozenset(range(16 * face + col, 16 * face + 16, 2)) for face in range(2) for col in range(2)
)

# Circular buffers: (name, index, dtype, pages); names are the kernels' named compile-time args. The CBs of
# UNPACK_TO_DEST_FP32 unpack straight into the 32-bit dest as the chain's ops do; other fp32 CBs unpack to SrcA/B.
CBS = (
    ("cb_in0", 0, ttnn.float32, WIDTH_TILES),
    ("cb_max_scaler", 1, ttnn.float32, 1),
    ("cb_sum_scaler", 2, ttnn.float32, 1),
    ("cb_norm_scaler", 3, ttnn.float32, 1),
    ("cb_max", 4, ttnn.float32, 1),
    ("cb_exps", 5, ttnn.float32, WIDTH_TILES),
    ("cb_recip", 6, ttnn.float32, 1),
    ("cb_probs", 7, ttnn.float32, WIDTH_TILES),
    ("cb_index", 8, ttnn.uint32, WIDTH_TILES),
    ("cb_vals_t", 9, ttnn.float32, 1),
    ("cb_idx_t", 10, ttnn.uint32, 1),
    ("cb_vals", 11, ttnn.float32, 1),  # [token, k] values; the reader zeroes the padding in place -> the sum's input
    ("cb_vals_ready", 12, ttnn.uint16, 1),  # token: the reader finished the zero fill
    ("cb_pad_div", 13, ttnn.float32, 1),  # [token, k] values for the division
    ("cb_sums", 14, ttnn.float32, 1),  # row sums; the reader broadcasts column 0 in place -> the division's rhs
    ("cb_sums_ready", 15, ttnn.uint16, 1),  # token: the reader finished the broadcast
    ("cb_scores", 16, ttnn.bfloat16, 1),
    ("cb_stage", 17, ttnn.bfloat16, STAGE_PAGES),  # writer staging: 2 x 32 rows x 64 B, 64-B aligned inside
)
TOKEN_CBS = ("cb_vals_ready", "cb_sums_ready")
TOKEN_PAGE_BYTES = 32
UNPACK_TO_DEST_FP32 = ("cb_probs", "cb_vals_t", "cb_vals", "cb_pad_div", "cb_sums")
CB_INDEX = {name: index for name, index, _dtype, _pages in CBS}
READER_ARGS = ("logits_addr", "index_addr", "tile_row", "rows_in_tile", "token_mask")
COMPUTE_ARGS = ("pass_mask", "token_mask")
WRITER_ARGS = ("scores_addr", "indices_addr", "tile_row", "rows_in_tile", "token_mask")


_INDEX_TEMPLATES: dict[int, object] = {}


def router_tail_prepare(mesh):
    """The pre-transposed index tiles the top-k sorts alongside the values: tile ``w`` holds ``w*32+k`` in row ``k``.

    One uint32 TILE tensor ``[1, 1, 32, 512]`` in DRAM, allocated once per mesh (call before trace capture)."""

    key = id(mesh)
    if key not in _INDEX_TEMPLATES:
        placement.free_rectangle(mesh, *RECTANGLE)  # the placement's device reads, memoized before any capture
        k = torch.arange(fp.TILE, dtype=torch.int32).reshape(fp.TILE, 1)
        tile_base = (torch.arange(EXPERTS, dtype=torch.int32) // fp.TILE * fp.TILE).reshape(1, EXPERTS)
        template = (tile_base + k).reshape(1, 1, fp.TILE, EXPERTS)
        _INDEX_TEMPLATES[key] = ttnn.from_torch(
            template, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    return _INDEX_TEMPLATES[key]


PAR_FOLDS = 4
PAR_CBS = (("cb_mk", 18, ttnn.float32), ("cb_mi", 19, ttnn.uint32))  # scratch pages of the fold results


def lanes_plan(rows: int, pass_tokens=None) -> list[tuple[int, int]]:
    """``(pass_mask, token_mask)`` per core for ``rows`` live tokens: one core per sort pass holding a live token."""

    pass_tokens = PASS_TOKENS if pass_tokens is None else pass_tokens
    if not 1 <= rows <= fp.TILE:
        raise ValueError(f"router tail lanes: rows must be 1..{fp.TILE}, got {rows}")
    plan = []
    for p, tokens in enumerate(pass_tokens):
        owned = [t for t in range(rows) if t in tokens]
        if owned:
            plan.append((1 << p, sum(1 << t for t in owned)))
    return plan


def _core_plan(rows: int) -> list[tuple[int, int, int]]:
    """``(tile_row, pass_mask, token_mask)`` per core of the one tile."""

    return [(0, pass_mask, token_mask) for pass_mask, token_mask in lanes_plan(rows)]


def lane_cores(rectangle: "ttnn.CoreRange", count: int) -> list["ttnn.CoreCoord"]:
    """The ``count`` lane cores of the form: the first ``count`` cores of the rectangle's first row."""

    width = rectangle.end.x - rectangle.start.x + 1
    if not 1 <= count <= width:
        raise ValueError(f"router tail needs {count} lane cores, the rectangle is {width} wide")
    return [ttnn.CoreCoord(rectangle.start.x + i, rectangle.start.y) for i in range(count)]


def program_parts(
    logits, index_template, scores, indices, *, rows: int, top_k: int, rectangle=None, sem_base: int = 0
) -> tuple[list, list, list]:
    """``(kernels, cbs, semaphores)`` of the top-k program on the lane cores of ``rectangle``, for a hosting program.

    The standalone program is ``fp.program_descriptor(*program_parts(...))``; ``sem_base`` is unused (no semaphores)."""

    plan = _core_plan(rows)
    if rectangle is None:
        rectangle = placement.free_rectangle(logits.device(), *RECTANGLE)
    cores = lane_cores(rectangle, len(plan))
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    named = [(name, index) for name, index, _dtype, _pages in CBS] + [
        ("Wt", WIDTH_TILES),
        ("top_k", top_k),
        ("stage_pages", STAGE_PAGES),
    ]
    cbs = [
        fp.cb_descriptor(
            index,
            logits.dtype if name == "cb_in0" else dtype,
            TOKEN_PAGE_BYTES if name in TOKEN_CBS else fp.TILE_BYTES[logits.dtype if name == "cb_in0" else dtype],
            pages,
            grid,
        )
        for name, index, dtype, pages in CBS
    ]
    # the lane form's sort is the 1-row form's fold / merge comparator tree: the fold results' scratch pages, one per
    # fold (keys fp32, indices uint32 like cb_index)
    cbs += [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], PAR_FOLDS, grid) for _n, index, dtype in PAR_CBS]
    named += [(name, index) for name, index, _dtype in PAR_CBS]

    def per_core(args_of):
        return [
            (core, args_of(tile_row, min(fp.TILE, rows - tile_row * fp.TILE), pass_mask, token_mask))
            for core, (tile_row, pass_mask, token_mask) in zip(cores, plan)
        ]

    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64  # one per circular buffer of the runtime (64)
    for name in UNPACK_TO_DEST_FP32:
        modes[CB_INDEX[name]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[PAR_CBS[0][1]] = ttnn.UnpackToDestMode.UnpackToDestFp32  # the keys' reload copy is exact fp32
    compute_config.unpack_to_dest_mode = modes

    def kernel(source, compile_time_args, runtime_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[int(a) for a in compile_time_args],
            named_compile_time_args=named,
            runtime_args=runtime_args,
            config=config,
        )

    reader = kernel(
        KERNELS["reader"],
        fp.accessor_args(logits) + fp.accessor_args(index_template),
        per_core(lambda t, r, _p, m: [logits.buffer_address(), index_template.buffer_address(), t, r, m]),
        ttnn.ReaderConfigDescriptor(),
    )
    writer = kernel(
        KERNELS["writer"],
        fp.accessor_args(scores) + fp.accessor_args(indices),
        per_core(lambda t, r, _p, m: [scores.buffer_address(), indices.buffer_address(), t, r, m]),
        ttnn.WriterConfigDescriptor(),
    )
    compute = kernel(KERNELS["compute"], [], per_core(lambda _t, _r, p, m: [p, m]), compute_config)
    compute.defines = [("FRT_PAR", "1")]  # the lane form's sort is the 1-row form's fold / merge comparator tree
    del sem_base  # no program-local semaphores in this form
    return [reader, writer, compute], cbs, []


def router_tail_program(
    logits, index_template, scores, indices, *, rows: int, top_k: int, rectangle=None
) -> "ttnn.ProgramDescriptor":
    kernels, cbs, semaphores = program_parts(
        logits, index_template, scores, indices, rows=rows, top_k=top_k, rectangle=rectangle
    )
    return fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores)


def router_tail_into(logits, scores, indices, *, top_k: int = TOP_K):
    """The sort form into pre-allocated ROW_MAJOR ``scores`` (bf16) and ``indices`` (uint16) in any memory layout."""

    rows = _rows_of(logits)
    _check_outputs(scores, indices, rows, top_k)
    index_template = router_tail_prepare(logits.device())
    fp.run_program(
        [logits, index_template, scores, indices],
        router_tail_program(logits, index_template, scores, indices, rows=rows, top_k=top_k),
    )
    return scores, indices
