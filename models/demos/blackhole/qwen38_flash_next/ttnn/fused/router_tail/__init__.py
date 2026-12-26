# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``router_tail``: the MoE router tail as one program.  fp32 or bf16 logits ``[1, 1, rows, 512]`` (TILE, DRAM) ->
ROW_MAJOR bf16 scores and uint16 indices ``[1, 1, rows, top_k]`` (any memory layout): the routing of
``Qwen38TTNNMoE._route``, softmax -> top-k -> renormalize over the top k.

``rows`` 1..32, one tile. Each token row gets a group of cores of the placement rectangle (``GROUPS``: 8 for one row,
down to 1 past 10 rows, round robin past 20); core ``slot`` of a group scans 16 / group of the 16 logit tiles for their
top_k with a scalar scan (``kernels/router_select.h``: descending, equal values by ascending expert, NaN first, as
torch's stable sort), the helpers send their lists to the group's leader, which merges them; the leader's compute takes
softmax over those k logits, which is the chain's softmax over all experts renormalized over the top k. Not bitwise against the chain: the selection order of equal logits is defined
here and the weights skip the 512-wide sum, so the model's accept rule is tier 2 (end to end within tolerance).

TP=4 runs this scan; at other TP sizes the calls go to the bitwise sort form (``sort_form.py``).
"""

from __future__ import annotations

import torch

import ttnn

from ...contracts import TP_SIZE
from .. import placement
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, GateSpec, register

NAME = "router_tail"
EXPERTS = 512
WIDTH_TILES = EXPERTS // fp.TILE
TOP_K = 10
STAGE_PAGES = 4  # 8 KB of bf16 tile pages for the writer's two 2 KB row stages plus alignment
KERNELS = {name: fp.kernel_source(NAME, f"{name}_router_tail.cpp") for name in ("reader", "compute", "writer")}
SELECT_HEADER = fp.kernel_source(NAME, "router_select.h")
# The rectangle the top-k asks placement.free_rectangle for; its cores in row-major order take the token rows, so the
# top-k lands on the same cores standalone and hosted by the MoE dense composite.
RECTANGLE = (4, 5)
# Cores per token row by row count: a scan of 512 / group values per core against a merge of group x top_k candidates.
GROUPS = (8, 4, 2, 1)

# Circular buffers: (name, index, dtype, pages); names are the kernels' named compile-time args. cb_in0 takes the logits'
# dtype; the CBs of UNPACK_TO_DEST_FP32 unpack straight into the 32-bit dest (the shift subtraction is exact in fp32).
CBS = (
    ("cb_in0", 0, ttnn.float32, WIDTH_TILES),  # the reader's staging of the logits row tiles
    ("cb_sum_scaler", 1, ttnn.float32, 1),
    ("cb_top", 2, ttnn.float32, 1),  # row r: the top_k logits, then -1e30
    ("cb_shift", 3, ttnn.float32, 1),  # row r: the largest logit in every column
    ("cb_exps", 4, ttnn.float32, 1),
    ("cb_recip", 5, ttnn.float32, 1),
    ("cb_idx_t", 6, ttnn.uint32, 1),  # [k, token] experts
    ("cb_scores", 7, ttnn.bfloat16, 1),  # [token, k] weights
    ("cb_stage", 8, ttnn.bfloat16, STAGE_PAGES),  # writer staging: 2 x 32 rows x 64 B, 64-B aligned inside
    ("cb_cand", 9, ttnn.uint32, 1),  # the group's top_k lists (values, experts) by slot, at one address on every core
)
UNPACK_TO_DEST_FP32 = ("cb_top", "cb_shift")
CB_INDEX = {name: index for name, index, _dtype, _pages in CBS}
READER_ARGS = ("logits_addr", "tile_row", "rows_in_tile", "token_mask")
WRITER_ARGS = ("scores_addr", "indices_addr", "tile_row", "rows_in_tile", "token_mask")


def _compute_kernel_config(logits):
    return ttnn.init_device_compute_kernel_config(
        logits.device().arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _rows_of(logits) -> int:
    shape = tuple(int(v) for v in logits.shape)
    rows = shape[-2] if len(shape) == 4 else 0
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[3] != EXPERTS or not 1 <= rows <= fp.TILE:
        raise ValueError(f"router tail logits must be [1, 1, rows (1..{fp.TILE}), {EXPERTS}], got {list(shape)}")
    if logits.dtype not in (ttnn.float32, ttnn.bfloat16) or logits.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"router tail logits must be fp32 or bf16 TILE, got {logits.dtype} {logits.layout}")
    return rows


def router_tail_prepare(mesh) -> None:
    """The placement's and the NoC map's device reads, memoized per mesh (call before trace capture)."""

    from .. import gr_read
    from . import sort_form

    if TP_SIZE != 4:
        sort_form.router_tail_prepare(mesh)
        return
    placement.free_rectangle(mesh, *RECTANGLE)
    gr_read.noc_map(mesh)


def group_plan(rows: int, cores: int) -> list[tuple[int, int]]:
    """``(token_mask, group)`` per leader, in core order: one row per group of ``group`` cores (the largest of
    ``GROUPS`` that fits ``rows`` groups in ``cores``), else group 1 with row t on core t % cores."""

    if not 1 <= rows <= fp.TILE:
        raise ValueError(f"router tail: rows must be 1..{fp.TILE}, got {rows}")
    group = next(g for g in GROUPS if g * rows <= cores or g == 1)
    if group > 1:
        return [(1 << t, group) for t in range(rows)]
    masks = [0] * min(rows, cores)
    for t in range(rows):
        masks[t % cores] |= 1 << t
    return [(mask, 1) for mask in masks]


def rectangle_cores(rectangle: "ttnn.CoreRange") -> list["ttnn.CoreCoord"]:
    return [
        ttnn.CoreCoord(x, y)
        for y in range(rectangle.start.y, rectangle.end.y + 1)
        for x in range(rectangle.start.x, rectangle.end.x + 1)
    ]


def program_parts(
    logits, scores, indices, *, rows: int, top_k: int, rectangle=None, sem_base: int = 0
) -> tuple[list, list, list]:
    """``(kernels, cbs, semaphores)`` of the top-k program on ``rectangle``'s cores, for a hosting program.

    The standalone program is ``fp.program_descriptor(*program_parts(...))``; ``sem_base`` is the group semaphore's id.
    """

    from .. import gr_read

    if rectangle is None:
        rectangle = placement.free_rectangle(logits.device(), *RECTANGLE)
    noc = gr_read.noc_map(logits.device())
    available = rectangle_cores(rectangle)
    rows_in_tile = min(fp.TILE, rows)
    # reader runtime args per core: logits, tile row, rows, token mask, first tile, tiles, group, slot, leader NoC x, y
    reader_args, leaders, leader_masks, at = [], [], [], 0
    for mask, group in group_plan(rows, len(available)):
        members = available[at : at + group]
        at += group
        lx, ly = noc[(members[0].x, members[0].y)]
        tiles = WIDTH_TILES // group
        for slot, core in enumerate(members):
            reader_args.append(
                (core, [logits.buffer_address(), 0, rows_in_tile, mask, slot * tiles, tiles, group, slot, lx, ly])
            )
        leaders.append(members[0])
        leader_masks.append(mask)
    cores = [core for core, _args in reader_args]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])
    leader_grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in leaders])
    named = [(name, index) for name, index, _dtype, _pages in CBS] + [
        ("Wt", WIDTH_TILES),
        ("top_k", top_k),
        ("stage_pages", STAGE_PAGES),
        ("logit_bytes", fp.ELEMENT_BYTES[logits.dtype]),
        ("sem_cand", sem_base),
    ]
    cbs = [
        fp.cb_descriptor(
            index,
            logits.dtype if name == "cb_in0" else dtype,
            fp.TILE_BYTES[logits.dtype if name == "cb_in0" else dtype],
            pages,
            grid,
        )
        for name, index, dtype, pages in CBS
    ]
    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64  # one per circular buffer of the runtime (64)
    for name in UNPACK_TO_DEST_FP32:
        modes[CB_INDEX[name]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_config.unpack_to_dest_mode = modes

    def kernel(source, compile_time_args, runtime_args, config, core_ranges):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_ranges,
            compile_time_args=[int(a) for a in compile_time_args],
            named_compile_time_args=named,
            runtime_args=runtime_args,
            config=config,
        )

    reader = kernel(KERNELS["reader"], fp.accessor_args(logits), reader_args, ttnn.ReaderConfigDescriptor(), grid)
    writer = kernel(
        KERNELS["writer"],
        fp.accessor_args(scores) + fp.accessor_args(indices),
        [
            (core, [scores.buffer_address(), indices.buffer_address(), 0, rows_in_tile, mask])
            for core, mask in zip(leaders, leader_masks)
        ],
        ttnn.WriterConfigDescriptor(),
        leader_grid,
    )
    compute = kernel(KERNELS["compute"], [], [(core, []) for core in leaders], compute_config, leader_grid)
    return [reader, writer, compute], cbs, [fp.semaphore_descriptor(sem_base, grid)]


def router_tail_program(logits, scores, indices, *, rows: int, top_k: int, rectangle=None) -> "ttnn.ProgramDescriptor":
    kernels, cbs, semaphores = program_parts(logits, scores, indices, rows=rows, top_k=top_k, rectangle=rectangle)
    return fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores)


def _check_outputs(scores, indices, rows: int, top_k: int) -> None:
    if not 1 <= top_k <= 16:
        raise ValueError(f"router tail top_k must be 1..16 (one face of the [k, token] tile), got {top_k}")
    for name, tensor, dtype in (("scores", scores, ttnn.bfloat16), ("indices", indices, ttnn.uint16)):
        shape = tuple(int(v) for v in tensor.shape)
        if (
            shape[-2:] != (rows, top_k)
            or any(v != 1 for v in shape[:-2])
            or tensor.dtype != dtype
            or tensor.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError(
                f"router tail {name} output must be ROW_MAJOR {dtype} [.., {rows}, {top_k}], got {list(shape)} {tensor.dtype}"
            )


def router_tail(logits, *, top_k: int = TOP_K, compute_kernel_config=None, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """``(scores, indices)`` ROW_MAJOR bf16 / uint16 ``[1, 1, rows, top_k]``."""

    rows = _rows_of(logits)
    mesh = logits.device()
    scores = fp.allocate((1, 1, rows, top_k), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    indices = fp.allocate((1, 1, rows, top_k), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    return router_tail_into(logits, scores, indices, top_k=top_k)


def router_tail_into(logits, scores, indices, *, top_k: int = TOP_K):
    """``router_tail`` into pre-allocated ROW_MAJOR ``scores`` (bf16) and ``indices`` (uint16) in any memory layout."""

    from . import sort_form

    rows = _rows_of(logits)
    if TP_SIZE != 4:
        return sort_form.router_tail_into(logits, scores, indices, top_k=top_k)
    _check_outputs(scores, indices, rows, top_k)
    router_tail_prepare(logits.device())
    fp.run_program(
        [logits, scores, indices],
        router_tail_program(logits, scores, indices, rows=rows, top_k=top_k),
    )
    return scores, indices


def router_tail_composed(
    logits, *, top_k: int = TOP_K, compute_kernel_config=None, memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """The composed chain, op for op as ``Qwen38TTNNMoE._route`` issues it for one row tile."""

    _rows_of(logits)
    compute_config = _compute_kernel_config(logits) if compute_kernel_config is None else compute_kernel_config
    l1 = ttnn.L1_MEMORY_CONFIG
    probabilities = ttnn.softmax(
        logits, dim=-1, numeric_stable=True, memory_config=l1, compute_kernel_config=compute_config
    )
    scores, indices = ttnn.topk(probabilities, k=top_k, dim=-1, largest=True, sorted=True, memory_config=l1)
    ttnn.deallocate(probabilities)
    denominator = ttnn.sum(scores, dim=-1, keepdim=True, memory_config=l1, compute_kernel_config=compute_config)
    normalized_fp32 = ttnn.div(scores, denominator, memory_config=l1)
    ttnn.deallocate(scores)
    ttnn.deallocate(denominator)
    normalized = ttnn.typecast(normalized_fp32, ttnn.bfloat16, memory_config=l1)
    ttnn.deallocate(normalized_fp32)
    scores_rm = ttnn.to_layout(normalized, ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config)
    indices_rm = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config)
    ttnn.deallocate(normalized)
    ttnn.deallocate(indices)
    if indices_rm.dtype != ttnn.uint16:
        converted = ttnn.typecast(indices_rm, ttnn.uint16, memory_config=memory_config)
        ttnn.deallocate(indices_rm)
        indices_rm = converted
    return scores_rm, indices_rm


def routing_table(result) -> torch.Tensor:
    """``[rows, 2 * top_k]`` fp32: the bf16 scores widened, then the indices; bitwise-comparable as fp32 bits."""

    scores, indices = result
    k = int(scores.shape[-1])
    return torch.cat(
        [ttnn.to_torch(scores).reshape(-1, k).float(), ttnn.to_torch(indices).reshape(-1, k).to(torch.int64).float()],
        dim=-1,
    )


def _gate_inputs(mesh, capture, positions, layer):
    index = [capture["positions"].index(p) for p in positions]
    logits = capture["router_logits"][index, layer].float().reshape(1, 1, len(positions), EXPERTS)
    return {
        "logits": ttnn.from_torch(
            logits, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    }


def _gate_reference(oracle, positions, layer):
    index = [oracle["positions"].index(p) for p in positions]
    scores = oracle["router_scores"][index, layer].to(torch.bfloat16).float()
    indices = oracle["router_indices"][index, layer].to(torch.int64).float()
    return torch.cat([scores, indices], dim=-1)


register(
    FusedKernel(
        name=NAME,
        replaces="softmax, topk, fill padding, sum, div, typecast bf16, to_layout x2, typecast uint16 (the 12-program router tail per layer)",
        tolerance=COMPONENT,
        fused=router_tail,
        composed=router_tail_composed,
        component_proof="the selected experts equal a stable descending sort of the logits and the weights the softmax "
        "over them, against the CPU on bf16 and fp32 logits (tests/test_router_tail_device.py); the model's tier-2 gate",
        gate=GateSpec(inputs=_gate_inputs, output=routing_table, reference=_gate_reference, layers=tuple(range(48))),
    )
)
