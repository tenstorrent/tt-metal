# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Plan and ProgramDescriptor of g6_concat (op_design.md: Blocking Model, Work Distribution).

The output is split by page: core i of the row-major core order owns a contiguous output page range
and walks it in blocks of block_pages pages. A reader fills cb_output_pages (page_copy: one input
page per output page; page_copy_row_major: the same with page = stick; row_gather: row-range reads
assembled in place) and the shared writer stores the block. No compute kernel: values never pass
through DEST.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
PAGE_READER_SOURCE = KERNEL_DIR / "g6_concat_page_reader.cpp"
GATHER_READER_SOURCE = KERNEL_DIR / "g6_concat_gather_reader.cpp"
WRITER_SOURCE = KERNEL_DIR / "g6_concat_writer.cpp"
DUAL_ENGINE_SOURCE = KERNEL_DIR / "g6_concat_dual_engine.cpp"

# --- Blocking knobs (single source of truth; everything below derives from them) -----------------
# L1 cap of one block. block_pages = min(pages of the most-loaded core, BLOCK_BYTES_CAP // page_bytes).
BLOCK_BYTES_CAP = 128 * 1024
# Blocks held by cb_output_pages: the reader fills block i+1 while the writer stores block i.
OUTPUT_PAGES_DEPTH = 2
# A tile row with v valid rows, v <= TRIM_ROWS_MAX, moves only rows [0, v). bfloat8_b keeps its
# exponents in a page header, so its pages always move whole.
TRIM_ROWS_MAX = {ttnn.bfloat16: 16, ttnn.float32: 16, ttnn.bfloat8_b: 0}
# Cores used: None = the whole compute grid; an int caps the row-major core count.
MAX_CORES = None
# Largest NoC transfer of a whole page in the page reader and the writer. A larger page moves as
# transfers of this size, swept piece-major over the block so consecutive transfers rotate DRAM
# banks (kernels/g6_concat_page_sweep.hpp). On p1 (fp32, 4096 B pages, DRAM-bound mixed read/write)
# 2048 measures 1.80 ms against 1.89 ms for whole pages; 1024 and smaller lose. bf16 and bfloat8_b
# pages are at most 2048 B, so they keep one transfer per page.
TRANSFER_BYTES_MAX = 2048
# Rotate every core's in-block issue order by core_index mod (DRAM banks) (catalog bank_stagger).
BANK_STAGGER = False
# Page reader blocks in flight under transaction ids: 0 = one block, retired by a full read barrier;
# T in 2..OUTPUT_PAGES_DEPTH = a ring of T blocks, the oldest retired by its own barrier
# (catalog trid_double_issue).
READ_TRIDS = 0
# Compile the kernels' stage zones (kernels/g6_concat_zones.hpp). Off by default: each zone costs ~50
# cycles per execution on the profiled clock.
DEVICE_ZONES = os.environ.get("G6_CONCAT_DEVICE_ZONES", "0") == "1"
# perf experiment dual_engine. A page-copy program whose every core holds one block runs
# kernels/g6_concat_dual_engine.cpp on both RISCs: each is an independent copy engine (read ->
# barrier -> write -> barrier on its own NoC) on a disjoint share, with no CB handoff. Multi-block
# programs keep the reader + writer pipeline.
DUAL_ENGINE = True
# Share of a core with >= 2 pages: "pages" = NCRISC takes the first ceil(n/2) whole pages, BRISC the
# rest; "bytes" = both take every page, NCRISC its first part, BRISC its second. A one-page core
# always splits bytes.
DUAL_SPLIT = "pages"
# Diagnostic: one engine (BRISC) copies the whole range, NCRISC runs nothing. Isolates "no CB
# handoff" from "two RISCs in parallel".
DUAL_SOLO = False
# False: each engine on its own RISC's NoC (dedicated mode). True: DM_DYNAMIC_NOC, every engine reads
# on NOC0 and writes on NOC1 (the baseline's direction per traffic type).
DUAL_CROSS_NOC = False


def blocking_knobs():
    """Every knob above shapes the program, so all of them belong in the program-cache key."""
    trim = tuple(sorted((str(dtype), rows) for dtype, rows in TRIM_ROWS_MAX.items()))
    return (
        BLOCK_BYTES_CAP,
        OUTPUT_PAGES_DEPTH,
        trim,
        MAX_CORES,
        TRANSFER_BYTES_MAX,
        BANK_STAGGER,
        READ_TRIDS,
        DEVICE_ZONES,
        DUAL_ENGINE,
        DUAL_SPLIT,
        DUAL_SOLO,
        DUAL_CROSS_NOC,
    )


# --- Mechanism caps --------------------------------------------------------------------------------
# Two common runtime words per input share the 341-word per-kernel runtime-arg space; the per-input
# L1 placement mask is two CT words (32 inputs each).
K_MAX = 64
PLACEMENT_MASK_WORDS = 2
# L1 the model leaves to the op on every core (BB-05).
L1_OP_BUDGET = 1347776

TILE_DIM = 32
FACE_DIM = 16

CB_OUTPUT_PAGES = 0
CB_GATHER_STAGING = 1

# Common runtime arg layouts; each mirrors the CRTA_* constants of its kernel.
PAGE_READER_COMMON_FIRST_INPUT = 5  # block_pages, out_wt, out_ht, last_row_valid_rows, K, then (base, C_k)*
GATHER_READER_COMMON_FIRST_INPUT = 5  # block_pages, out_wt, out_ht, out_rows, K, then (base, n_k)*
WRITER_COMMON_OUTPUT_BASE = 0  # output base, block_pages, out_wt, out_ht, last_row_valid_rows
DUAL_COMMON_OUTPUT_BASE = 4  # out_wt, out_ht, last_row_valid_rows, K, output base, then (base, C_k)*
DUAL_COMMON_FIRST_INPUT = 5
PART_WHOLE, PART_LO, PART_HI = 0, 1, 2
COMMON_WORDS_PER_INPUT = 2


def ct(x):
    """Tile count of a dim (per image)."""
    return (x + TILE_DIM - 1) // TILE_DIM


def canonical_dim(dim, rank):
    return dim + rank if dim < 0 else dim


# Regimes served by the page reader: one input page per output page.
PAGE_COPY_REGIMES = ("page_copy", "page_copy_row_major")


def select_regime(shapes, d, layout):
    r = len(shapes[0])
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        # d == r-1 cuts inside a stick (stick_gather_row_major), which validate() excludes.
        assert d != r - 1, "ROW_MAJOR joins along the last dim need stick_gather_row_major"
        return "page_copy_row_major"
    if d == r - 2:
        offset = 0
        for shape in shapes[:-1]:
            offset += shape[d]
            if offset % TILE_DIM != 0:
                return "row_gather"
    return "page_copy"


def page_copy_address_map(shapes, d, layout):
    """(O, [C_k]): output page o*C + Coff_k + c' is input k's page o*C_k + c'."""
    r = len(shapes[0])
    s0 = shapes[0]
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        # Page = stick: every dim but the last is untiled, and d <= r-2.
        outer = math.prod(s0[:d])
        per_slice = [s[d] * math.prod(s0[d + 1 : r - 1]) for s in shapes]
    elif d <= r - 3:
        outer = math.prod(s0[:d])
        per_slice = [s[d] * math.prod(s0[d + 1 : r - 2]) * ct(s0[r - 2]) * ct(s0[r - 1]) for s in shapes]
    elif d == r - 2:
        outer = math.prod(s0[: r - 2])
        per_slice = [ct(s[d]) * ct(s0[r - 1]) for s in shapes]
    else:
        outer = math.prod(s0[: r - 2]) * ct(s0[r - 2])
        per_slice = [ct(s[d]) for s in shapes]
    return outer, per_slice


@dataclass
class CoreWork:
    core: ttnn.CoreCoord
    start_page: int
    num_pages: int


@dataclass
class G6ConcatPlan:
    regime: str
    shapes: list
    d: int
    out_shape: list
    dtype: object
    page_bytes: int
    face_row_bytes: int
    trim_rows_max: int
    out_wt: int
    out_ht: int
    out_rows: int
    last_row_valid_rows: int
    num_out_pages: int
    num_cores: int
    all_cores: object
    core_work: list
    block_pages: int
    depth: int
    transfer_bytes: int
    bank_stagger: bool
    num_dram_banks: int
    read_trids: int
    has_staging: bool
    cb_output_bytes: int
    cb_staging_bytes: int
    out_l1_per_bank: int
    l1_total: int
    pages_per_slice: list  # PAGE_COPY_REGIMES only: C_k
    num_slices: int  # PAGE_COPY_REGIMES only: O
    dual: bool = False  # dual-engine kernels (one-block page-copy programs)
    split_bytes: int = 0  # dual: byte split of a whole page (page_bytes when it cannot split)

    def report(self):
        role = f"{self.regime} reader+writer"
        return {
            "regime": self.regime,
            "num_cores": self.num_cores,
            "core_ranges": str(self.all_cores),
            "block_pages": self.block_pages,
            "depth": self.depth,
            "transfer_bytes": self.transfer_bytes,
            "bank_stagger": self.bank_stagger,
            "read_trids": self.read_trids,
            "cb_output_pages_bytes": self.cb_output_bytes,
            "cb_gather_staging_bytes": self.cb_staging_bytes,
            "out_l1_per_bank": self.out_l1_per_bank,
            "l1_total": self.l1_total,
            "cores": [
                {
                    "core": (w.core.x, w.core.y),
                    "role": role,
                    "pages": (w.start_page, w.start_page + w.num_pages),
                    "num_blocks": math.ceil(w.num_pages / self.block_pages),
                }
                for w in self.core_work
            ],
        }


def _core_assignment(device, num_out_pages):
    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    if MAX_CORES is None or MAX_CORES >= grid_cores:
        split = ttnn.split_work_to_cores(grid, num_out_pages, row_wise=True)
    else:
        allowed = ttnn.num_cores_to_corerangeset(MAX_CORES, grid, row_wise=True)
        split = ttnn.split_work_to_cores(allowed, num_out_pages, row_wise=True)
    num_cores, all_cores, group_1, group_2, pages_g1, pages_g2 = split
    cores = [(c, pages_g1) for c in ttnn.corerange_to_cores(group_1, row_wise=True)]
    if pages_g2 > 0:
        cores += [(c, pages_g2) for c in ttnn.corerange_to_cores(group_2, row_wise=True)]
    assert len(cores) == num_cores
    assert [(c.y, c.x) for c, _ in cores] == sorted((c.y, c.x) for c, _ in cores), "cores must be row-major"
    core_work = []
    start = 0
    for core, pages in cores:
        core_work.append(CoreWork(core, start, pages))
        start += pages
    assert start == num_out_pages
    return num_cores, all_cores, core_work, pages_g1


def build_plan(tensors, d, output_memory_config, device):
    shapes = [list(t.shape) for t in tensors]
    r = len(shapes[0])
    dtype = tensors[0].dtype
    layout = tensors[0].layout
    regime = select_regime(shapes, d, layout)

    out_shape = list(shapes[0])
    out_shape[d] = sum(s[d] for s in shapes)
    out_rows = out_shape[r - 2]

    # Every tensor's page (tile or stick) shares one aligned size, which is the CB slot stride and the
    # transfer size. It is a multiple of the DRAM read alignment, so every slot keeps the alignment of
    # the CB base: a stick is W * elem bytes with W % 32 == 0 (w_non_aligned is unsupported).
    page_bytes = tensors[0].buffer_aligned_page_size()
    assert all(t.buffer_aligned_page_size() == page_bytes for t in tensors), "inputs share one page size"
    assert page_bytes % ttnn.get_dram_alignment() == 0, f"page of {page_bytes} B breaks slot alignment"

    if layout == ttnn.ROW_MAJOR_LAYOUT:
        # A stick has no tile rows, so every page is whole: the row geometry degenerates to one page
        # per row with 32 valid rows, and trim_rows_max = 0 compiles trimming out of both kernels.
        out_ht, out_wt = 1, 1
        num_out_pages = math.prod(out_shape[: r - 1])
        last_row_valid_rows = TILE_DIM
        face_row_bytes = 0
        trim_rows_max = 0
    else:
        out_ht = ct(out_rows)
        out_wt = ct(out_shape[r - 1])
        num_out_pages = math.prod(out_shape[: r - 2]) * out_ht * out_wt
        last_row_valid_rows = out_rows - TILE_DIM * (out_ht - 1)
        face_row_bytes = FACE_DIM * (page_bytes // (TILE_DIM * TILE_DIM))
        trim_rows_max = TRIM_ROWS_MAX[dtype]

    num_slices, pages_per_slice = 0, []
    if regime in PAGE_COPY_REGIMES:
        num_slices, pages_per_slice = page_copy_address_map(shapes, d, layout)
        assert num_slices * sum(pages_per_slice) == num_out_pages
        if regime == "page_copy" and d == r - 2:
            # v of every input page equals v of its output page: only the last input may be partial.
            assert all(s[d] % TILE_DIM == 0 for s in shapes[:-1])
    else:
        assert dtype in (ttnn.bfloat16, ttnn.float32), "row_gather moves face rows; bfloat8_b needs row_gather_bfp8"

    num_cores, all_cores, core_work, pages_most_loaded_core = _core_assignment(device, num_out_pages)

    block_pages_cap = max(1, BLOCK_BYTES_CAP // page_bytes)
    block_pages = min(pages_most_loaded_core, block_pages_cap)
    # Every core is one block when the most-loaded one is: the dual-engine kernels need no ring.
    dual = DUAL_ENGINE and regime in PAGE_COPY_REGIMES and block_pages == pages_most_loaded_core
    dram_align = ttnn.get_dram_alignment()
    split_bytes = (page_bytes // 2) // dram_align * dram_align
    if split_bytes == 0:
        split_bytes = page_bytes

    # Splitting a page only pays when a sweep spans several pages (several banks); a one-page block
    # would issue its pieces back to back into one bank.
    transfer_bytes = min(page_bytes, TRANSFER_BYTES_MAX) if block_pages > 1 else page_bytes
    assert transfer_bytes % ttnn.get_dram_alignment() == 0, f"transfer of {transfer_bytes} B breaks read alignment"
    num_dram_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    read_trids = READ_TRIDS if regime in PAGE_COPY_REGIMES else 0
    assert read_trids == 0 or 2 <= read_trids <= OUTPUT_PAGES_DEPTH, "READ_TRIDS is 0 or 2..OUTPUT_PAGES_DEPTH"

    # L1 pieces are always read-aligned (16 B), so only DRAM inputs can need the staging mirror.
    any_dram_input = any(t.memory_config().buffer_type == ttnn.BufferType.DRAM for t in tensors)
    has_staging = regime == "row_gather" and any_dram_input and face_row_bytes % ttnn.get_dram_alignment() != 0

    cb_output_bytes = (1 if dual else OUTPUT_PAGES_DEPTH) * block_pages * page_bytes
    # One mirror slot per page of the block, plus one page of slack for the shift past the last slot.
    cb_staging_bytes = (block_pages + 1) * page_bytes if has_staging else 0
    # An L1 output shares every bank's L1 with the CBs (BB-05).
    out_l1_per_bank = 0
    if output_memory_config.buffer_type == ttnn.BufferType.L1:
        num_l1_banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
        out_l1_per_bank = math.ceil(num_out_pages / num_l1_banks) * page_bytes
    l1_total = cb_output_bytes + cb_staging_bytes + out_l1_per_bank
    if l1_total > L1_OP_BUDGET:
        raise RuntimeError(f"g6_concat: {l1_total} B of L1 per core exceeds the op budget of {L1_OP_BUDGET} B")

    return G6ConcatPlan(
        regime=regime,
        shapes=shapes,
        d=d,
        out_shape=out_shape,
        dtype=dtype,
        page_bytes=page_bytes,
        face_row_bytes=face_row_bytes,
        trim_rows_max=trim_rows_max,
        out_wt=out_wt,
        out_ht=out_ht,
        out_rows=out_rows,
        last_row_valid_rows=last_row_valid_rows,
        num_out_pages=num_out_pages,
        num_cores=num_cores,
        all_cores=all_cores,
        core_work=core_work,
        block_pages=block_pages,
        depth=OUTPUT_PAGES_DEPTH,
        transfer_bytes=transfer_bytes,
        bank_stagger=BANK_STAGGER,
        num_dram_banks=num_dram_banks,
        read_trids=read_trids,
        has_staging=has_staging,
        cb_output_bytes=cb_output_bytes,
        cb_staging_bytes=cb_staging_bytes,
        out_l1_per_bank=out_l1_per_bank,
        l1_total=l1_total,
        pages_per_slice=pages_per_slice,
        num_slices=num_slices,
        dual=dual,
        split_bytes=split_bytes,
    )


def _page_copy_start_cursor(plan, start_page):
    total_per_slice = sum(plan.pages_per_slice)
    slice_idx, page_in_slice = divmod(start_page, total_per_slice)
    for input_idx, pages in enumerate(plan.pages_per_slice):
        if page_in_slice < pages:
            return slice_idx, input_idx, page_in_slice
        page_in_slice -= pages
    raise AssertionError("start page outside the output")


def _reader_common_args(plan, tensors):
    if plan.regime in PAGE_COPY_REGIMES:
        args = [plan.block_pages, plan.out_wt, plan.out_ht, plan.last_row_valid_rows, len(tensors)]
        assert len(args) == PAGE_READER_COMMON_FIRST_INPUT
        for t, pages in zip(tensors, plan.pages_per_slice):
            args += [t.buffer_address(), pages]
    else:
        args = [plan.block_pages, plan.out_wt, plan.out_ht, plan.out_rows, len(tensors)]
        assert len(args) == GATHER_READER_COMMON_FIRST_INPUT
        for t, shape in zip(tensors, plan.shapes):
            args += [t.buffer_address(), shape[plan.d]]
    return args


def _writer_common_args(plan, output):
    args = [output.buffer_address(), plan.block_pages, plan.out_wt, plan.out_ht, plan.last_row_valid_rows]
    assert args[WRITER_COMMON_OUTPUT_BASE] == output.buffer_address()
    return args


def reader_address_slots(plan, num_inputs):
    first = PAGE_READER_COMMON_FIRST_INPUT if plan.regime in PAGE_COPY_REGIMES else GATHER_READER_COMMON_FIRST_INPUT
    return [first + k * COMMON_WORDS_PER_INPUT for k in range(num_inputs)]


@dataclass
class G6ConcatProgram:
    plan: G6ConcatPlan
    descriptor: ttnn.ProgramDescriptor
    reader: ttnn.KernelDescriptor
    writer: ttnn.KernelDescriptor
    reader_common_args: list
    writer_common_args: list

    def bind(self, tensors, output):
        """Rewrite the buffer addresses (the only call-dependent values) into the common runtime args."""
        if self.plan.dual:
            kernels = [k for k in (self.reader, self.writer) if k is not None]
            for args in (self.reader_common_args, self.writer_common_args):
                if args is None:
                    continue
                for k, t in enumerate(tensors):
                    args[DUAL_COMMON_FIRST_INPUT + k * COMMON_WORDS_PER_INPUT] = t.buffer_address()
                args[DUAL_COMMON_OUTPUT_BASE] = output.buffer_address()
            if self.reader is not None:
                self.reader.common_runtime_args = self.reader_common_args
            if self.writer is not None:
                self.writer.common_runtime_args = self.writer_common_args
            self.descriptor.kernels = kernels
            return self.descriptor
        for slot, t in zip(reader_address_slots(self.plan, len(tensors)), tensors):
            self.reader_common_args[slot] = t.buffer_address()
        self.writer_common_args[WRITER_COMMON_OUTPUT_BASE] = output.buffer_address()
        self.reader.common_runtime_args = self.reader_common_args
        self.writer.common_runtime_args = self.writer_common_args
        self.descriptor.kernels = [self.reader, self.writer]
        return self.descriptor


def input_placement_ct_args(tensors):
    """[l1_mask_lo, l1_mask_hi, *dram_accessor_ct, *l1_accessor_ct] (g6_concat_input_placement.hpp).

    Bit k of the mask is set when input k is in L1. A buffer type no input uses repeats the other
    type's accessor args, which tells the kernel that type is absent.
    """
    assert len(tensors) <= 32 * PLACEMENT_MASK_WORDS
    by_type = {}
    mask = 0
    for k, t in enumerate(tensors):
        buffer_type = t.memory_config().buffer_type
        assert buffer_type in (ttnn.BufferType.DRAM, ttnn.BufferType.L1)
        accessor_ct = ttnn.TensorAccessorArgs(t).get_compile_time_args()
        assert by_type.setdefault(buffer_type, accessor_ct) == accessor_ct, "inputs share page size and layout"
        if buffer_type == ttnn.BufferType.L1:
            mask |= 1 << k
    dram_ct = by_type.get(ttnn.BufferType.DRAM, by_type.get(ttnn.BufferType.L1))
    l1_ct = by_type.get(ttnn.BufferType.L1, dram_ct)
    mask_words = [(mask >> (32 * w)) & 0xFFFFFFFF for w in range(PLACEMENT_MASK_WORDS)]
    return mask_words + dram_ct + l1_ct


def _dual_common_args(plan, tensors, output):
    args = [plan.out_wt, plan.out_ht, plan.last_row_valid_rows, len(tensors), output.buffer_address()]
    assert len(args) == DUAL_COMMON_FIRST_INPUT
    for t, pages in zip(tensors, plan.pages_per_slice):
        args += [t.buffer_address(), pages]
    return args


def _dual_engine_shares(plan, work):
    """[(start_page, num_pages, part, slot0)] of NCRISC and BRISC on one core."""
    s, n = work.start_page, work.num_pages
    if DUAL_SOLO:
        return [(s, 0, PART_WHOLE, 0), (s, n, PART_WHOLE, 0)]
    if n >= 2 and DUAL_SPLIT == "pages":
        m = (n + 1) // 2
        return [(s, m, PART_WHOLE, 0), (s + m, n - m, PART_WHOLE, m)]
    assert DUAL_SPLIT in ("pages", "bytes")
    if plan.split_bytes == plan.page_bytes and plan.trim_rows_max == 0:
        # A page too small to split moves whole on one engine.
        return [(s, n, PART_WHOLE, 0), (s, 0, PART_WHOLE, 0)]
    return [(s, n, PART_LO, 0), (s, n, PART_HI, 0)]


def _build_dual_program(plan, tensors, output, program_hash):
    rts = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
    active = [False, False]
    for work in plan.core_work:
        x, y = work.core.x, work.core.y
        for e, (start, count, part, slot0) in enumerate(_dual_engine_shares(plan, work)):
            cursor = _page_copy_start_cursor(plan, start) if count > 0 else (0, 0, 0)
            rts[e][x][y] = [start, count, *cursor, part, slot0]
            active[e] = active[e] or count > 0
    ct_args = [
        CB_OUTPUT_PAGES,
        plan.page_bytes,
        plan.face_row_bytes,
        plan.trim_rows_max,
        plan.transfer_bytes,
        plan.split_bytes,
        int(DUAL_CROSS_NOC),
    ]
    ct_args += input_placement_ct_args(tensors)
    ct_args += ttnn.TensorAccessorArgs(output).get_compile_time_args()
    defines = [("G6C_DEVICE_ZONES", "1")] if DEVICE_ZONES else []
    common = [_dual_common_args(plan, tensors, output) if a else None for a in active]
    if DUAL_CROSS_NOC:
        configs = [
            ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
            ),
            ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
            ),
        ]
    else:
        configs = [ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(DUAL_ENGINE_SOURCE),
            core_ranges=plan.all_cores,
            compile_time_args=ct_args,
            runtime_args=rts[e],
            common_runtime_args=common[e],
            defines=defines,
            config=configs[e],
        )
        if active[e]
        else None
        for e in range(2)
    ]
    cbs = [
        ttnn.CBDescriptor(
            total_size=plan.cb_output_bytes,
            core_ranges=plan.all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTPUT_PAGES, data_format=plan.dtype, page_size=plan.page_bytes)
            ],
        )
    ]
    descriptor = ttnn.ProgramDescriptor(kernels=[k for k in kernels if k is not None], semaphores=[], cbs=cbs)
    descriptor.custom_program_hash = program_hash
    return G6ConcatProgram(plan, descriptor, kernels[0], kernels[1], common[0], common[1])


def build_program(plan, tensors, output, program_hash):
    assert output.buffer_num_pages() == plan.num_out_pages
    assert output.buffer_aligned_page_size() == plan.page_bytes
    if plan.dual:
        return _build_dual_program(plan, tensors, output, program_hash)

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for core_idx, work in enumerate(plan.core_work):
        x, y = work.core.x, work.core.y
        stagger = core_idx % plan.num_dram_banks if plan.bank_stagger else 0
        if plan.regime in PAGE_COPY_REGIMES:
            slice_idx, input_idx, page_in_slice = _page_copy_start_cursor(plan, work.start_page)
            reader_rt[x][y] = [work.start_page, work.num_pages, slice_idx, input_idx, page_in_slice, stagger]
        else:
            reader_rt[x][y] = [work.start_page, work.num_pages]
        writer_rt[x][y] = [work.start_page, work.num_pages, stagger]

    if plan.regime in PAGE_COPY_REGIMES:
        reader_source = PAGE_READER_SOURCE
        reader_ct = [
            CB_OUTPUT_PAGES,
            plan.page_bytes,
            plan.face_row_bytes,
            plan.trim_rows_max,
            plan.transfer_bytes,
            int(plan.bank_stagger),
            plan.read_trids,
            plan.depth,
        ]
    else:
        reader_source = GATHER_READER_SOURCE
        reader_ct = [CB_OUTPUT_PAGES, CB_GATHER_STAGING, int(plan.has_staging), plan.page_bytes, plan.face_row_bytes]
    reader_ct += input_placement_ct_args(tensors)

    writer_ct = [
        CB_OUTPUT_PAGES,
        plan.page_bytes,
        plan.face_row_bytes,
        plan.trim_rows_max,
        plan.transfer_bytes,
        int(plan.bank_stagger),
    ]
    writer_ct += ttnn.TensorAccessorArgs(output).get_compile_time_args()

    reader_common_args = _reader_common_args(plan, tensors)
    writer_common_args = _writer_common_args(plan, output)
    defines = [("G6C_DEVICE_ZONES", "1")] if DEVICE_ZONES else []

    reader = ttnn.KernelDescriptor(
        kernel_source=str(reader_source),
        core_ranges=plan.all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=reader_common_args,
        defines=defines,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(WRITER_SOURCE),
        core_ranges=plan.all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=writer_common_args,
        defines=defines,
        config=ttnn.WriterConfigDescriptor(),
    )

    cbs = [
        ttnn.CBDescriptor(
            total_size=plan.cb_output_bytes,
            core_ranges=plan.all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTPUT_PAGES, data_format=plan.dtype, page_size=plan.page_bytes)
            ],
        )
    ]
    if plan.has_staging:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=plan.cb_staging_bytes,
                core_ranges=plan.all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_GATHER_STAGING, data_format=plan.dtype, page_size=plan.page_bytes
                    )
                ],
            )
        )

    descriptor = ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)
    descriptor.custom_program_hash = program_hash
    return G6ConcatProgram(plan, descriptor, reader, writer, reader_common_args, writer_common_args)
