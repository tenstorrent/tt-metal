# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime "assemble" of g6_concat: every call the page_copy / row_gather / page_push regimes do not take.

Sharded inputs or output (height, width, block; L1 or DRAM), ranks 1..8, groups, last-dim joins that cut
inside a tile or a row-major stick, integer dtypes, more inputs than K_MAX, zero-size inputs and
sub_core_grids. The output is split by page over the cores (or sub_core_grids); each core's reader
(kernels/g6_concat_assemble_reader.cpp) builds its pages from runs of source elements and its writer
(kernels/g6_concat_assemble_writer.cpp) stores them. One program, one dispatch.

Why a reader of its own: page_copy / row_gather move whole pages or face rows of one page geometry and
take every input in common runtime args (K <= K_MAX, one accessor per buffer type). A sharded input
has its own accessor (shard shape, bank list), a width-sharded row-major page is a piece of a stick,
and an unaligned last-dim join moves element runs. Folding those into the page reader would put
per-element branches on the production path; the assemble reader keeps them off it.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import ttnn

from . import g6_concat_program_descriptor as pd

ASSEMBLE_READER_SOURCE = pd.KERNEL_DIR / "g6_concat_assemble_reader.cpp"
ASSEMBLE_WRITER_SOURCE = pd.KERNEL_DIR / "g6_concat_assemble_writer.cpp"

# --- Knobs ---------------------------------------------------------------------------------------
# Bytes of output pages one block holds per core (block_pages = min(core pages, this // page bytes)).
ASSEMBLE_BLOCK_BYTES = 32 * 1024
# Blocks held by cb_output_pages: the reader fills block i+1 while the writer stores block i.
ASSEMBLE_DEPTH = 2

# --- Mechanism caps --------------------------------------------------------------------------------
# Accessor classes (distinct TensorAccessorArgs compile-time args among the inputs) the reader holds.
NUM_CLASSES = 4
ENTRY_WORDS = 4
# Unique runtime words of a core: 3 + ENTRY_WORDS per input entry; the common words take the rest of 341.
MAX_ENTRIES = 78
# Segment mode (row-major last-dim join whose output rows hold more inputs than a core's entries): a
# segment starts at a multiple of this many bytes (the DRAM write alignment covers L1 too).
SEGMENT_ALIGN_BYTES = 64
CB_SOURCE_PAGE = 1
ASSEMBLE_WRITER_OUTPUT_BASE = 0  # writer common args: output base, block_pages, rows, segment bytes, row bytes

MODE_TILE_W, MODE_TILE_H, MODE_TILE_OUTER, MODE_RM_W, MODE_RM_ROWS = range(5)

ELEM_BYTES = {
    ttnn.bfloat16: 2,
    ttnn.float32: 4,
    ttnn.int32: 4,
    ttnn.uint32: 4,
    ttnn.uint16: 2,
    ttnn.uint8: 1,
    ttnn.bfloat8_b: 1,
}


def _promoted(shape):
    """Rank-1 tensors are [1, W] (ttnn pads a rank-1 tile tensor to [32, W])."""
    shape = list(shape)
    return [1] + shape if len(shape) == 1 else shape


def _rm_page_width(t_or_mc, width):
    """Elements per row-major page: a shard's width when the placement cuts rows (width / block sharded)."""
    mc = t_or_mc if isinstance(t_or_mc, ttnn.MemoryConfig) else t_or_mc.memory_config()
    if mc.memory_layout in (ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.TensorMemoryLayout.BLOCK_SHARDED):
        return min(mc.shard_spec.shape[1], width)
    return width


@dataclass
class AssemblePlan:
    regime: str
    mode: int
    segment_major: bool
    slot_bytes: int
    writer_common: list
    out_shape: list
    num_out_pages: int
    out_page_bytes: int
    block_pages: int
    common: list
    core_work: list  # (core, start_page, num_pages, [input indices])
    entries: list  # per input: (cum, size, class, pw)
    classes: list  # accessor CT args per class
    num_cores: int
    all_cores: object
    cb_output_bytes: int
    cb_source_bytes: int

    def report(self):
        return {
            "regime": self.regime,
            "mode": self.mode,
            "segment_major": self.segment_major,
            "num_cores": self.num_cores,
            "core_ranges": str(self.all_cores),
            "block_pages": self.block_pages,
            "depth": ASSEMBLE_DEPTH,
            "cb_output_pages_bytes": self.cb_output_bytes,
            "cb_source_page_bytes": self.cb_source_bytes,
            "cores": [
                {"core": (c.x, c.y), "role": "assemble reader+writer", "pages": (s, s + n), "inputs": len(ks)}
                for c, s, n, ks in self.core_work
            ],
        }


def _intervals(first, last, period):
    """Positions first..last (absolute counters) folded into [0, period): a list of closed intervals."""
    if last - first + 1 >= period:
        return [(0, period - 1)]
    a, b = first % period, last % period
    return [(a, b)] if a <= b else [(a, period - 1), (0, b)]


def _inputs_touched(intervals, cums, sizes):
    ks = set()
    for lo, hi in intervals:
        k = max(0, bisect.bisect_right(cums, lo) - 1)
        while k < len(cums) and cums[k] <= hi:
            if cums[k] + sizes[k] > lo:
                ks.add(k)
            k += 1
    return sorted(ks)


def build_assemble_plan(tensors, out_shape_logical, d, groups, output, sub_core_grids, device):
    """tensors: the non-empty inputs; output: the allocated output tensor."""
    layout = tensors[0].layout
    dtype = tensors[0].dtype
    is_tile = layout == ttnn.TILE_LAYOUT
    eb = ELEM_BYTES[dtype]
    shapes = [_promoted(t.shape) for t in tensors]
    out = _promoted(out_shape_logical)
    if len(out_shape_logical) == 1:
        d += 1
    r = len(out)
    W = out[-1]

    if is_tile:
        mode = MODE_TILE_W if d == r - 1 else MODE_TILE_H if d == r - 2 else MODE_TILE_OUTER
        H = out[-2]
        Wt, Ht = pd.ct(W), pd.ct(H)
        num_out_pages = math.prod(out[:-2]) * Ht * Wt
        pw = 0
    else:
        mode = MODE_RM_W if d == r - 1 else MODE_RM_ROWS
        H, Ht = 0, 0
        pw = _rm_page_width(output, W)
        Wt = -(-W // pw)  # pages per row
        num_out_pages = math.prod(out[:-1]) * Wt

    if mode in (MODE_TILE_W, MODE_RM_W):
        chunk = W // groups
        sizes = [s[-1] // groups for s in shapes]
    else:
        chunk = 0
        sizes = [s[d] for s in shapes]
    cums = [sum(sizes[:k]) for k in range(len(sizes))]
    rows = math.prod(out[:-1])

    # Segment mode: every output stick holds every input, more than a core's entries take. Work items
    # become column segments of segment_w elements, ordered segment-major so a core's items stay in one
    # or two segments.
    segment_major = False
    segment_w = pw
    if mode == MODE_RM_W and groups == 1 and len(tensors) > MAX_ENTRIES // 2 and pw == W:
        align = SEGMENT_ALIGN_BYTES // math.gcd(SEGMENT_ALIGN_BYTES, eb)

        def most_inputs(width):
            return max(len(_inputs_touched([(lo, min(lo + width, W) - 1)], cums, sizes)) for lo in range(0, W, width))

        segment_w = -(-W // align) * align
        while segment_w > align and most_inputs(segment_w) > MAX_ENTRIES // 2 - 1:
            segment_w = max(align, (segment_w // 2) // align * align)
        segment_major = True
        Wt = -(-W // segment_w)
        num_out_pages = rows * Wt
    inner, out_x = 1, 0
    if mode == MODE_TILE_OUTER:
        inner, out_x = math.prod(out[d + 1 : r - 2]), out[d]
    elif mode == MODE_RM_ROWS:
        inner, out_x = math.prod(out[d + 1 : r - 1]), out[d]

    if dtype == ttnn.bfloat8_b:
        if not is_tile:
            raise ValueError("g6_concat: bfloat8_b needs TILE layout")
        cut_sizes = sizes if groups > 1 else sizes[:-1]
        if mode == MODE_TILE_W and any(sz % pd.FACE_DIM for sz in cut_sizes):
            raise RuntimeError("g6_concat: a bfloat8_b last-dim join must cut at multiples of 16 columns")

    # Accessor classes.
    classes, entries = [], []
    for t, cum, size in zip(tensors, cums, sizes):
        ct_args = list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        if ct_args not in classes:
            classes.append(ct_args)
        cls = classes.index(ct_args)
        in_pw = 0
        if not is_tile:
            in_pw = t.buffer_page_size() // eb
        entries.append((cum, size, cls, in_pw))
    if len(classes) > NUM_CLASSES:
        raise RuntimeError(f"g6_concat: {len(classes)} distinct input placements exceed {NUM_CLASSES}")
    class_align = [0] * NUM_CLASSES
    for t, (_, _, cls, in_pw) in zip(tensors, entries):
        align = (
            ttnn.get_l1_alignment()
            if t.memory_config().buffer_type == ttnn.BufferType.L1
            else ttnn.get_dram_alignment()
        )
        class_align[cls] = align
        if not is_tile:
            assert -(-in_pw * eb // align) * align == t.buffer_aligned_page_size(), "row-major page alignment"
    for c in range(NUM_CLASSES):
        class_align[c] = class_align[c] or class_align[0]

    out_page_bytes = output.buffer_aligned_page_size()
    if is_tile:
        assert all(t.buffer_aligned_page_size() == out_page_bytes for t in tensors), "inputs share the tile size"

    # Cores.
    if sub_core_grids is not None:
        grid = sub_core_grids
    else:
        g = device.compute_with_storage_grid_size()
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    num_cores, all_cores, group_1, group_2, pages_g1, pages_g2 = ttnn.split_work_to_cores(grid, num_out_pages)
    cores = [(c, pages_g1) for c in ttnn.corerange_to_cores(group_1)]
    if pages_g2 > 0:
        cores += [(c, pages_g2) for c in ttnn.corerange_to_cores(group_2)]

    core_work = []
    start = 0
    for core, n in cores:
        p0, p1 = start, start + n - 1
        if segment_major:
            lo = (p0 // rows) * segment_w
            hi = min((p1 // rows + 1) * segment_w, W) - 1
            ks = _inputs_touched([(lo, hi)], cums, sizes)
        elif mode in (MODE_TILE_W, MODE_RM_W):
            if groups > 1:
                ks = list(range(len(tensors)))
            else:
                step = 32 if is_tile else pw
                first = (p0 // Wt) * W + (p0 % Wt) * step
                last = (p1 // Wt) * W + min((p1 % Wt) * step + step, W) - 1
                ks = _inputs_touched(_intervals(first, last, W), cums, sizes)
        elif mode == MODE_TILE_H:
            first = (p0 // (Wt * Ht)) * H + ((p0 // Wt) % Ht) * 32
            last = (p1 // (Wt * Ht)) * H + min(((p1 // Wt) % Ht) * 32 + 32, H) - 1
            ks = _inputs_touched(_intervals(first, last, H), cums, sizes)
        else:
            unit_pages = Ht * Wt if mode == MODE_TILE_OUTER else Wt
            first, last = (p0 // unit_pages) // inner, (p1 // unit_pages) // inner
            ks = _inputs_touched(_intervals(first, last, out_x), cums, sizes)
        if len(ks) > MAX_ENTRIES:
            raise RuntimeError(f"g6_concat: a core's pages read {len(ks)} inputs, above {MAX_ENTRIES}")
        core_work.append((core, start, n, ks))
        start += n
    assert start == num_out_pages

    slot_bytes = -(-segment_w * eb // SEGMENT_ALIGN_BYTES) * SEGMENT_ALIGN_BYTES if segment_major else out_page_bytes
    max_core_pages = max(n for _, _, n, _ in core_work)
    block_pages = min(max_core_pages, max(1, ASSEMBLE_BLOCK_BYTES // slot_bytes))
    cb_output_bytes = ASSEMBLE_DEPTH * block_pages * slot_bytes
    cb_source_bytes = max(t.buffer_aligned_page_size() for t in tensors)
    l1 = cb_output_bytes + cb_source_bytes
    if output.memory_config().buffer_type == ttnn.BufferType.L1 and not output.memory_config().is_sharded():
        l1 += math.ceil(num_out_pages / ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks) * out_page_bytes
    if l1 > pd.L1_OP_BUDGET:
        raise RuntimeError(f"g6_concat: {l1} B of L1 per core exceeds the op budget of {pd.L1_OP_BUDGET} B")

    common = [block_pages, W, H if is_tile else rows, Wt, Ht, segment_w, inner, out_x, groups, chunk] + class_align
    writer_common = [0, block_pages, rows, segment_w * eb, W * eb]
    classes = classes + [classes[0]] * (NUM_CLASSES - len(classes))
    return AssemblePlan(
        regime="assemble",
        mode=mode,
        segment_major=segment_major,
        slot_bytes=slot_bytes,
        writer_common=writer_common,
        out_shape=list(out_shape_logical),
        num_out_pages=num_out_pages,
        out_page_bytes=out_page_bytes,
        block_pages=block_pages,
        common=common,
        core_work=core_work,
        entries=entries,
        classes=classes,
        num_cores=num_cores,
        all_cores=all_cores,
        cb_output_bytes=cb_output_bytes,
        cb_source_bytes=cb_source_bytes,
    )


@dataclass
class AssembleProgram:
    plan: AssemblePlan
    descriptor: ttnn.ProgramDescriptor
    reader: ttnn.KernelDescriptor
    writer: ttnn.KernelDescriptor
    writer_common_args: list

    def _reader_rt(self, tensors):
        rt = ttnn.RuntimeArgs()
        for core, start, n, ks in self.plan.core_work:
            args = [start, n, len(ks)]
            for k in ks:
                cum, size, cls, in_pw = self.plan.entries[k]
                args += [cum, size, tensors[k].buffer_address(), cls | (in_pw << 4)]
            rt[core.x][core.y] = args
        return rt

    def bind(self, tensors, output):
        self.reader.runtime_args = self._reader_rt(tensors)
        self.writer_common_args[ASSEMBLE_WRITER_OUTPUT_BASE] = output.buffer_address()
        self.writer.common_runtime_args = self.writer_common_args
        self.descriptor.kernels = [self.reader, self.writer]
        return self.descriptor


def build_assemble_program(plan, tensors, output, program_hash):
    is_bfp8 = tensors[0].dtype == ttnn.bfloat8_b
    is_tile = plan.mode <= MODE_TILE_OUTER
    reader_ct = [
        pd.CB_OUTPUT_PAGES,
        CB_SOURCE_PAGE,
        plan.slot_bytes,
        ELEM_BYTES[tensors[0].dtype],
        plan.mode,
        int(is_bfp8),
        int(is_tile),
        int(plan.segment_major),
    ]
    for cls in plan.classes:
        reader_ct += cls
    writer_ct = [pd.CB_OUTPUT_PAGES, plan.slot_bytes, int(plan.segment_major), plan.out_page_bytes]
    writer_ct += ttnn.TensorAccessorArgs(output).get_compile_time_args()
    writer_rt = ttnn.RuntimeArgs()
    for core, start, n, _ in plan.core_work:
        writer_rt[core.x][core.y] = [start, n]
    writer_common = list(plan.writer_common)
    writer_common[ASSEMBLE_WRITER_OUTPUT_BASE] = output.buffer_address()

    reader = ttnn.KernelDescriptor(
        kernel_source=str(ASSEMBLE_READER_SOURCE),
        core_ranges=plan.all_cores,
        compile_time_args=reader_ct,
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=list(plan.common),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(ASSEMBLE_WRITER_SOURCE),
        core_ranges=plan.all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=writer_common,
        config=ttnn.WriterConfigDescriptor(),
    )
    dtype = tensors[0].dtype
    cbs = [
        ttnn.CBDescriptor(
            total_size=plan.cb_output_bytes,
            core_ranges=plan.all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=pd.CB_OUTPUT_PAGES, data_format=dtype, page_size=plan.slot_bytes)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=plan.cb_source_bytes,
            core_ranges=plan.all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SOURCE_PAGE, data_format=dtype, page_size=plan.cb_source_bytes)
            ],
        ),
    ]
    descriptor = ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)
    descriptor.custom_program_hash = program_hash
    program = AssembleProgram(plan, descriptor, reader, writer, writer_common)
    return program
