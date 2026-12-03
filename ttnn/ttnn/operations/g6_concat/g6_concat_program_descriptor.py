# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Plan and ProgramDescriptor of g6_concat (op_design.md: Blocking Model, Work Distribution).

The output is split by page: core i of the placement order (_core_assignment) owns a contiguous output page range
and walks it in blocks of block_pages pages. A reader fills cb_output_pages (page_copy: one input
page per output page; page_copy_row_major: the same with page = stick; row_gather: row-range reads
assembled in place) and the shared writer stores the block. When every input is in L1, page_push
replaces the pull pair: each core writes the input pages of its own L1 bank straight to their output
pages. No compute kernel: values never pass through DEST.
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
PUSH_WRITER_SOURCE = KERNEL_DIR / "g6_concat_push_writer.cpp"

# --- Blocking knobs (single source of truth; everything below derives from them) -----------------
# L1 cap of one block (block_pages_of): block_pages = min(pages of the most-loaded core,
# BLOCK_BYTES_CAP // page_bytes), lowered further when some inputs live in L1.
BLOCK_BYTES_CAP = 128 * 1024
# Bytes of L1-resident input one block reads per core. Every core reads every L1 bank at once, so
# the reads a core keeps in flight to L1 set the NoC load; a big block of L1 reads stalls the issue
# loop on back-pressure (perf_experiments/block_rule: bfloat8_b L1 -> L1, 84 pages per core in one
# block 45.3 us, 3 pages per block 13.7 us; 2 pages 16.6 us, 4-15 pages 15.4-17.1 us). An input mix
# whose L1 share of the input bytes is s gets L1_READ_BYTES_PER_BLOCK / s of block (Panoptic 23,
# s = 1/5: 15 pages, 7.23 us against 7.87 us for one block of 24). All-DRAM inputs keep
# BLOCK_BYTES_CAP: there, two or four blocks per core measure flat or slower.
L1_READ_BYTES_PER_BLOCK = 4 * 1024
# Blocks held by cb_output_pages: the reader fills block i+1 while the writer stores block i.
OUTPUT_PAGES_DEPTH = 2
# A tile row with v valid rows, v <= TRIM_ROWS_MAX, moves only rows [0, v), as one span transfer from
# face 0 row 0 to face 1 row v - 1 (kernels/g6_concat_tile_rows.hpp, trimmed_span_bytes; at most 16).
# bfloat8_b keeps its exponents in a page header, so its pages always move whole.
TRIM_ROWS_MAX = {ttnn.bfloat16: 16, ttnn.float32: 16, ttnn.bfloat8_b: 0}
# Cores used: None = the whole compute grid; an int caps the core count (taken in the placement order).
MAX_CORES = None
# Placement order of the cores that own consecutive output-page ranges: a program of at most this many
# grid columns of cores (N <= COLUMN_MAJOR_MAX_COLUMNS * grid.y) fills whole columns (column-major,
# split_work_to_cores(row_wise=False)); a larger one stays row-major. Measured on Blackhole (11x10, profiled
# DEVICE KERNEL DURATION): the cores of one or two columns start within ~110 cycles of each other on the
# profiler clock, one row spreads ~460-510 (qw157 1,167 -> 902 ns, qw104 1,319 -> 1,096, qw103 1,544 -> 1,430);
# column-major at 24..96 cores stacks DRAM traffic on few columns and loses (qw116 64 cores +8%, qw123 +5%,
# qw91 +6%), and at 110 cores it is mixed (qw117 -5%, qw74 +4%, qw80 +3%). Most of the small-N gain is the
# per-core timer offset of the profiler clock, not wall time (perf_experiments/core_placement).
COLUMN_MAJOR_MAX_COLUMNS = 2
# Up to COLUMN_MAJOR_LIGHT_MAX_COLUMNS columns stay column-major while each core moves at most
# COLUMN_MAJOR_LIGHT_CORE_BYTES: one 2 KiB page per core on 24-32 cores measures 5-12% faster
# column-major (Qwen 120 1,177 -> 1,039 ns, Qwen 153, Qwen 161), 4 KiB and 5 KiB pages 5-12% slower
# (FLUX 25, Qwen 123, Qwen 142), and 48 cores (5 columns) 3% slower (Qwen 109).
COLUMN_MAJOR_LIGHT_MAX_COLUMNS = 4
COLUMN_MAJOR_LIGHT_CORE_BYTES = 2048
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


def blocking_knobs():
    """Every knob above shapes the program, so all of them belong in the program-cache key."""
    trim = tuple(sorted((str(dtype), rows) for dtype, rows in TRIM_ROWS_MAX.items()))
    return (
        BLOCK_BYTES_CAP,
        L1_READ_BYTES_PER_BLOCK,
        OUTPUT_PAGES_DEPTH,
        trim,
        MAX_CORES,
        COLUMN_MAJOR_MAX_COLUMNS,
        COLUMN_MAJOR_LIGHT_MAX_COLUMNS,
        COLUMN_MAJOR_LIGHT_CORE_BYTES,
        TRANSFER_BYTES_MAX,
        BANK_STAGGER,
        READ_TRIDS,
        DEVICE_ZONES,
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


def _pull_core_cap(device):
    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    return grid, grid_cores, grid_cores if MAX_CORES is None else min(MAX_CORES, grid_cores)


def pull_is_column_major(device, num_out_pages, page_bytes):
    """Whether the pull split of num_out_pages pages takes the column-major placement: it fits
    COLUMN_MAJOR_MAX_COLUMNS grid columns, or COLUMN_MAJOR_LIGHT_MAX_COLUMNS with at most
    COLUMN_MAJOR_LIGHT_CORE_BYTES per core."""
    grid, _, cap = _pull_core_cap(device)
    num_cores = min(num_out_pages, cap)
    if num_cores <= COLUMN_MAJOR_MAX_COLUMNS * grid.y:
        return True
    core_bytes = math.ceil(num_out_pages / num_cores) * page_bytes
    return num_cores <= COLUMN_MAJOR_LIGHT_MAX_COLUMNS * grid.y and core_bytes <= COLUMN_MAJOR_LIGHT_CORE_BYTES


def _core_assignment(device, num_out_pages, page_bytes):
    grid, grid_cores, cap = _pull_core_cap(device)
    row_wise = not pull_is_column_major(device, num_out_pages, page_bytes)
    if cap == grid_cores:
        split = ttnn.split_work_to_cores(grid, num_out_pages, row_wise=row_wise)
    else:
        allowed = ttnn.num_cores_to_corerangeset(cap, grid, row_wise=row_wise)
        split = ttnn.split_work_to_cores(allowed, num_out_pages, row_wise=row_wise)
    num_cores, all_cores, group_1, group_2, pages_g1, pages_g2 = split
    cores = [(c, pages_g1) for c in ttnn.corerange_to_cores(group_1, row_wise=row_wise)]
    if pages_g2 > 0:
        cores += [(c, pages_g2) for c in ttnn.corerange_to_cores(group_2, row_wise=row_wise)]
    assert len(cores) == num_cores
    key = (lambda c: (c.y, c.x)) if row_wise else (lambda c: (c.x, c.y))
    assert [key(c) for c, _ in cores] == sorted(key(c) for c, _ in cores), "cores must follow the placement order"
    core_work = []
    start = 0
    for core, pages in cores:
        core_work.append(CoreWork(core, start, pages))
        start += pages
    assert start == num_out_pages
    return num_cores, all_cores, core_work, pages_g1


def block_pages_of(core_pages, page_bytes, l1_input_volume, input_volume):
    """Pages per block: the BLOCK_BYTES_CAP bound, and at most L1_READ_BYTES_PER_BLOCK of L1-input
    reads per block when l1_input_volume of the input_volume elements live in L1."""
    cap_pages = max(1, BLOCK_BYTES_CAP // page_bytes)
    if l1_input_volume > 0:
        l1_pages = max(1, L1_READ_BYTES_PER_BLOCK // page_bytes)
        cap_pages = min(cap_pages, l1_pages * input_volume // l1_input_volume)
    return min(core_pages, cap_pages)


# --- page_push: every input interleaved in L1 ----------------------------------------------------------
# Each input page already sits in the L1 of the worker that owns its bank, so that worker writes it
# straight to its output page (kernels/g6_concat_push_writer.cpp): one NoC transfer per page instead
# of a read and a write. The allocator deals L1 banks to workers in an order only the host knows;
# ttnn exposes it through the page report of allocated L1 buffers (page q < NB of an interleaved
# buffer sits in bank q). Cached per device: the mapping is fixed for a device.
_L1_BANK_CORES = {}


def l1_bank_cores(device, tensors, banks_needed):
    known = _L1_BANK_CORES.setdefault(device.id(), {})
    if any(b not in known for b in range(banks_needed)):
        addresses = {t.buffer_address() for t in tensors}
        for page in ttnn._ttnn.reports.get_buffer_pages(device):
            if page.address in addresses and page.page_index < banks_needed:
                known[page.page_index] = ttnn.CoreCoord(page.core_x, page.core_y)
    missing = [b for b in range(banks_needed) if b not in known]
    assert not missing, f"g6_concat page_push: no core known for L1 banks {missing}"
    return [known[b] for b in range(banks_needed)]


# Kernel copies per push core: BRISC on NOC1 and NCRISC on NOC0, owned pages dealt round-robin.
PUSH_LANES = 2


@dataclass
class G6ConcatPushPlan:
    regime: str
    shapes: list
    d: int
    out_shape: list
    dtype: object
    page_bytes: int
    face_row_bytes: int
    trim_rows_max: int  # 0 unless the output has a trimmed (partial, v <= TRIM_ROWS_MAX) tile row
    out_wt: int
    out_ht: int
    last_row_valid_rows: int
    num_out_pages: int
    num_banks: int
    bank_cores: list  # bank b -> logical core, for the banks that own at least one input page
    all_cores: object
    pages_per_slice: list
    num_slices: int
    out_l1_per_bank: int
    l1_total: int

    @property
    def num_cores(self):
        return len(self.bank_cores)

    def owned_pages(self, bank):
        n = [self.num_slices * c for c in self.pages_per_slice]
        return sum((nk - 1 - bank) // self.num_banks + 1 for nk in n if bank < nk)

    def report(self):
        return {
            "regime": self.regime,
            "num_cores": self.num_cores,
            "core_ranges": str(self.all_cores),
            "lanes": PUSH_LANES,
            "out_l1_per_bank": self.out_l1_per_bank,
            "l1_total": self.l1_total,
            "cores": [
                {"core": (c.x, c.y), "role": "page_push", "bank": b, "pages": self.owned_pages(b)}
                for b, c in enumerate(self.bank_cores)
            ],
        }


def use_page_push(tensors, regime, num_out_pages, page_bytes, device):
    """page_push wherever every input is in L1, except where the pull split fits the column-major
    placement: there the short pull chain on one or two columns measures faster (Qwen 157: pull 668 ns,
    push 850 ns; Panoptic 32: push 2,732 ns, pull 4,588 ns)."""
    all_inputs_l1 = all(t.memory_config().buffer_type == ttnn.BufferType.L1 for t in tensors)
    return all_inputs_l1 and regime in PAGE_COPY_REGIMES and not pull_is_column_major(device, num_out_pages, page_bytes)


def build_push_plan(
    tensors,
    d,
    output_memory_config,
    device,
    shapes,
    out_shape,
    page_bytes,
    num_out_pages,
    out_wt,
    out_ht,
    last_row_valid_rows,
    face_row_bytes,
    trim_rows_max,
):
    num_slices, pages_per_slice = page_copy_address_map(shapes, d, tensors[0].layout)
    assert num_slices * sum(pages_per_slice) == num_out_pages
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
    assert all(t.buffer_num_pages() == num_slices * c for t, c in zip(tensors, pages_per_slice))
    banks_needed = min(num_banks, max(num_slices * c for c in pages_per_slice))
    bank_cores = l1_bank_cores(device, tensors, banks_needed)
    # One L1 bank per worker (Blackhole: 110 banks on 110 workers, bank offset 0). A core holding
    # several banks would need a bank list per core.
    assert len({(c.x, c.y) for c in bank_cores}) == len(bank_cores), "page_push assumes one L1 bank per core"
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in bank_cores])
    trimmed = 0 < trim_rows_max and last_row_valid_rows < TILE_DIM and last_row_valid_rows <= trim_rows_max
    out_l1_per_bank = 0
    if output_memory_config.buffer_type == ttnn.BufferType.L1:
        out_l1_per_bank = math.ceil(num_out_pages / num_banks) * page_bytes
    if out_l1_per_bank > L1_OP_BUDGET:
        raise RuntimeError(f"g6_concat: {out_l1_per_bank} B of L1 per core exceeds the op budget of {L1_OP_BUDGET} B")
    return G6ConcatPushPlan(
        regime="page_push",
        shapes=shapes,
        d=d,
        out_shape=out_shape,
        dtype=tensors[0].dtype,
        page_bytes=page_bytes,
        face_row_bytes=face_row_bytes,
        trim_rows_max=trim_rows_max if trimmed else 0,
        out_wt=out_wt,
        out_ht=out_ht,
        last_row_valid_rows=last_row_valid_rows,
        num_out_pages=num_out_pages,
        num_banks=num_banks,
        bank_cores=bank_cores,
        all_cores=all_cores,
        pages_per_slice=pages_per_slice,
        num_slices=num_slices,
        out_l1_per_bank=out_l1_per_bank,
        l1_total=out_l1_per_bank,
    )


PUSH_COMMON_FIRST_INPUT = 7  # out base, out_wt, out_ht, last_row_valid_rows, K, O, C, then (base, C_k)*


def _push_common_args(plan, tensors, output):
    args = [
        output.buffer_address(),
        plan.out_wt,
        plan.out_ht,
        plan.last_row_valid_rows,
        len(tensors),
        plan.num_slices,
        sum(plan.pages_per_slice),
    ]
    assert len(args) == PUSH_COMMON_FIRST_INPUT
    for t, pages in zip(tensors, plan.pages_per_slice):
        args += [t.buffer_address(), pages]
    return args


@dataclass
class G6ConcatPushProgram:
    plan: G6ConcatPushPlan
    descriptor: ttnn.ProgramDescriptor
    kernels: list
    common_args: list

    def bind(self, tensors, output):
        """Rewrite the buffer addresses (the only call-dependent values) into the common runtime args."""
        self.common_args[0] = output.buffer_address()
        for k, t in enumerate(tensors):
            self.common_args[PUSH_COMMON_FIRST_INPUT + k * COMMON_WORDS_PER_INPUT] = t.buffer_address()
        for kernel in self.kernels:
            kernel.common_runtime_args = list(self.common_args)
        self.descriptor.kernels = list(self.kernels)
        return self.descriptor


def build_push_program(plan, tensors, output, program_hash):
    assert output.buffer_num_pages() == plan.num_out_pages
    assert output.buffer_aligned_page_size() == plan.page_bytes
    rt = ttnn.RuntimeArgs()
    for bank, core in enumerate(plan.bank_cores):
        rt[core.x][core.y] = [bank]
    common_args = _push_common_args(plan, tensors, output)
    input_ct = ttnn.TensorAccessorArgs(tensors[0]).get_compile_time_args()
    assert all(ttnn.TensorAccessorArgs(t).get_compile_time_args() == input_ct for t in tensors)
    output_ct = ttnn.TensorAccessorArgs(output).get_compile_time_args()
    defines = [("G6C_DEVICE_ZONES", "1")] if DEVICE_ZONES else []
    configs = [ttnn.WriterConfigDescriptor(), ttnn.ReaderConfigDescriptor()]
    kernels = []
    for lane in range(PUSH_LANES):
        ct_args = [plan.page_bytes, plan.face_row_bytes, plan.trim_rows_max, lane, PUSH_LANES, plan.num_banks]
        ct_args += output_ct + input_ct
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(PUSH_WRITER_SOURCE),
                core_ranges=plan.all_cores,
                compile_time_args=ct_args,
                runtime_args=rt,
                common_runtime_args=list(common_args),
                defines=defines,
                config=configs[lane],
            )
        )
    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])
    descriptor.custom_program_hash = program_hash
    return G6ConcatPushProgram(plan, descriptor, kernels, common_args)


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

    if use_page_push(tensors, regime, num_out_pages, page_bytes, device):
        return build_push_plan(
            tensors,
            d,
            output_memory_config,
            device,
            shapes,
            out_shape,
            page_bytes,
            num_out_pages,
            out_wt,
            out_ht,
            last_row_valid_rows,
            face_row_bytes,
            trim_rows_max,
        )

    num_slices, pages_per_slice = 0, []
    if regime in PAGE_COPY_REGIMES:
        num_slices, pages_per_slice = page_copy_address_map(shapes, d, layout)
        assert num_slices * sum(pages_per_slice) == num_out_pages
        if regime == "page_copy" and d == r - 2:
            # v of every input page equals v of its output page: only the last input may be partial.
            assert all(s[d] % TILE_DIM == 0 for s in shapes[:-1])
    else:
        assert dtype in (ttnn.bfloat16, ttnn.float32), "row_gather moves face rows; bfloat8_b needs row_gather_bfp8"

    num_cores, all_cores, core_work, pages_most_loaded_core = _core_assignment(device, num_out_pages, page_bytes)

    volumes = [math.prod(shape) for shape in shapes]
    l1_input_volume = sum(v for v, t in zip(volumes, tensors) if t.memory_config().buffer_type == ttnn.BufferType.L1)
    block_pages = block_pages_of(pages_most_loaded_core, page_bytes, l1_input_volume, sum(volumes))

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

    cb_output_bytes = OUTPUT_PAGES_DEPTH * block_pages * page_bytes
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


def trimmed_span_bytes(plan, valid_rows):
    """Mirror of g6_concat_tile_rows.hpp trimmed_span_bytes."""
    face_bytes = FACE_DIM * plan.face_row_bytes
    return 2 * face_bytes if valid_rows >= FACE_DIM else face_bytes + valid_rows * plan.face_row_bytes


def first_transfer_args(plan, work, stagger):
    """[input, input page, bytes, CB slot offset] of a core's first transfer in sweep order: page
    `rotation` of the first run of block 0, piece 0 (g6_concat_page_sweep.hpp), or its trimmed span.
    The page reader issues it before the rest of its setup.

    The kernel rotates each run (consecutive pages of one input) by stagger % run_pages, so the
    rotation is taken over block 0's first run, which ends early when block 0 crosses an input."""
    block0_pages = min(plan.block_pages, work.num_pages)
    _, start_input, start_page_in_slice = _page_copy_start_cursor(plan, work.start_page)
    run0_pages = min(block0_pages, plan.pages_per_slice[start_input] - start_page_in_slice)
    j0 = stagger % run0_pages if plan.bank_stagger else 0
    out_page = work.start_page + j0
    slice_idx, input_idx, page_in_slice = _page_copy_start_cursor(plan, out_page)
    tile_row = (out_page // plan.out_wt) % plan.out_ht
    valid_rows = plan.last_row_valid_rows if tile_row == plan.out_ht - 1 else TILE_DIM
    trimmed = plan.trim_rows_max > 0 and valid_rows < TILE_DIM and valid_rows <= plan.trim_rows_max
    size = trimmed_span_bytes(plan, valid_rows) if trimmed else plan.transfer_bytes
    return [input_idx, slice_idx * plan.pages_per_slice[input_idx] + page_in_slice, size, j0 * plan.page_bytes]


def build_program(plan, tensors, output, program_hash):
    if plan.regime == "page_push":
        return build_push_program(plan, tensors, output, program_hash)
    assert output.buffer_num_pages() == plan.num_out_pages
    assert output.buffer_aligned_page_size() == plan.page_bytes

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for core_idx, work in enumerate(plan.core_work):
        x, y = work.core.x, work.core.y
        stagger = core_idx % plan.num_dram_banks if plan.bank_stagger else 0
        if plan.regime in PAGE_COPY_REGIMES:
            slice_idx, input_idx, page_in_slice = _page_copy_start_cursor(plan, work.start_page)
            reader_rt[x][y] = [
                work.start_page,
                work.num_pages,
                slice_idx,
                input_idx,
                page_in_slice,
                stagger,
            ] + first_transfer_args(plan, work, stagger)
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
