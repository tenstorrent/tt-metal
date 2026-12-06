# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_zeros_like program descriptor.

A page is whatever the output buffer's page is: one tile (TILE) or one row (ROW_MAJOR); the output is DRAM
or L1 interleaved. Each participating core writes zeros to the output pages it owns: the first MEM_ZEROS_HEAD_PAGES straight
from the firmware zero region, the rest from an L1 scratch it zero-fills after issuing them. One writer
kernel per participating core; no reader, no compute kernel. The input tensor is never bound to the
program. Two regimes decide what a core owns:

- `page_split_local_zero`: a contiguous range of the folded page index; one write per page.
- `bank_run_coalesced` (DRAM only): a run of consecutive in-bank pages of one DRAM bank (page ids b, b + B, b + 2B, ...
  with B banks), which are contiguous bytes; written in scratch-sized chunks.
- `shard_local` (sharded output, Refinement 7): core k of N writes shards k, k + N, k + 2N, ...; a shard is
  contiguous bytes at the output accessor's get_shard_noc_addr, written straight from the firmware zero
  region. An L1 output runs on its shard-grid cores in shard order, so each core zeroes its own shard (a
  local write); a DRAM-sharded output spreads its shards over worker cores.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
WRITER_KERNEL = str(KERNEL_DIR / "g6_zeros_like_writer.cpp")

# Core-assignment knobs.
# Upper bound on participating cores; None = the whole worker grid. With column-major fill, 80 is the
# rectangle (0,0)-(7,9): the whole segment west of the second DRAM column plus that column's nearest two
# worker columns. A few early-starting cores per bank already saturate the bank; the far east columns
# start late and only lengthen the drain (float32 production: 70-90 cores flat, 110 cores ~8% slower).
NUM_CORES_CAP = 80
# Grid fill order of the core set and of the page split. Column-major keeps both production shapes on one
# core rectangle and, under a cap, gives every segment_rows band a core.
ROW_WISE = False

# Regime: "bank_run_coalesced" or "page_split_local_zero". bank_run_coalesced falls back to the page split
# when a bank in use would get no core or every run would be one page (see _bank_run_split).
REGIME = "bank_run_coalesced"
# bank_run_coalesced: which participating core writes which bank's runs.
#   "bank_major": consecutive cores in fill order share a bank.
#   "stagger":    consecutive cores in fill order rotate through the banks.
#   "nearest":    each bank takes the free cores closest to its DRAM-optimal worker for WRITER_NOC.
#   "segment_rows": see _segment_rows; falls back to "bank_major" when a band gets no core or more cores
#                   than its bank has pages.
BANK_ASSIGNMENT = "segment_rows"

# Writer placement: BRISC on the DRAM-write-preferred NoC.
WRITER_PROCESSOR = ttnn.DataMovementProcessor.RISCV_0
WRITER_NOC = ttnn.NOC.NOC_1

# Transfer-size knob: pages of zero scratch per core, clamped to the pages one write may cover (1 in the
# page split, the longest run in bank_run_coalesced). Sizes the CB, the fill and every bank-run chunk.
ZERO_SCRATCH_PAGES = 1
# bank_run_coalesced: floor on the scratch (= chunk) size in bytes, so small pages (ROW_MAJOR rows) still go
# out in tile-sized chunks; the scratch is the larger of ZERO_SCRATCH_PAGES pages and this many bytes rounded
# up to whole pages, clamped like above. 4096 leaves a float32 tile page at one page (TILE plans unchanged).
MIN_BANK_RUN_CHUNK_BYTES = 4096

# Pages at the head of every core's range written straight from the firmware MEM_ZEROS region (512 B per
# write) before the scratch is filled; None = the whole range (no core fills its scratch), 0 = fill first.
# Clamped to the longest range. The head takes the fill off every core's path to its first DRAM write, and
# a core whose range fits in the head never fills. Past the head the 4 KiB scratch writes win: 512 B writes
# over a whole long range are 15% slower (float32, 38 pages per core).
MEM_ZEROS_HEAD_PAGES = 2

CB_ZERO_PAGE = 0

# Output buffer address: the only per-call value, common runtime arg 0 (the range table follows it).
OUTPUT_ADDR_COMMON_ARG = 0


@dataclass(frozen=True)
class CorePlan:
    core: ttnn.CoreCoord
    start_page: int
    num_pages: int
    # Page-id step between the core's pages: 1 in the page split, the bank count in a bank run.
    page_stride: int
    bank: int | None  # the DRAM bank of every page of a bank run; None in the page split


@dataclass(frozen=True)
class Plan:
    regime: str
    num_pages: int
    page_size: int
    zero_scratch_bytes: int
    head_pages: int  # kernel CT arg: MEM_ZEROS_HEAD_PAGES clamped to the longest range
    # shard_local: kernel CT arg, the shard-id step between a core's shards (= participating cores); 0 otherwise.
    shard_stride: int
    all_cores: ttnn.CoreRangeSet
    cores: tuple  # tuple[CorePlan, ...]

    @property
    def bank_run_stride(self) -> int:
        """Kernel CT arg: the in-bank page-id stride of a bank run, 0 in the page split."""
        return self.cores[0].page_stride if self.regime == "bank_run_coalesced" else 0


def _num_dram_banks(device) -> int:
    # The interleaved allocator keeps one DRAM bank per DRAM view; the kernel ASSERTs (--dev) that this
    # count is the output accessor's in-bank page stride.
    dram_grid = device.dram_grid_size()
    return dram_grid.x * dram_grid.y


def _participating_cores(device, num_pages):
    grid = device.compute_with_storage_grid_size()
    num_cores = min(num_pages, grid.x * grid.y)
    if NUM_CORES_CAP is not None:
        num_cores = min(num_cores, NUM_CORES_CAP)
    return grid, ttnn.num_cores_to_corerangeset(num_cores, grid, ROW_WISE)


def _even_split(total, parts):
    """`parts` counts summing to `total`, the first `total % parts` one larger."""
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


def _page_split(core_range_set, num_pages):
    _, all_cores, group_1, group_2, pages_g1, pages_g2 = ttnn.split_work_to_cores(
        core_range_set, num_pages, row_wise=ROW_WISE
    )
    cores = []
    start_page = 0
    for group, pages_per_core in ((group_1, pages_g1), (group_2, pages_g2)):
        if pages_per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, row_wise=ROW_WISE):
            cores.append(CorePlan(core=core, start_page=start_page, num_pages=pages_per_core, page_stride=1, bank=None))
            start_page += pages_per_core
    return all_cores, cores


def _bank_anchors(device):
    """Per bank, the logical worker the device reports as DRAM-optimal for WRITER_NOC."""
    return ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(device, WRITER_NOC)


def _segment_rows(device, cores, pages_per_bank):
    """Bank lists for "segment_rows", or None when a bank gets no core or more cores than pages.

    Shaped for a NOC_1 writer, whose packets travel north (-y) and then west (-x). The anchor columns cut
    the grid into segments: a segment runs from one anchor column up to the next, i.e. the worker block
    just east of one DRAM column, which a westward write reaches without crossing another DRAM column. A
    segment's cores go to that column's banks only. Inside a segment the anchor rows cut it into bands:
    a bank takes the rows from its anchor row down to the next anchor row, so its writes climb only
    through its own band and turn west on its own endpoint row. No two banks share a link.
    """
    banks = range(len(pages_per_bank))
    anchors = _bank_anchors(device)
    anchor_cols = sorted({anchors[b].x for b in banks})

    def band_start(value, starts):
        # The nearest start at or before `value`; values before the first start wrap to the last.
        before = [v for v in starts if v <= value]
        return before[-1] if before else starts[-1]

    lists = [[] for _ in banks]
    for col in anchor_cols:
        seg_banks = [b for b in banks if anchors[b].x == col]
        bank_of_row = {anchors[b].y: b for b in seg_banks}
        if len(bank_of_row) != len(seg_banks):
            return None
        anchor_rows = sorted(bank_of_row)
        for core in cores:
            if band_start(core.x, anchor_cols) == col:
                lists[bank_of_row[band_start(core.y, anchor_rows)]].append(core)
    if any(not 0 < len(lists[b]) <= pages_per_bank[b] for b in banks):
        return None
    return lists


def _assign_cores_to_banks(device, cores, pages_per_bank):
    """One non-empty list of cores per bank, at most one core per page of that bank, together exactly `cores`."""
    num_banks = len(pages_per_bank)
    if BANK_ASSIGNMENT == "segment_rows":
        lists = _segment_rows(device, cores, pages_per_bank)
        if lists is not None:
            return lists
    elif BANK_ASSIGNMENT not in ("bank_major", "stagger", "nearest"):
        raise ValueError(f"g6_zeros_like: unknown BANK_ASSIGNMENT {BANK_ASSIGNMENT!r}")

    cores_per_bank = _even_split(len(cores), num_banks)
    if BANK_ASSIGNMENT == "stagger":
        lists = [[] for _ in range(num_banks)]
        order = [b for rnd in range(max(cores_per_bank)) for b in range(num_banks) if rnd < cores_per_bank[b]]
        for core, bank in zip(cores, order):
            lists[bank].append(core)
        return lists
    if BANK_ASSIGNMENT == "nearest":
        anchors = _bank_anchors(device)
        free = list(cores)
        lists = [[] for _ in range(num_banks)]
        for rnd in range(max(cores_per_bank)):
            for bank in range(num_banks):
                if rnd >= cores_per_bank[bank]:
                    continue
                anchor = anchors[bank]
                core = min(free, key=lambda c: abs(c.x - anchor.x) + abs(c.y - anchor.y))
                free.remove(core)
                lists[bank].append(core)
        return lists
    # "bank_major", and the "segment_rows" fallback.
    lists, start = [], 0
    for count in cores_per_bank:
        lists.append(cores[start : start + count])
        start += count
    return lists


def _bank_run_split(device, core_range_set, num_pages, num_banks):
    """Every bank's pages split into in-bank runs, one run per core.

    None (use the page split) if a bank would get no core, or if every run would be one page: a one-page
    run is only a reassignment of the page split's single-page writes, and measured slower (bfloat8_b).
    """
    cores = ttnn.corerange_to_cores(core_range_set, row_wise=ROW_WISE)
    banks_in_use = min(num_pages, num_banks)
    if len(cores) < banks_in_use or len(cores) >= num_pages:
        return None
    pages_per_bank = _even_split(num_pages, num_banks)[:banks_in_use]
    plans = []
    for bank, bank_cores in enumerate(_assign_cores_to_banks(device, cores, pages_per_bank)):
        assert 0 < len(bank_cores) <= pages_per_bank[bank], (bank, len(bank_cores), pages_per_bank[bank])
        in_bank_index = 0
        for core, run_pages in zip(bank_cores, _even_split(pages_per_bank[bank], len(bank_cores))):
            plans.append(
                CorePlan(
                    core=core,
                    start_page=bank + in_bank_index * num_banks,
                    num_pages=run_pages,
                    page_stride=num_banks,
                    bank=bank,
                )
            )
            in_bank_index += run_pages
    assert len(plans) == len(cores), f"g6_zeros_like: {len(cores) - len(plans)} participating cores left idle"
    return plans


def _is_dram(tensor) -> bool:
    return tensor.memory_config().buffer_type == ttnn.BufferType.DRAM


def _is_sharded(tensor) -> bool:
    return tensor.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED


def _num_shards(tensor) -> int:
    """Shards of a 2D (legacy) shard spec over the output's physical 2D shape (all dims but the last folded)."""
    shard_h, shard_w = tensor.memory_config().shard_spec.shape
    padded = list(tensor.padded_shape)
    width = padded[-1] if padded else 1
    height = 1
    for d in padded[:-1]:
        height *= d
    return -(-height // shard_h) * -(-width // shard_w)


def _shard_plan(tensor, page_size) -> Plan:
    num_shards = _num_shards(tensor)
    memory_config = tensor.memory_config()
    if memory_config.buffer_type == ttnn.BufferType.L1:
        # The shard grid's cores in shard order: shard k lives on core k, so every write is local.
        shard_spec = memory_config.shard_spec
        row_wise = shard_spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
        cores = ttnn.corerange_to_cores(shard_spec.grid, row_wise=row_wise)[:num_shards]
    else:
        _, core_range_set = _participating_cores(tensor.device(), num_shards)
        cores = ttnn.corerange_to_cores(core_range_set, row_wise=ROW_WISE)
    stride = len(cores)
    plans = tuple(
        CorePlan(core=core, start_page=k, num_pages=len(range(k, num_shards, stride)), page_stride=stride, bank=None)
        for k, core in enumerate(cores)
    )
    return Plan(
        regime="shard_local",
        num_pages=tensor.buffer_num_pages(),
        page_size=page_size,
        zero_scratch_bytes=page_size,  # unused in shard_local: every byte comes from the firmware zero region
        head_pages=0,
        shard_stride=stride,
        all_cores=ttnn.CoreRangeSet([ttnn.CoreRange(c.core, c.core) for c in plans]),
        cores=plans,
    )


def plan(tensor) -> Plan:
    """Work split for a tensor with the output's spec. Every page in [0, P) lands on exactly one core.

    shard_local plans list shard ids instead of pages (start_page = first shard, num_pages = shard count,
    page_stride = shard-id step); every shard in [0, num_shards) lands on exactly one core.
    """
    page_size = tensor.buffer_aligned_page_size()
    if _is_sharded(tensor):
        return _shard_plan(tensor, page_size)
    num_pages = tensor.buffer_num_pages()
    device = tensor.device()
    _, core_range_set = _participating_cores(device, num_pages)

    if REGIME not in ("bank_run_coalesced", "page_split_local_zero"):
        raise ValueError(f"g6_zeros_like: unknown REGIME {REGIME!r}")
    cores = None
    # Bank runs address the DRAM banks' contiguous bytes; an L1-interleaved output takes the page split.
    if REGIME == "bank_run_coalesced" and _is_dram(tensor):
        cores = _bank_run_split(device, core_range_set, num_pages, _num_dram_banks(device))
    if cores is not None:
        regime, all_cores = "bank_run_coalesced", core_range_set
    else:
        regime = "page_split_local_zero"
        all_cores, cores = _page_split(core_range_set, num_pages)

    covered = sorted(
        p for c in cores for p in range(c.start_page, c.start_page + c.num_pages * c.page_stride, c.page_stride)
    )
    assert covered == list(range(num_pages)), f"g6_zeros_like: {regime} does not cover [0, {num_pages}) exactly once"

    max_range_pages = max(c.num_pages for c in cores)
    if regime == "bank_run_coalesced":
        chunk_floor_pages = -(-MIN_BANK_RUN_CHUNK_BYTES // page_size)
        scratch_pages = max(1, min(max(ZERO_SCRATCH_PAGES, chunk_floor_pages), max_range_pages))
    else:
        scratch_pages = 1
    head_pages = max_range_pages if MEM_ZEROS_HEAD_PAGES is None else min(MEM_ZEROS_HEAD_PAGES, max_range_pages)
    return Plan(
        regime=regime,
        num_pages=num_pages,
        page_size=page_size,
        zero_scratch_bytes=scratch_pages * page_size,
        head_pages=head_pages,
        shard_stride=0,
        all_cores=all_cores,
        cores=tuple(cores),
    )


def knobs():
    """Every tunable this module's plan reads: part of every cache key built on a plan."""
    return (
        NUM_CORES_CAP,
        ROW_WISE,
        REGIME,
        BANK_ASSIGNMENT,
        WRITER_PROCESSOR,
        WRITER_NOC,
        ZERO_SCRATCH_PAGES,
        MIN_BANK_RUN_CHUNK_BYTES,
        MEM_ZEROS_HEAD_PAGES,
    )


def cache_key(tensor):
    device = tensor.device()
    grid = device.compute_with_storage_grid_size()
    # A sharded accessor carries the tensor and shard shapes and the bank list in its CT args; the shard
    # spec and the padded shape key them. Interleaved keys stay shape-free (one program per page count).
    sharded = (str(tensor.memory_config()), tuple(tensor.padded_shape)) if _is_sharded(tensor) else None
    return (
        sharded,
        "g6_zeros_like",
        tensor.buffer_num_pages(),
        tensor.buffer_aligned_page_size(),
        tensor.dtype,
        # The accessor's bank kind (DRAM / L1) is a CT arg and picks the regime; the layout changes only what
        # a page is (tile or row), which num_pages and the page size already carry.
        tensor.memory_config().buffer_type,
        grid.x,
        grid.y,
        _num_dram_banks(device),
        knobs(),
    )


# Runtime-arg words a kernel may take (common + unique); the range table must fit in it.
MAX_RUNTIME_ARG_WORDS = 341
# Held dispatch descriptors per program, one per output buffer address (Perf 1). A loop that allocates a new
# output each call cycles through a few freed addresses, so a small memo hits; it is cleared when full.
DESCRIPTOR_MEMO_SIZE = 64


def range_table(p: Plan):
    """[x0, y0, w] and the table: one [start_page, num_pages] pair per cell of the cores' bounding box, row by
    row; cells without a participating core are [0, 0]. The kernel reads its own cell (common args 1 + 2s)."""
    xs = [c.core.x for c in p.cores]
    ys = [c.core.y for c in p.cores]
    x0, y0 = min(xs), min(ys)
    w, h = max(xs) - x0 + 1, max(ys) - y0 + 1
    table = [0] * (2 * w * h)
    for c in p.cores:
        slot = (c.core.y - y0) * w + (c.core.x - x0)
        table[2 * slot] = c.start_page
        table[2 * slot + 1] = c.num_pages
    # A Blackhole worker grid (13 x 10) needs at most 1 + 260 words.
    assert 1 + len(table) <= MAX_RUNTIME_ARG_WORDS, f"g6_zeros_like: range table of {w}x{h} cores does not fit"
    return [x0, y0, w], table


class CachedProgram:
    """A built program whose only per-call input is the output buffer address (common runtime arg 0).

    Perf 1: the dispatch object is a MeshProgramDescriptor held per output address, so a call with an address
    seen before rebuilds nothing (no Python ProgramDescriptor rebuild, no C++ SPMD wrapper copy per call).
    """

    def __init__(self, writer: ttnn.KernelDescriptor, cbs: list, table: list):
        self._writer = writer
        self._cbs = cbs
        self._table = table
        self._memo: dict = {}

    def descriptor_for(self, output_tensor):
        address = output_tensor.buffer_address()
        descriptor = self._memo.get(address)
        if descriptor is None:
            # ProgramDescriptor.kernels is exposed by value: patch the held KernelDescriptor, then assemble.
            self._writer.common_runtime_args = [address] + self._table
            descriptor = ttnn.MeshProgramDescriptor()
            descriptor[ttnn.MeshCoordinateRange(output_tensor.device().shape)] = ttnn.ProgramDescriptor(
                kernels=[self._writer], semaphores=[], cbs=self._cbs
            )
            if len(self._memo) >= DESCRIPTOR_MEMO_SIZE:
                self._memo.clear()
            self._memo[address] = descriptor
        return descriptor


def build(output_tensor) -> CachedProgram:
    p = plan(output_tensor)
    # Sizes the CB, the kernel's zero fill and its bank-run chunk: every zero-sourced byte is filled.
    zero_scratch_bytes = p.zero_scratch_bytes

    cb_zero_page = ttnn.CBDescriptor(
        total_size=zero_scratch_bytes,
        core_ranges=p.all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_ZERO_PAGE,
                data_format=output_tensor.dtype,
                page_size=p.page_size,
            )
        ],
    )

    table_origin, table = range_table(p)
    writer_ct_args = [CB_ZERO_PAGE, p.page_size, zero_scratch_bytes, p.bank_run_stride, p.head_pages, p.shard_stride]
    writer_ct_args.extend(table_origin)
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    # No per-core runtime args: every core reads its range from the common-arg table (see the kernel's setup()).
    writer = ttnn.KernelDescriptor(
        kernel_source=WRITER_KERNEL,
        core_ranges=p.all_cores,
        compile_time_args=writer_ct_args,
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[output_tensor.buffer_address()] + table,
        config=ttnn.DataMovementConfigDescriptor(processor=WRITER_PROCESSOR, noc=WRITER_NOC),
    )
    return CachedProgram(writer, [cb_zero_page], table)


_PROGRAM_CACHE: dict = {}


def get_cached_program(output_tensor) -> CachedProgram:
    key = cache_key(output_tensor)
    program = _PROGRAM_CACHE.get(key)
    if program is None:
        program = build(output_tensor)
        _PROGRAM_CACHE[key] = program
    return program


def get_program_descriptor(output_tensor) -> ttnn.MeshProgramDescriptor:
    return get_cached_program(output_tensor).descriptor_for(output_tensor)
