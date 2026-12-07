# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_ones ProgramDescriptor (regime R-page, op_design.md "Blocking Model").

Writer-only program: on every active core NUM_WRITERS instances of the same
writer kernel (BRISC/NoC1, and NCRISC/NoC0 when 2) each fill a private region of
`cb_ones_source` once, then write their half of the core's contiguous range of
output pages (in write units of up to the source size), one barrier per block.
No reader, no compute kernel (design: data_movement creation op).
"""

from __future__ import annotations

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
WRITER_SOURCE = str(KERNEL_DIR / "g6_ones_writer.cpp")

# --- Blocking knobs (single source of truth) --------------------------------
# Minimum pages any active core gets; num_cores = min(grid, ceil(num_pages / MIN_PAGES_PER_CORE)).
MIN_PAGES_PER_CORE = 1
# Pages per block (one write barrier per block). None = the core's whole assignment (Phase 0).
MAX_BLOCK_PAGES = None
# Pages of ones resident in cb_ones_source.
SOURCE_PAGES = 1
# Work-split traversal order across the grid.
ROW_WISE = True
# Bytes of ones materialized in L1 (the write source); each page goes out as ceil(page / chunk)
# NoC writes of up to this many bytes, all from the same source. None = the whole page slot
# (one write per page). A small source shrinks the per-core RISC fill on the critical path, which
# only matters when each core writes few pages (c3: fill ~= the write work); with many pages per
# core the fill amortizes and whole-page writes are kept.
WRITE_CHUNK_BYTES = 512
# Chunked writes apply only when no core has more than this many pages (path gate).
WRITE_CHUNK_MAX_CORE_PAGES = 4
# Posted (no-ack) page writes, completed by noc_async_posted_writes_flushed() instead of the ack barrier.
POSTED_WRITES = False
# Rotate each core's walk start by (core_idx % core_pages) pages within its range (catalog bank_stagger).
BANK_STAGGER = False
# R-bankrun: enumerate pages bank by bank so a core's range is runs of same-bank pages, contiguous in
# that bank; consecutive ones go out as one write of up to the source size (SOURCE_PAGES pages; needs
# WRITE_CHUNK off for that core shape). Applies to DRAM-interleaved TILE outputs (page == bank slot).
BANK_MAJOR = False
# Data-movement RISCs writing per core: 1 = BRISC/NoC1 only; 2 = also NCRISC/NoC0 (split_reader
# applied to writes), each taking half of the core's write units.
NUM_WRITERS = 2

# --- CB slots ------------------------------------------------------------------
CB_ONES_SOURCE = 0

# Bytes of ones a region-mode writer (sharded outputs) keeps as its source; writes of whole slots
# coalesce up to this size (a bank region is contiguous).
REGION_SOURCE_BYTES = 8192

# Stored 4-byte word of 1 per dtype (never derived from a float).
ONE_WORD = {
    ttnn.bfloat16: 0x3F803F80,  # two bf16 elements of 1.0
    ttnn.float32: 0x3F800000,
    ttnn.uint32: 0x00000001,
    ttnn.int32: 0x00000001,
    ttnn.uint16: 0x00010001,
    ttnn.uint8: 0x01010101,
    ttnn.int8: 0x01010101,
    # Block-float tiles: 64 B of shared exponents (one per face row) then the mantissas. 1.0 is
    # exponent 127 with the explicit-leading-one mantissa 0b1000000 (bfp8) / 0b100 (bfp4), sign 0.
    ttnn.bfloat8_b: 0x40404040,
    ttnn.bfloat4_b: 0x44444444,
}
# Block-float exponent section per tile: (bytes, stored word).
HEAD = {
    ttnn.bfloat8_b: (64, 0x7F7F7F7F),
    ttnn.bfloat4_b: (64, 0x7F7F7F7F),
}

# writer common RT arg layout: [dst_addr]. No per-core RT args (work split derived in-kernel).

# Destination address modes (kernel addr_mode).
ADDR_ACCESSOR = 0  # interleaved (DRAM or L1): TensorAccessor page ids, split over the grid
ADDR_DRAM_REGION = 1  # DRAM sharded: per-bank regions, split over the grid
ADDR_LOCAL_REGION = 2  # L1 sharded: each shard core fills its own resident region

_DESCRIPTOR_CACHE = {}


def _div_up(a, b):
    return (a + b - 1) // b


def _work_assignment(grid_size, num_pages):
    grid_cores = grid_size.x * grid_size.y
    num_cores = min(grid_cores, _div_up(num_pages, MIN_PAGES_PER_CORE))
    core_grid = ttnn.num_cores_to_corerangeset(num_cores, grid_size, ROW_WISE)
    (_, all_cores, core_group_1, core_group_2, pages_g1, pages_g2) = ttnn.split_work_to_cores(
        core_grid, num_pages, ROW_WISE
    )
    assignment = []
    start = 0
    for group, per_core in ((core_group_1, pages_g1), (core_group_2, pages_g2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, ROW_WISE):
            assignment.append((core, start, per_core))
            start += per_core
    assert start == num_pages, f"g6_ones: work split covers {start} of {num_pages} pages"
    # In-kernel derivation constants: the first n_g1 cores in row-major order (index y * grid_x + x)
    # own pages_g1 pages each, the rest pages_g2; a core's range follows its predecessors'.
    n_g1 = core_group_1.num_cores() if pages_g1 > 0 else 0
    if pages_g2 == 0:
        pages_g2 = pages_g1
    for idx, (core, _, _) in enumerate(assignment):
        assert idx == core.y * grid_size.x + core.x, "g6_ones: work split is not row-major from (0, 0)"
    return all_cores, assignment, n_g1, pages_g1, pages_g2


def _round_up(a, b):
    return _div_up(a, b) * b


def _region_plan(device, out):
    """Sharded output: (mode, cores, bank_ids, region_pages). A bank's allocation is region_pages
    slots of the aligned page size at the buffer address (shard padding included)."""
    mc = out.memory_config()
    is_dram = mc.buffer_type == ttnn.BufferType.DRAM
    align = ttnn.get_dram_alignment() if is_dram else ttnn.get_l1_alignment()
    grid = mc.shard_spec.grid if mc.shard_spec is not None else mc.nd_shard_spec.grid
    cores = ttnn.corerange_to_cores(grid, None, True)
    region_bytes = out.spec.compute_consumed_memory_bytes_per_bank(align, len(cores))
    stride = out.buffer_aligned_page_size()
    assert region_bytes % stride == 0, f"g6_ones: bank region {region_bytes} B is not whole pages of {stride} B"
    region_pages = region_bytes // stride
    if is_dram:
        bank_ids = [core.x for core in cores]
        assert all(core.y == 0 for core in cores), "g6_ones: DRAM shard grid is not one row of banks"
        return ADDR_DRAM_REGION, grid, bank_ids, region_pages
    return ADDR_LOCAL_REGION, grid, [], region_pages


def _build(device, out, grid_size, num_pages, page_size_bytes):
    mc = out.memory_config()
    is_dram = mc.buffer_type == ttnn.BufferType.DRAM
    head_bytes, head_word = HEAD.get(out.dtype, (0, 0))
    one_word = ONE_WORD[out.dtype]
    # Address stride of one page: the buffer's aligned page size. In TILE it equals the tile size;
    # in ROW_MAJOR a page is one row of the last dim and may be shorter than its slot.
    stride = out.buffer_aligned_page_size()
    align = max(ttnn.get_dram_alignment(), ttnn.get_l1_alignment())
    bank_ids = []
    region_pages = 0
    if mc.is_sharded():
        mode, region_grid, bank_ids, region_pages = _region_plan(device, out)
        page_size_bytes = stride  # a region is written slot by slot, alignment padding included
    else:
        mode = ADDR_ACCESSOR

    if mode == ADDR_LOCAL_REGION:
        all_cores = region_grid
        n_g1, pages_g1, pages_g2 = 0, region_pages, region_pages
        max_core_pages = region_pages
    else:
        work_pages = region_pages * len(bank_ids) if mode == ADDR_DRAM_REGION else num_pages
        all_cores, assignment, n_g1, pages_g1, pages_g2 = _work_assignment(grid_size, work_pages)
        max_core_pages = max(core_pages for _, _, core_pages in assignment)

    # Write chunk: whole alignment units (keeps NoC src/dst alignment), clamped to one page slot.
    # Chunking only for a uniform pattern on the interleaved path (a block-float slot is patterned).
    slot = _round_up(stride, align)
    use_chunk = (
        mode == ADDR_ACCESSOR
        and head_bytes == 0
        and WRITE_CHUNK_BYTES is not None
        and max_core_pages <= WRITE_CHUNK_MAX_CORE_PAGES
    )
    write_chunk_bytes = _round_up(WRITE_CHUNK_BYTES, align) if use_chunk else slot
    write_chunk_bytes = max(align, min(write_chunk_bytes, slot))
    if write_chunk_bytes < slot:
        fill_bytes = write_chunk_bytes
    elif mode == ADDR_ACCESSOR:
        fill_bytes = SOURCE_PAGES * slot
    else:
        # Region: whole slots, enough to coalesce a run of up to REGION_SOURCE_BYTES.
        source_pages = max(1, min(max_core_pages, REGION_SOURCE_BYTES // stride))
        fill_bytes = source_pages * stride
    if head_bytes:
        assert slot == stride and fill_bytes % stride == 0, "g6_ones: block-float slot must be the page"
    fill_bytes = _round_up(fill_bytes, align)
    if head_bytes:
        fill_bytes = _div_up(fill_bytes, stride) * stride
    write_chunk_bytes = min(write_chunk_bytes, page_size_bytes) if mode != ADDR_ACCESSOR else write_chunk_bytes
    bank_major = BANK_MAJOR and mode == ADDR_ACCESSOR and is_dram and page_size_bytes == stride
    if mode == ADDR_ACCESSOR:
        merge_kind = 1 if is_dram else 0
    else:
        merge_kind = 2

    cb_ones_source = ttnn.CBDescriptor(
        total_size=NUM_WRITERS * fill_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_ONES_SOURCE, data_format=ttnn.uint32, page_size=fill_bytes)
        ],
    )

    def writer_ct_args(writer_id):
        args = [
            CB_ONES_SOURCE,
            one_word,
            head_bytes,
            head_word,
            page_size_bytes,
            stride,
            fill_bytes,
            write_chunk_bytes,
            int(POSTED_WRITES),
            int(BANK_STAGGER),
            int(bank_major),
            num_pages,
            writer_id,
            NUM_WRITERS,
            grid_size.x,
            n_g1,
            pages_g1,
            pages_g2,
            0 if MAX_BLOCK_PAGES is None else MAX_BLOCK_PAGES,
            mode,
            merge_kind,
            region_pages,
            len(bank_ids),
            *bank_ids,
        ]
        args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        return args

    dst_addr = out.buffer_address()

    # Writer 0 on BRISC/NoC1, writer 1 on NCRISC/NoC0; same source. dst_addr (the only per-call
    # value) is the one COMMON runtime arg; there are no per-core runtime args: each core derives its
    # page range from its logical (x, y) and the split constants above. On a program-cache hit
    # ttnn.generic_op then re-applies one word per kernel instead of 2 x num_cores vectors.
    configs = [ttnn.WriterConfigDescriptor(), ttnn.ReaderConfigDescriptor()][:NUM_WRITERS]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=WRITER_SOURCE,
            core_ranges=all_cores,
            compile_time_args=writer_ct_args(writer_id),
            common_runtime_args=[dst_addr],
            config=config,
        )
        for writer_id, config in enumerate(configs)
    ]
    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb_ones_source])
    return descriptor, list(descriptor.kernels)


def knob_key():
    """Every module knob that shapes the program (part of every cache key; knobs may be overridden at run time)."""
    return (
        MIN_PAGES_PER_CORE,
        MAX_BLOCK_PAGES,
        SOURCE_PAGES,
        ROW_WISE,
        WRITE_CHUNK_BYTES,
        WRITE_CHUNK_MAX_CORE_PAGES,
        POSTED_WRITES,
        BANK_STAGGER,
        BANK_MAJOR,
        NUM_WRITERS,
        REGION_SOURCE_BYTES,
    )


def patch_dst_addr(kernels, dst_addr):
    """Write the one per-call value. nanobind returns a copy of common_runtime_args, so assign the
    list; `kernels` are references into the cached descriptor's kernel vector."""
    dst = [dst_addr]
    for kernel in kernels:
        kernel.common_runtime_args = dst


def get_program_descriptor_entry(device, out):
    """Return the cached (descriptor, kernels) entry for `out`, with dst_addr patched to out's buffer."""
    grid_size = device.compute_with_storage_grid_size()
    num_pages = out.buffer_num_pages()
    page_size_bytes = out.buffer_page_size()
    key = (
        id(device),
        grid_size.x,
        grid_size.y,
        num_pages,
        page_size_bytes,
        out.dtype,
        out.layout,
        out.memory_config(),
        tuple(out.padded_shape),
    ) + knob_key()
    entry = _DESCRIPTOR_CACHE.get(key)
    if entry is None:
        entry = _build(device, out, grid_size, num_pages, page_size_bytes)
        _DESCRIPTOR_CACHE[key] = entry
        return entry
    patch_dst_addr(entry[1], out.buffer_address())
    return entry


def get_program_descriptor(device, out):
    """Return the (cached) descriptor for `out`, with dst_addr patched to out's buffer."""
    return get_program_descriptor_entry(device, out)[0]
