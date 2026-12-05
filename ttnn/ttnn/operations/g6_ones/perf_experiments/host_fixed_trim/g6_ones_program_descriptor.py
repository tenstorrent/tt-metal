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

# Stored 4-byte word of 1 per dtype (never derived from a float).
ONE_WORD = {
    ttnn.bfloat16: 0x3F803F80,  # two bf16 elements of 1.0
    ttnn.float32: 0x3F800000,
    ttnn.uint32: 0x00000001,
}

# writer RT arg layout: [dst_addr, start_page, block_pages, num_blocks_this_core, last_block_pages, core_idx]
RT_DST_ADDR = 0

_DESCRIPTOR_CACHE = {}


def _div_up(a, b):
    return (a + b - 1) // b


def _block_plan(core_pages):
    block_pages = core_pages if MAX_BLOCK_PAGES is None else max(1, min(core_pages, MAX_BLOCK_PAGES))
    num_blocks = _div_up(core_pages, block_pages)
    last_block_pages = core_pages - (num_blocks - 1) * block_pages
    return block_pages, num_blocks, last_block_pages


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
    return all_cores, assignment


def _build(device, out, grid_size, num_pages, page_size_bytes):
    # Bank-slot stride of one output page: the buffer's aligned page size. In TILE it equals the
    # tile size; in ROW_MAJOR a page is one row of the last dim and may be shorter than its slot.
    # The source region is one slot, the NoC write is the logical page_size_bytes.
    source_bytes = _div_up(out.buffer_aligned_page_size(), ttnn.get_dram_alignment()) * ttnn.get_dram_alignment()
    all_cores, assignment = _work_assignment(grid_size, num_pages)
    # Write chunk: whole DRAM-alignment units (keeps NoC src/dst alignment), clamped to one slot.
    align = ttnn.get_dram_alignment()
    max_core_pages = max(core_pages for _, _, core_pages in assignment)
    use_chunk = WRITE_CHUNK_BYTES is not None and max_core_pages <= WRITE_CHUNK_MAX_CORE_PAGES
    write_chunk_bytes = _div_up(WRITE_CHUNK_BYTES, align) * align if use_chunk else source_bytes
    write_chunk_bytes = max(align, min(write_chunk_bytes, source_bytes))
    # Per-writer source region: one chunk when chunking, else SOURCE_PAGES page slots.
    fill_bytes = write_chunk_bytes if write_chunk_bytes < source_bytes else SOURCE_PAGES * source_bytes
    bank_major = BANK_MAJOR and page_size_bytes == source_bytes

    cb_ones_source = ttnn.CBDescriptor(
        total_size=NUM_WRITERS * fill_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_ONES_SOURCE, data_format=out.dtype, page_size=fill_bytes)
        ],
    )

    def writer_ct_args(writer_id):
        args = [
            CB_ONES_SOURCE,
            ONE_WORD[out.dtype],
            page_size_bytes,
            source_bytes,
            fill_bytes,
            write_chunk_bytes,
            int(POSTED_WRITES),
            int(BANK_STAGGER),
            int(bank_major),
            num_pages,
            writer_id,
            NUM_WRITERS,
        ]
        args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        return args

    dst_addr = out.buffer_address()
    writer_rt_args = ttnn.RuntimeArgs()
    cores = []
    for core_idx, (core, start_page, core_pages) in enumerate(assignment):
        block_pages, num_blocks, last_block_pages = _block_plan(core_pages)
        writer_rt_args[core.x][core.y] = [dst_addr, start_page, block_pages, num_blocks, last_block_pages, core_idx]
        cores.append((core.x, core.y))

    # Writer 0 on BRISC/NoC1, writer 1 on NCRISC/NoC0; same source, same per-core RT args.
    configs = [ttnn.WriterConfigDescriptor(), ttnn.ReaderConfigDescriptor()][:NUM_WRITERS]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=WRITER_SOURCE,
            core_ranges=all_cores,
            compile_time_args=writer_ct_args(writer_id),
            runtime_args=writer_rt_args,
            config=config,
        )
        for writer_id, config in enumerate(configs)
    ]
    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb_ones_source])
    return descriptor, cores


def _structural_key(device, grid_size, num_pages, page_size_bytes, out):
    return (
        id(device),
        grid_size.x,
        grid_size.y,
        num_pages,
        page_size_bytes,
        out.dtype,
        out.layout,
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
    )


def patch_program_descriptor(entry, out):
    """Patch `out`'s buffer address into a cached (descriptor, cores) entry and return the descriptor."""
    descriptor, cores = entry
    dst_addr = out.buffer_address()
    for kernel in descriptor.kernels:
        rt = kernel.runtime_args
        for x, y in cores:
            rt[x][y][RT_DST_ADDR] = dst_addr
    return descriptor


def dst_addr_slots(entry):
    """The arg vectors holding dst_addr, as live views into the cached descriptor.

    Resolved once per entry: walking descriptor.kernels -> runtime_args -> [x][y] through
    nanobind on every call costs ~0.35 us per (kernel, core); writing through a held view
    costs ~0.05 us. The descriptor is never restructured after _build, so the views stay valid
    (each keeps the descriptor alive).
    """
    descriptor, cores = entry
    return [kernel.runtime_args[x][y] for kernel in descriptor.kernels for x, y in cores]


def get_program_descriptor_entry(device, out):
    """Return (descriptor patched for `out`, cache entry); builds on a structural-key miss."""
    grid_size = device.compute_with_storage_grid_size()
    num_pages = out.buffer_num_pages()
    page_size_bytes = out.buffer_page_size()
    key = _structural_key(device, grid_size, num_pages, page_size_bytes, out)
    entry = _DESCRIPTOR_CACHE.get(key)
    if entry is None:
        entry = _build(device, out, grid_size, num_pages, page_size_bytes)
        # The structural key decides the program, so it stands in for generic_op's walk of the
        # whole descriptor (kernels, CT args, core ranges, CBs) on every call. The program cache
        # is per device and generic_op folds its own type hash on top.
        entry[0].custom_program_hash = hash(("g6_ones",) + key[1:]) & 0xFFFFFFFFFFFFFFFF
        _DESCRIPTOR_CACHE[key] = entry
        return entry[0], entry
    return patch_program_descriptor(entry, out), entry


def get_program_descriptor(device, out):
    """Return the (cached) descriptor for `out`, with dst_addr patched to out's buffer."""
    return get_program_descriptor_entry(device, out)[0]


def knob_key():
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
    )


# Per-call fast path of g6_ones(): (id(device), shape, id(dtype), id(layout)) ->
# (knob_key, TensorSpec, descriptor, dst_addr slots). A hit whose knob_key no longer matches
# the module knobs is treated as a miss (tuning sweeps reassign the knobs at runtime).
_CALL_CACHE = {}
