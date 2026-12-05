# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_squeeze program descriptor — R-copy-bank (op_design.md → Blocking Model).

One CB (`cb_stage`), a reader (NCRISC/NoC0) and a writer (BRISC/NoC1) over the whole
grid. The flat page sequence is enumerated in order q (superblocks of run_pages·NB page
ids, each walked bank-major — see kernels/g6_squeeze_schedule.hpp) and split into
contiguous q-ranges across cores; inside a core the range is cut into blocks of at most
`block_pages` pages (one CB slot, one read barrier / write flush), each block moved as
bank-local runs of <= run_pages pages (one NoC read + one NoC write per run).
"""

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- Blocking-model knobs (single source of truth) ----
# L1 bytes the staging CB may use per core (BB-05 budget for the op is 1 347 776 B).
STAGE_BUDGET_BYTES = 1 << 20
# Slots in cb_stage: reader fills slot k+1 while writer drains slot k.
STAGE_DEPTH = 2
# Minimum number of blocks per core (Overlap lamp). 1 = design Phase 0: the coarsest
# block (whole per-core share if it fits the stage budget). 2 (Refinement 1): both
# cb_stage slots live on every core so read and write overlap; c1 ~-4%, others neutral.
MIN_BLOCKS_PER_CORE = 2
# Core-assignment order of the bank-major q-ranges (Bank-stagger lamp):
#   False = q-range k on the k-th core of the row-wise split (neighbouring cores share a bank);
#   True  = q-ranges transposed over the cores so neighbouring cores sit on different banks.
INTERLEAVE_BANKS_OVER_CORES = True
# Bank-run length of the page order, in bytes (Bank-spread lamp, g6_squeeze_schedule.hpp):
# the page range is cut into superblocks of run_pages * NB page ids (run_pages =
# max(1, BANK_RUN_BYTES // aligned_page)), each walked bank-major, so every core's range
# sweeps all NB banks in coalesced runs of <= run_pages pages instead of streaming one bank.
# 0 = one superblock = pure bank-major order (Phase 0 schedule: longest runs, 1-2 banks/core).
# Measured on BH p150 / 110 cores (Refinement 1): 2 KiB runs win on TILE (c1 -12%, c22 -18%)
# and RM (c28 -30%); 1 KiB / 4 KiB / 8 KiB / 32 KiB runs are slower on c28.
BANK_RUN_BYTES = 2048
# Minimum bytes of input each core moves (Grid-synchronization lamp, Refinement 2): the
# op runs on num_cores = min(grid, ceil(P*A / MIN_BYTES_PER_CORE)) cores, so small cases
# do not pay per-core launch / grid sync on cores that would move only a few KiB.
# 0 = always the whole grid (Phase-0 / Refinement-1 behaviour). Measured null on BH p150
# (Refinement 2): every cap loses — c6 110 cores 2.80 us vs 66/33/17/9 cores 3.74/3.40/
# 3.65/3.93 us; c18 80 cores 1.31 us vs 40/20/10/5 cores 1.34-1.67/1.50-1.74/1.78/2.05 us.
# These shapes are DRAM-rate bound, not launch bound (c6 ablation: no-NoC floor 0.34 us).
MIN_BYTES_PER_CORE = 0

CB_STAGE = 0


def _block_pages(pages_per_core_max: int, aligned_page: int) -> int:
    by_budget = STAGE_BUDGET_BYTES // (STAGE_DEPTH * aligned_page)
    by_share = -(-pages_per_core_max // MIN_BLOCKS_PER_CORE)
    return max(1, min(by_share, by_budget))


def _run_pages(aligned_page: int) -> int:
    return 0 if BANK_RUN_BYTES == 0 else max(1, BANK_RUN_BYTES // aligned_page)


def _work_grid(grid, num_pages: int, aligned_page: int):
    """Core set the page range is split over: the whole grid, or (MIN_BYTES_PER_CORE > 0)
    its first ceil(P*A / MIN_BYTES_PER_CORE) cores row-wise."""
    total = grid.x * grid.y
    if MIN_BYTES_PER_CORE <= 0:
        return grid
    wanted = max(1, -(-(num_pages * aligned_page) // MIN_BYTES_PER_CORE))
    if wanted >= total:
        return grid
    return ttnn.num_cores_to_corerangeset(wanted, grid, True)


def _core_order(cores, device):
    """Core that runs bank-major q-range k, for k = 0..len(cores)-1.

    q-range k lies (mostly) in bank k // m with m = ceil(len / NB) ranges per bank. When
    interleaving, range (bank b, i-th of that bank) goes to the core at row-wise position
    i * NB + b (the transpose), so the cores reading one bank are spread over the grid.
    """
    n = len(cores)
    if not INTERLEAVE_BANKS_OVER_CORES or n <= 1:
        return list(cores)
    # Perf-only heuristic: the kernel's bank mapping uses NUM_DRAM_BANKS (correctness never
    # depends on this value). dram_grid_size().x equals it on WH (12) and BH (8).
    num_banks = device.dram_grid_size().x
    per_bank = -(-n // num_banks)
    keys = sorted(range(n), key=lambda k: (k % per_bank, k // per_bank))
    order = [None] * n
    for position, k in enumerate(keys):
        order[k] = cores[position]
    return order


# BB-07: the program description is built once per call signature. The cache holds the
# kernel + CB descriptors; a repeat call only rewrites the two buffer addresses (the only
# per-call values, carried as common runtime args) and wraps them in a fresh ProgramDescriptor.
_DESCRIPTOR_CACHE = {}


def _cache_key(input_tensor: ttnn.Tensor):
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    # Everything the program depends on: page geometry (from shape, padded shape, layout and
    # dtype), placement, and the grid. `dim` does not reach the program (storage condition).
    return (
        device.id(),
        (grid.x, grid.y),
        tuple(input_tensor.padded_shape),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        input_tensor.buffer_num_pages(),
        input_tensor.buffer_aligned_page_size(),
        # Host knobs that shape the program (so a knob turn never hits a stale program).
        (
            STAGE_BUDGET_BYTES,
            STAGE_DEPTH,
            MIN_BLOCKS_PER_CORE,
            INTERLEAVE_BANKS_OVER_CORES,
            BANK_RUN_BYTES,
            MIN_BYTES_PER_CORE,
        ),
    )


def create_program_descriptor(input_tensor: ttnn.Tensor, output_tensor: ttnn.Tensor) -> ttnn.ProgramDescriptor:
    key = _cache_key(input_tensor)
    cached = _DESCRIPTOR_CACHE.get(key)
    if cached is None:
        cached = _build_descriptors(input_tensor, output_tensor)
        _DESCRIPTOR_CACHE[key] = cached
    reader, writer, cb_stage = cached
    reader.common_runtime_args = [input_tensor.buffer_address()]
    writer.common_runtime_args = [output_tensor.buffer_address()]
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=[cb_stage])


def _build_descriptors(input_tensor: ttnn.Tensor, output_tensor: ttnn.Tensor):
    num_pages = input_tensor.buffer_num_pages()
    aligned_page = input_tensor.buffer_aligned_page_size()
    # Storage condition (validated) makes the page geometry identical on both sides.
    assert output_tensor.buffer_num_pages() == num_pages
    assert output_tensor.buffer_aligned_page_size() == aligned_page

    grid = input_tensor.device().compute_with_storage_grid_size()
    (
        _num_cores,
        all_cores,
        core_group_1,
        core_group_2,
        pages_per_core_g1,
        pages_per_core_g2,
    ) = ttnn.split_work_to_cores(_work_grid(grid, num_pages, aligned_page), num_pages, row_wise=True)

    block_pages = _block_pages(max(pages_per_core_g1, pages_per_core_g2), aligned_page)

    cb_stage = ttnn.CBDescriptor(
        total_size=STAGE_DEPTH * block_pages * aligned_page,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_STAGE,
                data_format=input_tensor.dtype,
                page_size=aligned_page,
            )
        ],
    )

    # Contiguous bank-major q-ranges k = 0..num_cores-1 (sizes from the split's two groups).
    cores = []
    counts = []
    for group, per_core in ((core_group_1, pages_per_core_g1), (core_group_2, pages_per_core_g2)):
        if per_core == 0:
            continue
        group_cores = ttnn.corerange_to_cores(group, None, True)
        cores.extend(group_cores)
        counts.extend([per_core] * len(group_cores))
    core_of_range = _core_order(cores, input_tensor.device())

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    q_start = 0
    for k, per_core in enumerate(counts):
        core = core_of_range[k]
        reader_rt[core.x][core.y] = [q_start, per_core]
        writer_rt[core.x][core.y] = [q_start, per_core]
        q_start += per_core
    assert q_start == num_pages

    common_ct = [CB_STAGE, aligned_page, num_pages, block_pages, _run_pages(aligned_page)]

    reader_ct = list(common_ct)
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    writer_ct = list(common_ct)
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_squeeze_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[input_tensor.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_squeeze_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[output_tensor.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )

    return reader, writer, cb_stage
