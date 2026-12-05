# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_split — ProgramDescriptor.

One program, two data-movement kernels, one CB (no compute kernel — op_design.md):

    reader (NCRISC/NoC0): x pages [p_begin, p_begin+n) -> cb_page_stage, block_tiles per push
    writer (BRISC/NoC1):  cb_page_stage -> out_k page q, decoded by a carry cursor

Work split: contiguous flat-page ranges over the full compute grid
(``ttnn.split_work_to_cores(grid, P, row_wise=True)``).

Blocking knobs (single source of truth, see ``_plan``):
    BLOCK_TILES      pages per CB push / read barrier / write flush (clamped to the
                     largest per-core assignment)
    CB_DEPTH_BLOCKS  blocks in flight in cb_page_stage (2 = double buffer)

Buffer addresses live only in common runtime args (reader: [x_addr], writer:
[piece_addr_0 .. piece_addr_{K-1}]) so a cached descriptor is refreshed by patching
K+1 words.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- Blocking knobs (host constants; the effective values are computed once in _plan) ---
BLOCK_TILES = 16
CB_DEPTH_BLOCKS = 2
BANK_AFFINE = False  # True: walk x pages bank class by bank class (stride = #DRAM banks), coalescing in-bank runs
READ_TRIDS = 0  # 0 = one drain-all read barrier per block; >= 2 = trid sliding window of that depth
WRITE_TRIDS = 0  # 0 = one writes-flushed per block; >= 2 = write-trid sliding window of that depth

# --- Mechanism caps ---
MAX_PIECES = 256  # piece base addresses travel as writer common RT args
L1_BUDGET_BYTES = 1347776

CB_PAGE_STAGE = 0  # x tile pages staged between the reader and the writer


def geometry(shape, split_size, d):
    """Tile-page geometry of the split (tile_aligned regime).

    Returns dict with A (tile-page extents), P, outer, A_d, inner, T, K, lt_last.
    """
    n0, n1, n2, n3 = (int(v) for v in shape)
    A = (n0, n1, math.ceil(n2 / 32), math.ceil(n3 / 32))
    P = A[0] * A[1] * A[2] * A[3]
    A_d = A[d]
    inner = 1
    for v in A[d + 1 :]:
        inner *= v
    outer = P // (A_d * inner)
    T = split_size if d < 2 else split_size // 32
    N_d = int(shape[d])
    K = max(math.ceil(N_d / split_size), 1)
    lt_last = A_d - (K - 1) * T
    return {"A": A, "P": P, "outer": outer, "A_d": A_d, "inner": inner, "T": T, "K": K, "lt_last": lt_last}


def effective_cb_depth_blocks():
    """CB ring depth in blocks: room for the reader's trid window plus the writer's."""
    if not (READ_TRIDS or WRITE_TRIDS):
        return CB_DEPTH_BLOCKS
    return max(CB_DEPTH_BLOCKS, max(READ_TRIDS, 1) + max(WRITE_TRIDS, 1))


def walk_start_page(t, P, stride):
    """Input page at position t of the walk that visits bank class 0, 1, ... (stride S).

    Class b holds pages b, b+S, b+2S, ... < P, i.e. ceil((P - b) / S) pages. S = 1 is the
    plain contiguous order (page t).
    """
    b = 0
    while True:
        n_b = (P - b + stride - 1) // stride
        if t < n_b:
            return b + t * stride
        t -= n_b
        b += 1


def plan_work(P, grid, num_dram_banks=1):
    """Work distribution + effective block knobs. Single source of truth for every knob."""
    (num_cores, all_cores, group_1, group_2, pages_g1, pages_g2) = ttnn.split_work_to_cores(grid, P, row_wise=True)
    max_pages_per_core = max(pages_g1, pages_g2)
    block_tiles = max(1, min(BLOCK_TILES, max_pages_per_core))
    read_trids = READ_TRIDS
    cb_depth_blocks = effective_cb_depth_blocks()
    return {
        "num_cores": num_cores,
        "all_cores": all_cores,
        "group_1": group_1,
        "group_2": group_2,
        "pages_g1": pages_g1,
        "pages_g2": pages_g2,
        "max_pages_per_core": max_pages_per_core,
        "block_tiles": block_tiles,
        "cb_depth_blocks": cb_depth_blocks,
        "read_trids": read_trids,
        "write_trids": WRITE_TRIDS,
        "bank_stride": num_dram_banks if BANK_AFFINE else 1,
    }


def l1_footprint_bytes(block_tiles, cb_depth_blocks, page_size):
    return cb_depth_blocks * block_tiles * page_size


class CachedProgram:
    """Shape-only parts of the program; addresses are patched on every call."""

    def __init__(self, reader_kernel, writer_kernel, cbs, K):
        self.reader_kernel = reader_kernel
        self.writer_kernel = writer_kernel
        self.cbs = cbs
        self.K = K

    def descriptor(self, input_tensor, pieces):
        assert len(pieces) == self.K
        self.reader_kernel.common_runtime_args = [input_tensor.buffer_address()]
        self.writer_kernel.common_runtime_args = [p.buffer_address() for p in pieces]
        return ttnn.ProgramDescriptor(
            kernels=[self.reader_kernel, self.writer_kernel],
            semaphores=[],
            cbs=self.cbs,
        )


def build_program(input_tensor, pieces, split_size, d) -> CachedProgram:
    device = input_tensor.device()
    geo = geometry(input_tensor.shape, split_size, d)
    grid = device.compute_with_storage_grid_size()
    work = plan_work(geo["P"], grid, ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks)
    bank_stride = work["bank_stride"]

    page_size = input_tensor.buffer_page_size()
    for p in pieces:
        assert p.buffer_page_size() == page_size, "pieces must share x's page size"

    block_tiles = work["block_tiles"]
    cb_depth_blocks = work["cb_depth_blocks"]
    all_cores = work["all_cores"]

    # ---- CB: the only buffer (ring of cb_depth_blocks blocks) ----
    cb_page_stage = ttnn.CBDescriptor(
        total_size=cb_depth_blocks * block_tiles * page_size,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_PAGE_STAGE,
                data_format=input_tensor.dtype,
                page_size=page_size,
            )
        ],
    )

    # ---- per-core flat-page ranges (row_wise order matches split_work_to_cores) ----
    num_cores = work["num_cores"]
    n_g1 = work["group_1"].num_cores()
    cores = ttnn.grid_to_cores(num_cores, grid.x, grid.y, True)
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    # Chunk j of the walk goes to core order[j]. With bank affinity, consecutive chunks
    # (same bank class) are dealt to cores bank_stride apart so a bank's readers are
    # spread over the grid rather than clustered next to each other.
    order = sorted(range(num_cores), key=lambda c: (c % bank_stride, c // bank_stride))
    t_begin = 0  # position in the walk order (== page index when bank_stride == 1)
    for j, idx in enumerate(order):
        core = cores[idx]
        n = work["pages_g1"] if j < n_g1 else work["pages_g2"]
        p_begin = walk_start_page(t_begin, geo["P"], bank_stride)
        reader_rt[core.x][core.y] = [p_begin, n]
        writer_rt[core.x][core.y] = [p_begin, n]
        t_begin += n
    assert t_begin == geo["P"], f"work split covers {t_begin} of {geo['P']} pages"

    # ---- kernels ----
    reader_ct = [CB_PAGE_STAGE, block_tiles, work["read_trids"], cb_depth_blocks, bank_stride, geo["P"]]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())

    out_ct = ttnn.TensorAccessorArgs(pieces[0]).get_compile_time_args()
    for p in pieces[1:]:
        assert list(ttnn.TensorAccessorArgs(p).get_compile_time_args()) == list(
            out_ct
        ), "all pieces must share one TensorAccessorArgs CT set"
    writer_ct = [
        CB_PAGE_STAGE,
        block_tiles,
        geo["A_d"],
        geo["inner"],
        geo["T"],
        geo["K"],
        geo["lt_last"],
        bank_stride,
        geo["P"],
    ]
    writer_ct += [work["write_trids"], cb_depth_blocks]
    writer_ct.extend(out_ct)

    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_split_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_split_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * geo["K"],
        config=ttnn.WriterConfigDescriptor(),
    )
    return CachedProgram(reader_kernel, writer_kernel, [cb_page_stage], geo["K"])
