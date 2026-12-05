# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_chunk — ProgramDescriptor (op_design.md, regime "flat-page-range staged copy").

One program, two data-movement kernels, one CB, no compute kernel:

    reader (NCRISC / NoC0): x pages [start_page, start_page + core_pages) -> cb_page_stage,
                            block_tiles pages per CB push (load_block)
    writer (BRISC / NoC1):  cb_page_stage -> piece_k page q, routed by a carry cursor (store_block)

Work split: contiguous flat-page ranges over the full compute grid
(``ttnn.split_work_to_cores(grid, total_pages, row_wise=True)``).

Blocking knobs — single source of truth; every dependent quantity (CB capacity, per-core
trip counts, CT arg ``block_tiles``) is derived from them in ``plan_work``:
    BLOCK_TILES      pages per CB slot / read barrier / write flush, clamped to the
                     largest per-core assignment
    CB_DEPTH_BLOCKS  blocks in flight in cb_page_stage (2 = double buffer)
    BANK_STAGGER     rotate each core's walk start inside its own range so core idx starts
                     on DRAM bank idx % num_banks (catalog `bank_stagger`); False = in order
    READER_NOC / WRITER_NOC  NoC per data-movement kernel (None = config default)
    WRITE_BLOCK_ROTATE  writer issues each block starting at this slot offset and wraps,
                     de-correlating its DRAM bank from the reader's; 0 = in order
    grid             core grid the split spans (defaults to the full compute grid)

Buffer addresses never enter CT args or the cache key; they travel as common runtime args
(reader: [x_addr]; writer: [piece_addr_0 .. piece_addr_{P-1}]) and are patched on every call.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- Blocking knobs (host constants) ---
BLOCK_TILES = 16
CB_DEPTH_BLOCKS = 2
BANK_STAGGER = False
WRITE_BLOCK_ROTATE = 0
# NoC per data-movement RISC: None keeps the Reader/WriterConfigDescriptor default;
# "NOC_0" / "NOC_1" pins it (reader stays on NCRISC, writer on BRISC).
READER_NOC = None
WRITER_NOC = None

# --- Mechanism caps ---
# Piece base addresses travel as writer common RT args (one word per piece). The design's
# 1024 exceeds tt-metal's portable runtime-arg floor (max_runtime_args = 341 words,
# tt_metal/api/tt-metalium/kernel_types.hpp), so the cap is lowered to 256 (BB-04).
MAX_PIECES = 256
L1_BUDGET_BYTES = 1347776

CB_PAGE_STAGE = 0  # x tile pages staged between reader and writer


def canonical_dim(dim, rank):
    return dim + rank if dim < 0 else dim


def split_params(n_d, chunks):
    """S (split size), P (pieces), L_last (last piece length) of torch.chunk."""
    S = math.ceil(n_d / chunks)
    P = max(math.ceil(n_d / S), 1)
    return S, P, n_d - S * (P - 1)


def geometry(shape, chunks, d):
    """Tile-page geometry (tile_aligned regime) of chunking `shape` along canonical dim d.

    The shape is padded to rank 4 by prepending size-1 dims, which leaves the page order
    unchanged. Returns A, total_pages, outer, A_d, inner, T, S, P, lt_last.
    """
    shape = [int(v) for v in shape]
    r = len(shape)
    r_pad = 4 - r
    d4 = d + r_pad
    n4 = [1] * r_pad + shape
    A = (n4[0], n4[1], math.ceil(n4[2] / 32), math.ceil(n4[3] / 32))
    total_pages = A[0] * A[1] * A[2] * A[3]
    A_d = A[d4]
    inner = math.prod(A[d4 + 1 :])
    outer = math.prod(A[:d4])
    S, P, _ = split_params(shape[d], chunks)
    if d4 < 2:
        T = S
    else:
        assert P == 1 or S % 32 == 0, "tile_aligned cut expected"
        T = S // 32
    lt_last = A_d - (P - 1) * T
    return {
        "A": A,
        "total_pages": total_pages,
        "outer": outer,
        "A_d": A_d,
        "inner": inner,
        "T": T,
        "S": S,
        "P": P,
        "lt_last": lt_last,
    }


def plan_work(total_pages, grid):
    """Work distribution + effective block knobs (single source of truth for every knob)."""
    (num_cores, all_cores, group_1, group_2, pages_g1, pages_g2) = ttnn.split_work_to_cores(
        grid, total_pages, row_wise=True
    )
    core_pages_max = max(pages_g1, pages_g2)
    block_tiles = max(1, min(BLOCK_TILES, core_pages_max))
    return {
        "num_cores": num_cores,
        "all_cores": all_cores,
        "group_1": group_1,
        "group_2": group_2,
        "pages_g1": pages_g1,
        "pages_g2": pages_g2,
        "core_pages_max": core_pages_max,
        "block_tiles": block_tiles,
        "cb_depth_blocks": CB_DEPTH_BLOCKS,
        "bank_stagger": BANK_STAGGER,
        "write_rot": WRITE_BLOCK_ROTATE if WRITE_BLOCK_ROTATE < block_tiles else 0,
    }


def walk_rotation(core_idx, start_page, core_pages, num_banks, enabled):
    """Pages to skip into [start_page, start_page + core_pages) before wrapping, so the
    core's first page lands on bank core_idx % num_banks (interleaved page p -> bank p % nb)."""
    if not enabled or core_pages == 0:
        return 0
    return ((core_idx - start_page) % num_banks) % core_pages


def _dm_config(default_cls, processor, noc_name):
    if noc_name is None:
        return default_cls()
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=getattr(ttnn.NOC, noc_name))


def l1_footprint_bytes(block_tiles, cb_depth_blocks, page_size):
    return cb_depth_blocks * block_tiles * page_size


class CachedProgram:
    """Shape-only parts of the program; buffer addresses are patched on every call."""

    def __init__(self, reader_kernel, writer_kernel, cbs, P):
        self.reader_kernel = reader_kernel
        self.writer_kernel = writer_kernel
        self.cbs = cbs
        self.P = P

    def descriptor(self, input_tensor, pieces):
        assert len(pieces) == self.P
        self.reader_kernel.common_runtime_args = [input_tensor.buffer_address()]
        self.writer_kernel.common_runtime_args = [p.buffer_address() for p in pieces]
        return ttnn.ProgramDescriptor(
            kernels=[self.reader_kernel, self.writer_kernel],
            semaphores=[],
            cbs=self.cbs,
        )


def build_program(input_tensor, pieces, chunks, d, grid=None) -> CachedProgram:
    device = input_tensor.device()
    geo = geometry(input_tensor.shape, chunks, d)
    assert geo["P"] == len(pieces)
    assert geo["total_pages"] == input_tensor.buffer_num_pages(), "page grid disagrees with x's buffer"
    if grid is None:
        grid = device.compute_with_storage_grid_size()
    work = plan_work(geo["total_pages"], grid)

    page_size = input_tensor.buffer_page_size()
    for p in pieces:
        assert p.buffer_page_size() == page_size, "pieces must share x's page size"

    block_tiles = work["block_tiles"]
    cb_depth_blocks = work["cb_depth_blocks"]
    all_cores = work["all_cores"]

    # ---- the only CB: ring of cb_depth_blocks slots of block_tiles pages ----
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

    # ---- per-core contiguous flat-page ranges (row_wise order matches split_work_to_cores) ----
    num_cores = work["num_cores"]
    n_g1 = work["group_1"].num_cores()
    cores = ttnn.grid_to_cores(num_cores, grid.x, grid.y, True)
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    start_page = 0
    for idx, core in enumerate(cores):
        core_pages = work["pages_g1"] if idx < n_g1 else work["pages_g2"]
        rot = walk_rotation(idx, start_page, core_pages, num_banks, work["bank_stagger"])
        reader_rt[core.x][core.y] = [start_page, core_pages, rot]
        writer_rt[core.x][core.y] = [start_page, core_pages, rot]
        start_page += core_pages
    assert start_page == geo["total_pages"], f"work split covers {start_page} of {geo['total_pages']} pages"

    # ---- kernels ----
    reader_ct = [CB_PAGE_STAGE, block_tiles]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())

    out_ct = list(ttnn.TensorAccessorArgs(pieces[0]).get_compile_time_args())
    for p in pieces[1:]:
        assert (
            list(ttnn.TensorAccessorArgs(p).get_compile_time_args()) == out_ct
        ), "all pieces must share one TensorAccessorArgs CT set"
    writer_ct = [
        CB_PAGE_STAGE,
        block_tiles,
        geo["inner"],
        geo["A_d"],
        geo["T"],
        geo["P"],
        geo["lt_last"],
        work["write_rot"],
    ]
    writer_ct.extend(out_ct)

    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=_dm_config(ttnn.ReaderConfigDescriptor, ttnn.DataMovementProcessor.RISCV_1, READER_NOC),
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * geo["P"],
        config=_dm_config(ttnn.WriterConfigDescriptor, ttnn.DataMovementProcessor.RISCV_0, WRITER_NOC),
    )
    return CachedProgram(reader_kernel, writer_kernel, [cb_page_stage], geo["P"])
