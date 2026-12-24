# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptor for rms_norm_rows (regime R1 of op_design.md).

Every core owns one block of `block_rows x block_cols` tiles (a row-group g x a hidden block j), holds it
resident in L1, accumulates its partial sums of squares, exchanges them with the other `num_col_blocks` cores
of its row-group, and normalizes its own block.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- CB slots (semantic names; indices are arbitrary distinct slots) ----
CB_X = 0  # input tiles of this core's block (resident)
CB_GAMMA = 1  # gamma tiles of this core's hidden block (row 0 of faces 0/1 only)
CB_SQ_PARTIAL = 2  # per tile-row partial sum of squares (fp32), sent to row-group peers
CB_GATHER = 3  # all peers' partials, slot r*num_col_blocks + j (fp32, remote-written)
CB_AUX_ZERO = 4  # TileSum auxiliary zero tile
CB_RSTD = 5  # per tile-row 1/sqrt(mean + eps) (fp32)
CB_XG = 6  # x * gamma, unrounded (fp32)
CB_OUT = 7  # output tiles streamed to the writer

SEM_GATHER = 0  # counts peer partials landed in CB_GATHER
SEM_GAMMA = 1  # counts column peers whose gamma rows landed in CB_GAMMA (writer_shared mode)
SEM_OUT_READY = 2  # output rows the writer has published to the reader (split output stream)
SEM_OUT_DONE = 3  # output rows whose reader half is flushed
SEM_X_READY = 4  # x rows whose writer (NoC1) share of reads has landed in cb_x (split input reads)

# ---- knobs (single source of truth) ----
OUT_DEPTH_ROWS = 2  # cb_out depth in block rows: writer drains row i while compute packs row i+1
L1_BUDGET_BYTES = 1_100_000  # per-core CB budget for the one-resident-block regime
# Split output stream: each core's writer (BRISC/NoC1) stores the first wr_tiles of every output row, its reader
# (NCRISC/NoC0, idle after the combine) the rest. NoC1's write paths to DRAM load up toward high logical x/y and
# NoC0's the mirror way, so the writer's share falls with x and y. Least-squares fit of a measured per-core table on
# Blackhole 12x10 (perf 1, perf_experiments/split_output_writes): frac = clamp(a + bx * x + by * y, 0, 1).
WRITE_SPLIT_COEFFS = (1.045, -0.0446, -0.0116)
BANK_STAGGER = 1  # rotate each core's start column within a row so cores don't hit the same DRAM bank
# NoC per data-movement kernel (reader on NCRISC, writer on BRISC).
READER_NOC = ttnn.NOC.NOC_0
WRITER_NOC = ttnn.NOC.NOC_1
# Which data-movement kernel fetches gamma (the single producer of cb_gamma):
#   "writer" (at kernel start, overlapping the x reads), "reader_first" (ahead of x), "reader_after" (after x),
#   "writer_shared" (writer, each gamma tile fetched once per hidden-block column and forwarded to the column peers).
GAMMA_FETCH_RISC = "writer_shared"
_GAMMA_READER_MODE = {"writer": 0, "reader_first": 1, "reader_after": 2, "writer_shared": 0}
_GAMMA_WRITER_MODE = {"writer": 1, "reader_first": 0, "reader_after": 0, "writer_shared": 2}


@dataclass(frozen=True)
class Split:
    num_row_groups: int
    num_col_blocks: int
    block_rows: int
    block_cols: int


def _footprint_bytes(block_rows, block_cols, num_col_blocks):
    bf16_tile, fp32_tile = ttnn.tile_size(ttnn.bfloat16), ttnn.tile_size(ttnn.float32)
    return (
        bf16_tile * block_rows * block_cols  # cb_x
        + bf16_tile * block_cols  # cb_gamma
        + fp32_tile * block_rows  # cb_sq_partial
        + fp32_tile * block_rows * num_col_blocks  # cb_gather
        + fp32_tile  # cb_aux_zero
        + fp32_tile * block_rows  # cb_rstd
        + fp32_tile * block_rows * block_cols  # cb_xg
        + bf16_tile * OUT_DEPTH_ROWS * block_cols  # cb_out
    )


def _choose_split(tensor_row_tiles, tensor_col_tiles, num_cores):
    """Minimize the busiest core's traffic in tiles: its block (x in + out) plus its exchange
    (block_rows partial tiles to/from each of n peers); tie-break on smaller fan-in (op_design.md, Axes)."""
    best = None
    for n in range(1, min(tensor_col_tiles, num_cores) + 1):
        block_cols = math.ceil(tensor_col_tiles / n)
        n_eff = math.ceil(tensor_col_tiles / block_cols)
        row_groups_max = num_cores // n_eff
        if row_groups_max == 0:
            continue
        block_rows = math.ceil(tensor_row_tiles / min(tensor_row_tiles, row_groups_max))
        num_row_groups = math.ceil(tensor_row_tiles / block_rows)
        if _footprint_bytes(block_rows, block_cols, n_eff) > L1_BUDGET_BYTES:
            continue
        key = (block_rows * block_cols + block_rows * n_eff, n_eff)
        if best is None or key < best[0]:
            best = (key, Split(num_row_groups, n_eff, block_rows, block_cols))
    if best is None:
        raise RuntimeError(
            f"rms_norm_rows: [{tensor_row_tiles * 32}, {tensor_col_tiles * 32}] needs more than one resident block per "
            f"core (L1 budget {L1_BUDGET_BYTES} B); multi-block per core is a pending refinement"
        )
    return best[1]


def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _cb(index, num_pages, dtype, core_ranges):
    page = ttnn.tile_size(dtype)
    return ttnn.CBDescriptor(
        total_size=num_pages * page,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


import os  # TEMP-ABLATION

# split_input_reads experiment knobs (env):
#   SPLIT_RD_FRAC     fraction of each x row the writer (BRISC/NoC1) reads; the reader (NCRISC/NoC0) the rest.
#   SPLIT_RD_FORMULA  "a,bx,by": frac = clamp(a + bx*x + by*y) over logical core coords (overrides FRAC).
#   SPLIT_RD_MAP      per-core override "x,y:frac;..." (logical coords).
_RD_FRAC = float(os.environ.get("SPLIT_RD_FRAC", "0"))
_RD_FORMULA = [float(v) for v in os.environ.get("SPLIT_RD_FORMULA", "").split(",") if v]
_RD_MAP = {
    tuple(int(t) for t in kv.split(":")[0].split(",")): float(kv.split(":")[1])
    for kv in os.environ.get("SPLIT_RD_MAP", "").split(";")
    if kv
}
_ABL = [a for a in os.environ.get("RMS_ABLATE", "").split(",") if a]  # TEMP-ABLATION
_ABL_DM = [("ABL_" + a.upper(), "1") for a in _ABL if a in ("reads", "writes", "exch")]  # TEMP-ABLATION
_ABL_CO = [("CKL_ELTWISE_CHAIN_SKIP_COMPUTE", "1")] if "compute" in _ABL else []  # TEMP-ABLATION


def create_program_descriptor(input_tensor, gamma, output_tensor, epsilon, compute_kernel_config):
    device = input_tensor.device()
    R, W = int(input_tensor.shape[-2]), int(input_tensor.shape[-1])
    tensor_row_tiles, tensor_col_tiles = R // 32, W // 32

    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    split = _choose_split(tensor_row_tiles, tensor_col_tiles, gx * gy)
    n = split.num_col_blocks
    num_cores = split.num_row_groups * n

    # Row-major core enumeration: linear index i -> (x = i % gx, y = i // gx).
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(num_cores)]
    full_rows, rem = divmod(num_cores, gx)
    ranges = []
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    core_ranges = ttnn.CoreRangeSet(ranges)
    virt = [device.worker_core_from_logical_core(c) for c in cores]

    br, bc = split.block_rows, split.block_cols
    cbs = [
        _cb(CB_X, br * bc, ttnn.bfloat16, core_ranges),
        _cb(CB_GAMMA, bc, ttnn.bfloat16, core_ranges),
        _cb(CB_SQ_PARTIAL, br, ttnn.float32, core_ranges),
        _cb(CB_GATHER, br * n, ttnn.float32, core_ranges),
        _cb(CB_AUX_ZERO, 1, ttnn.float32, core_ranges),
        _cb(CB_RSTD, br, ttnn.float32, core_ranges),
        _cb(CB_XG, br * bc, ttnn.float32, core_ranges),
        _cb(CB_OUT, OUT_DEPTH_ROWS * bc, ttnn.bfloat16, core_ranges),
    ]

    # gamma row-0 fetch: row 0 of a 32x32 bf16 tile = first face row of face 0 and face 1.
    face_row_bytes = 16 * gamma.element_size()
    face_bytes = 16 * 16 * gamma.element_size()

    reader_ct = [CB_X, CB_GATHER, CB_AUX_ZERO, n, tensor_col_tiles, SEM_GATHER]
    reader_ct += [CB_GAMMA, face_bytes, face_row_bytes, _GAMMA_READER_MODE[GAMMA_FETCH_RISC]]
    reader_ct += [CB_OUT, SEM_OUT_READY, SEM_OUT_DONE, OUT_DEPTH_ROWS]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(gamma).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    reader_ct.append(SEM_X_READY)

    # gamma producer is GAMMA_FETCH_RISC; the other kernel compiles the fetch out.
    writer_ct = [
        CB_SQ_PARTIAL,
        CB_GATHER,
        CB_OUT,
        n,
        tensor_col_tiles,
        SEM_GATHER,
        CB_GAMMA,
        face_bytes,
        face_row_bytes,
    ]
    writer_ct += [_GAMMA_WRITER_MODE[GAMMA_FETCH_RISC], SEM_GAMMA, SEM_OUT_READY, SEM_OUT_DONE]
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(gamma).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    writer_ct += [CB_X, SEM_X_READY]

    compute_ct = [
        CB_X,
        CB_GAMMA,
        CB_SQ_PARTIAL,
        CB_GATHER,
        CB_AUX_ZERO,
        CB_RSTD,
        CB_XG,
        CB_OUT,
        n,
        _f32_bits(1.0 / W),
        _f32_bits(epsilon),
    ]

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    for i, core in enumerate(cores):
        g, j = divmod(i, n)
        row_start, col_start = g * br, j * bc
        rows = min(br, tensor_row_tiles - row_start)
        cols = min(bc, tensor_col_tiles - col_start)
        stagger = (i % cols) if BANK_STAGGER else 0
        a, bx, by = WRITE_SPLIT_COEFFS
        frac = min(1.0, max(0.0, a + bx * core.x + by * core.y))
        wr_tiles = int(round(frac * cols))  # output tiles per row the writer stores; the reader stores the rest
        xf = _RD_FRAC
        if _RD_FORMULA:
            xf = _RD_FORMULA[0] + _RD_FORMULA[1] * core.x + _RD_FORMULA[2] * core.y
        xf = min(1.0, max(0.0, _RD_MAP.get((core.x, core.y), xf)))
        xw_tiles = int(round(xf * cols))  # x tiles per row the writer reads; the reader reads the rest
        reader_rt[core.x][core.y] = [
            input_tensor.buffer_address(),
            row_start,
            col_start,
            rows,
            cols,
            stagger,
            gamma.buffer_address(),
            output_tensor.buffer_address(),
            wr_tiles,
            xw_tiles,
        ]
        peers = []
        for p in range(n):
            v = virt[g * n + p]
            peers.extend([v.x, v.y])
        col_peers = []
        for q in range(split.num_row_groups):
            v = virt[q * n + j]
            col_peers.extend([v.x, v.y])
        writer_rt[core.x][core.y] = (
            [
                output_tensor.buffer_address(),
                row_start,
                col_start,
                rows,
                cols,
                j,
                stagger,
                gamma.buffer_address(),
                g,
                split.num_row_groups,
            ]
            + peers
            + col_peers
            + [wr_tiles, input_tensor.buffer_address(), xw_tiles]
        )
        compute_rt[core.x][core.y] = [rows, cols]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "rms_norm_rows_reader.cpp"),
        core_ranges=core_ranges,
        compile_time_args=reader_ct,
        defines=_ABL_DM,  # TEMP-ABLATION
        runtime_args=reader_rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=READER_NOC),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "rms_norm_rows_writer.cpp"),
        core_ranges=core_ranges,
        compile_time_args=writer_ct,
        defines=_ABL_DM,  # TEMP-ABLATION
        runtime_args=writer_rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=WRITER_NOC),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "rms_norm_rows_compute.cpp"),
        core_ranges=core_ranges,
        compile_time_args=compute_ct,
        defines=_ABL_CO,  # TEMP-ABLATION
        runtime_args=compute_rt,
        config=compute_kernel_config,
    )
    semaphores = [
        ttnn.SemaphoreDescriptor(id=SEM_GATHER, core_ranges=core_ranges, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_GAMMA, core_ranges=core_ranges, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_OUT_READY, core_ranges=core_ranges, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_OUT_DONE, core_ranges=core_ranges, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_X_READY, core_ranges=core_ranges, initial_value=0),
    ]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=semaphores, cbs=cbs)
