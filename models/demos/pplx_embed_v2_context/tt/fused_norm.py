# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fused residual add + RMSNorm with gamma, one ttnn.generic_op.

    y, n = add_rms_norm(a, b, gamma, eps=..., norm_dtype=ttnn.bfloat16)   # y = a + b, n = rms_norm(y) * gamma
    n    = rms_norm(x, gamma, eps=..., norm_dtype=ttnn.bfloat16)

a, b, x: [..., W] TILE, DRAM (or L1) interleaved, W tile-aligned; the sum y has a's dtype; gamma from
`make_gamma` ([1, 1, 32, W] fp32 TILE, the weight replicated over 32 rows). The add runs on the SFPU from
operands unpacked straight to DST (exact for fp32 inputs); y^2 and the row sum are fp32; y*rstd and *gamma run on
the FPU (tf32 operands), output rounded to norm_dtype. Kernels: tt/kernels/add_rms_norm/ (adapted from
models/experimental/chronos_forecast/ops/add_rms_norm).
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt import placement

TILE = 32
KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "add_rms_norm"
STAGE_CB = 5  # gamma replica staging (GAMMA_ROWS)
A_CB, B_CB, SCALER_CB, GAMMA_CB, Y_OUT_CB, N_OUT_CB, Y_CB, SQ_CB, RSTD_CB = 0, 1, 2, 3, 16, 17, 24, 25, 26
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.float32: 4096}


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def make_gamma(weight: torch.Tensor, device, zero_centered: bool) -> ttnn.Tensor:
    """HF norm weight [W] -> gamma [1, 1, 32, W] fp32 TILE (1 + w when zero_centered), rows replicated."""
    g = weight.float() + 1.0 if zero_centered else weight.float()
    return ttnn.from_torch(
        g.reshape(1, 1, 1, -1).expand(1, 1, TILE, g.shape[-1]).contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


# per-core gamma replicas (row-major fp32 [copies, W] in DRAM, one 4*W-byte page per core): each core reads its
# own copy in one request instead of all cores reading the same 64 B pieces of one [32, W] tensor (gamma_row0), which
# took 11-39 us of the ~50 us op at 1 row/core. PPLX_NORM_GAMMA_ROWS=0 reverts.
GAMMA_ROWS = os.environ.get("PPLX_NORM_GAMMA_ROWS", "1") == "1"
# ... and loaded by the writer kernel (idle until the first y tiles) instead of the reader; PPLX_NORM_GAMMA_W=0 reverts
GAMMA_W = os.environ.get("PPLX_NORM_GAMMA_W", "1") == "1"


def make_gamma_rows(gamma_src: torch.Tensor, device) -> ttnn.Tensor:
    """gamma_src [W] (already 1 + w when zero-centered) -> [copies, W] fp32 ROW_MAJOR DRAM, copies = device cores."""
    g = device.compute_with_storage_grid_size()
    n = g.x * g.y
    return ttnn.from_torch(
        gamma_src.float().reshape(1, -1).expand(n, -1).contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def make_gamma_rows16(gamma_src: torch.Tensor, device) -> ttnn.Tensor:
    """gamma_src [W] rounded to bf16 -> [device cores, W] bf16 ROW_MAJOR DRAM."""
    g = device.compute_with_storage_grid_size()
    return ttnn.from_torch(
        gamma_src.float().bfloat16().reshape(1, -1).expand(g.x * g.y, -1).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _cb(index, num_pages, dtype, cores):
    page = _TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=num_pages * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _accessor(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


TAIL_LAST = os.environ.get("PPLX_NORM_TAIL_LAST", "1") == "1"  # see _split_rows
GRID = None  # (gx, gy) override: tests run the op on a sub-grid of the device grid


def _depth(d, rblk):
    """A CB depth override in tiles, rounded up to a multiple of rblk (0 = default)."""
    return 0 if d <= 0 else max(2 * rblk, -(-d // rblk) * rblk)


def _split_rows(device, num_units):
    grid = device.compute_with_storage_grid_size()
    if GRID is not None:
        grid = ttnn.CoreCoord(*GRID)
    _, all_cores, group_1, _, per_core_1, per_core_2 = ttnn.split_work_to_cores(grid, num_units, True)
    n_group_1 = group_1.num_cores()
    cores = ttnn.corerange_to_cores(all_cores, row_wise=True)
    counts = [per_core_1 if i < n_group_1 else per_core_2 for i in range(len(cores))]
    if TAIL_LAST:
        # the cores with one row more go LAST in row-major order. The first row of every core is DRAM-bound and
        # finishes along a y gradient: grid row 0 last (~33 us), grid row 9 first (~16 us) at 4096 rows (device
        # profile), so the extra rows now start ~17 us earlier. Same assignment in every call (core-local layout).
        counts = counts[::-1]
    work, start = [], 0
    for core, n in zip(cores, counts):
        work.append((core, n, start))
        start += n
    return all_cores, work


def add_rms_norm(
    a,
    b,
    gamma,
    *,
    eps: float,
    norm_dtype=ttnn.bfloat16,
    memory_config=None,
    y_inplace=False,
    y_memory_config=None,
    a_local=False,
    y_local=False,
    logical_shape=None,
    gamma_rows=None,
    gamma_rows16=None,
):
    """(a + b, rms_norm(a + b) * gamma). n goes to memory_config (default a's); y into a's own buffer when
    y_inplace (safe: each core reads a whole tile row of a before the writer writes that row, and rows are
    core-disjoint; returns a as y), else to y_memory_config (default a's).
    core-local residual (see local_tensor): a_local = a is in that layout (logical_shape = its real shape;
    b / n have it); y_local = y goes into that layout (in place when a_local and y_inplace, else a new local tensor)."""
    return _run(
        a,
        b,
        gamma,
        eps,
        norm_dtype,
        memory_config,
        y_inplace,
        y_memory_config,
        a_local,
        y_local,
        logical_shape,
        gamma_rows,
        gamma_rows16,
    )


def rms_norm(x, gamma, *, eps: float, norm_dtype=ttnn.bfloat16, memory_config=None):
    """rms_norm(x) * gamma in norm_dtype."""
    return _run(x, None, gamma, eps, norm_dtype, memory_config, False, None)[1]


# Defaults: fidelity HiFi2 (was HiFi4) and output CBs of 32 tiles (was 8):
# n bfp8 0.202 -> 0.192 ms (cos 0.999965 -> 0.999954), n bf16 0.224 -> 0.218; PPLX_NORM_FID=hifi4 /
# PPLX_NORM_OUT_DEPTH=0 revert. od: output CB tiles (0 = the old min(wt, max(4 blk, 2 wblk)))
# the reader fetches only row 0 of each (row-replicated, fp32) gamma tile and replicates it in L1 instead of
# 128 KB of full tiles per core from DRAM (~15 MB per call: the op was DRAM-bound at small row counts). Bit-identical.
# PPLX_NORM_GAMMA_ROW0=0 reverts.
GAMMA_ROW0 = os.environ.get("PPLX_NORM_GAMMA_ROW0", "1") == "1"
_NORM_FID = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}
# rblk 8 -> 4 (reader rows per batch; output unchanged): model-layout chain 4096 rows
# 30.67 -> 28.76 us/call, 7680 34.32 -> 30.90, 8192 43.47 -> 41.94 (rblk 2 / 1 / 16 slower)
DEBUG = {
    "use_gamma": True,
    "sq_dtype": ttnn.float32,
    "rstd_dtype": ttnn.float32,
    "fidelity": _NORM_FID[os.environ.get("PPLX_NORM_FID", "hifi2")],
    "rblk": int(os.environ.get("PPLX_NORM_RBLK", "4")),
    "wblk": 4,
    "od": int(os.environ.get("PPLX_NORM_OUT_DEPTH", "32")),
    # a / b CB depth in tiles for the fused add (0 = 2 * rblk): lets the reader prefetch the next row
    "ad": int(os.environ.get("PPLX_NORM_A_DEPTH", "0")),
    "bd": int(os.environ.get("PPLX_NORM_B_DEPTH", "0")),
    # compute FAST mode (inits once per row in the add phase, 4-tile phase-3 blocks), see compute.cpp
    "fast": int(os.environ.get("PPLX_NORM_FAST", "0")),
    # the same FAST mode in the SPLIT compute kernel (compute_split.cpp)
    "sfast": int(os.environ.get("PPLX_NORM_SPLIT_FAST", "0")),
}


# CORE-LOCAL residual layout. The L1-interleaved residual puts the pages of one tile row on 32 cores chosen
# by the allocator's shuffled bank order, so every add+norm row read and in-place write crosses the NOC mesh: at 1-3
# rows per core (512-token rows, B = 8 / 16) the op was NOC-bound (device profile: reader 15 us on grid row
# y=11, 40 us on y=2, compute ~8 us). In the local layout a core's rows (the _split_rows assignment, identical in
# every call with the same row count and grid) live in its OWN L1 slice of an L1-interleaved buffer: tile (local row
# i, col j) at buffer_address + (i * Wt + j) * page (L1 bank offsets are 0, every bank holds the same address range).
# Only add_rms_norm(a_local / y_local) may touch such a tensor (tt/decoder_layer.py keeps it inside the fused
# add+norm chain); its ttnn shape is [1, 1, R, W], R rounded up to hold NB x the slots of the busiest core.
_NB = {}


def l1_num_banks(device) -> int:
    key = id(device)
    if key not in _NB:
        f = (
            getattr(ttnn, "get_memory_view", None)
            or getattr(ttnn.device, "get_memory_view", None)
            or getattr(ttnn.device, "GetMemoryView")
        )
        _NB[key] = int(f(device, ttnn.BufferType.L1).num_banks)
    return _NB[key]


def local_rows_max(device, num_rows: int) -> int:
    return max(cnt for _, cnt, _ in _split_rows(device, num_rows)[1])


# SPLIT: the core-local add+norm chain splits the flattened [rows, Wt] tile grid into contiguous ranges of
# SPLIT_U-tile units over min(cores, rows) cores (so a row spans <= 2 cores); a row shared by two cores gets its
# sum(y^2) from both partials (exchanged core to core). At B8 (128 tile rows, 120 cores) the busiest core has 36 tiles
# instead of 2 rows = 64. Kernels: kernels/add_rms_norm/*_split.cpp. Only the core-local (a_local / y_local) calls.
SPLIT = os.environ.get("PPLX_NORM_SPLIT", "1") == "1"
SPLIT_U = 4
# only where the row split is unbalanced (busiest core's row tiles >= SPLIT_MIN_GAIN x its split tiles) and at most
# SPLIT_MAX_ROWS tile rows (B8 at ISL 512 = 128; larger counts keep the row layout's L1 / CB footprint).
SPLIT_MIN_GAIN = float(os.environ.get("PPLX_NORM_SPLIT_MIN_GAIN", "1.25"))
SPLIT_MAX_ROWS = int(os.environ.get("PPLX_NORM_SPLIT_MAX_ROWS", "128"))


# the split op with every tile packed once per result, the squares summed in DST and gamma broadcast from one row
# (kernels *_halves.cpp); needs per-core bf16 gamma rows (gamma_rows16) and a width that is a power of two. False = the *_split.cpp kernels.
SPLIT_SUM = os.environ.get("PPLX_NORM_SPLIT_SUM", "1") == "1"
SPLIT_SUM_FID = ttnn.MathFidelity.HiFi4
SPLIT_SUM_DEPTH = 2  # blocks of four tiles in flight per NoC; more congest the NoC at four images


def _split_tiles(device, num_rows, wt):
    grid = device.compute_with_storage_grid_size()
    if GRID is not None:
        grid = ttnn.CoreCoord(*GRID)
    upr = wt // SPLIT_U
    total = num_rows * upr
    nc = max(1, min(grid.x * grid.y, num_rows))
    if placement.active() and placement.NORM_HALVES and 2 * num_rows <= grid.x * grid.y:
        nc = 2 * num_rows  # half a row per core
    base, extra = divmod(total, nc)
    work, u = [], 0
    for k in range(nc):
        n_u = base + (1 if k >= nc - extra else 0)  # the longer ranges last (as TAIL_LAST)
        work.append((ttnn.CoreCoord(k % grid.x, k // grid.x), u * SPLIT_U, (u + n_u) * SPLIT_U))
        u += n_u
    full, rem = divmod(nc, grid.x)
    ranges = []
    if full:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
    return ttnn.CoreRangeSet(ranges), work


def _use_split(device, num_rows, wt, dtype) -> bool:
    """The core-local layout / kernel choice: a pure function of (grid, rows, Wt, residual dtype), so the local tensor
    allocation (local_tensor), the size check and the add+norm dispatch (_run) always agree."""
    if not (
        SPLIT
        and wt % SPLIT_U == 0
        and dtype != ttnn.float32
        and num_rows <= max(SPLIT_MAX_ROWS, placement.NORM_SPLIT_ROWS if placement.active() else 0)
    ):
        return False
    split_max = max(t1 - t0 for _, t0, t1 in _split_tiles(device, num_rows, wt)[1])
    return local_rows_max(device, num_rows) * wt >= SPLIT_MIN_GAIN * split_max


def local_slots_max(device, num_rows: int, wt: int, dtype) -> int:
    """Tiles per core of the core-local layout for this row count."""
    if _use_split(device, num_rows, wt, dtype):
        return max(t1 - t0 for _, t0, t1 in _split_tiles(device, num_rows, wt)[1])
    return local_rows_max(device, num_rows) * wt


def local_tensor_bytes_per_core(device, shape, dtype) -> int:
    rows = math.prod(shape[:-1]) // TILE
    return local_slots_max(device, rows, shape[-1] // TILE, dtype) * _TILE_BYTES[dtype]


def local_tensor(device, shape, dtype):
    """An L1 tensor big enough for the core-local layout of a [.., M, W] TILE tensor (M = prod(shape[:-1]))."""
    rows = math.prod(shape[:-1]) // TILE
    nb = l1_num_banks(device)
    g = device.compute_with_storage_grid_size() if GRID is None else ttnn.CoreCoord(*GRID)
    if g.x * g.y > nb:
        raise RuntimeError(f"core-local residual: {g.x * g.y} cores > {nb} L1 banks")
    wt = shape[-1] // TILE
    r = TILE * -(-local_slots_max(device, rows, wt, dtype) * nb // wt)  # whole tile rows, the slots of every bank
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, r, shape[-1]]), dtype, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG
    )


def _run(
    a,
    b,
    gamma,
    eps,
    norm_dtype,
    memory_config,
    y_inplace,
    y_memory_config,
    a_local=False,
    y_local=False,
    logical_shape=None,
    gamma_rows=None,
    gamma_rows16=None,
):
    fuse_add = b is not None
    if a_local or y_local:
        if not fuse_add or a.layout != ttnn.TILE_LAYOUT:
            raise ValueError("core-local residual: only the fused add path")
        if a_local and y_local and not y_inplace:
            raise ValueError("core-local residual: a local y must be in place when a is local")
        shp = tuple(logical_shape) if logical_shape is not None else tuple(b.padded_shape)
        if a_local and tuple(b.padded_shape) != shp:
            raise ValueError(f"core-local residual: b {tuple(b.padded_shape)} != logical {shp}")
    ref = b if (a_local or y_local) else a  # the logical-layout operand (shape, row count)
    width = tuple(a.padded_shape)[-1]
    if a.layout != ttnn.TILE_LAYOUT or a.shape[-1] != width:
        raise ValueError("add_rms_norm needs a TILE tensor with a tile-aligned width")
    if fuse_add and (
        (not a_local and tuple(b.padded_shape) != tuple(a.padded_shape))
        or b.layout != ttnn.TILE_LAYOUT
        or tuple(b.padded_shape)[-1] != width
    ):
        raise ValueError(f"add_rms_norm needs matching shapes, got {a.shape} and {b.shape}")
    wt = width // TILE
    num_rows = math.prod(ref.padded_shape) // (TILE * width)
    device = a.device()
    mem = memory_config or a.memory_config()
    if not fuse_add:
        y = None
    elif y_inplace:
        y = a
    elif y_local:
        y = local_tensor(device, tuple(ref.padded_shape), a.dtype)
    else:
        y = ttnn.allocate_tensor_on_device(a.shape, a.dtype, ttnn.TILE_LAYOUT, device, y_memory_config or mem)
    if a_local or y_local:
        # the local layout must hold this call's row assignment in every core's slice
        need = local_slots_max(device, num_rows, wt, a.dtype) * _TILE_BYTES[a.dtype]
        for t, on in ((a, a_local), (y, y_local)):
            if on and (
                t.memory_config().buffer_type != ttnn.BufferType.L1
                or math.prod(t.padded_shape) * _TILE_BYTES[t.dtype] // (TILE * TILE) < need * l1_num_banks(device)
            ):
                raise ValueError("core-local residual: buffer too small / not L1")
    n = ttnn.allocate_tensor_on_device(ref.shape, norm_dtype, ttnn.TILE_LAYOUT, device, mem)
    b_t = b if fuse_add else a
    y_t = y if fuse_add else n

    fpu_add = fuse_add and a.dtype != ttnn.float32 and b.dtype != ttnn.float32
    if (a_local or y_local) and _use_split(device, num_rows, wt, a.dtype):
        if not fpu_add:
            raise ValueError("core-local split layout: only the bf16 / bfp8 FPU add path")
        return _run_split(
            a, b, gamma, eps, n, y, y_t, b_t, wt, num_rows, ref, a_local, y_local, y_inplace, gamma_rows, gamma_rows16
        )
    all_cores, work = _split_rows(device, num_rows)
    blk = 2 if fuse_add else 4  # fp32 DST half = 4 tiles; the fused add holds y and y^2 (or a and b) blocks
    while wt % blk:
        blk //= 2
    # read chunk: 8 tiles (a/b CBs 2 chunks when fused: ~520 KB of CBs per core in all, leaves room for an
    # L1 residual); without the add, a is the y row itself and holds 2 rows.
    rblk = DEBUG["rblk"] if fuse_add else wt
    while wt % rblk:
        rblk //= 2
    wblk = max(blk, DEBUG["wblk"])  # tiles per writer flush
    while wt % wblk or wblk % blk:
        wblk //= 2
    # Deep CBs: whole-row reads (2 rows of a/b/y buffered: row r+1 streams in while row r is normalized),
    # outputs buffered one row deep so compute never waits on the writer within a row.
    od = DEBUG["od"] or min(wt, max(4 * blk, 2 * wblk))
    if od % wblk or od % blk:
        od = min(wt, max(4 * blk, 2 * wblk))
    cbs = [
        _cb(A_CB, 2 * wt if not fuse_add else (_depth(DEBUG["ad"], rblk) or 2 * rblk), a.dtype, all_cores),
        _cb(SCALER_CB, 1, ttnn.bfloat16, all_cores),
        _cb(GAMMA_CB, wt, gamma.dtype, all_cores),
        _cb(N_OUT_CB, od, norm_dtype, all_cores),
        _cb(SQ_CB, wt, DEBUG["sq_dtype"], all_cores),
        _cb(RSTD_CB, 1, DEBUG["rstd_dtype"], all_cores),
    ]
    if fuse_add:
        cbs += [
            _cb(B_CB, _depth(DEBUG["bd"], rblk) or 2 * rblk, b.dtype, all_cores),
            _cb(Y_OUT_CB, od, a.dtype, all_cores),
            _cb(Y_CB, 2 * wt, a.dtype, all_cores),
        ]
    use_rows = (
        GAMMA_ROWS
        and gamma_rows is not None
        and gamma_rows.layout == ttnn.ROW_MAJOR_LAYOUT
        and gamma_rows.dtype == ttnn.float32
        and tuple(gamma_rows.padded_shape)[-1] == width
        and gamma.dtype == ttnn.float32
    )
    g_t = gamma_rows if use_rows else gamma
    if use_rows:
        cbs.append(_cb(STAGE_CB, math.ceil(width * 4 / 4096), ttnn.float32, all_cores))
    n_copies = tuple(gamma_rows.padded_shape)[0] if use_rows else 1
    a_addr, b_addr, y_addr, n_addr, g_addr = (t.buffer_address() for t in (a, b_t, y_t, n, g_t))
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[
            wt,
            blk,
            int(fuse_add),
            rblk,
            *_accessor(a),
            *_accessor(b_t),
            *_accessor(g_t),
            int(not use_rows and GAMMA_ROW0 and gamma.dtype == ttnn.float32 and tuple(gamma.padded_shape)[-2] == TILE),
            int(a_local),
            (2 if GAMMA_W else 1) if use_rows else 0,
        ],
        runtime_args=[
            ((c.x, c.y), [a_addr, b_addr, cnt, start, g_addr, i % n_copies]) for i, (c, cnt, start) in enumerate(work)
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[
            wt,
            blk,
            int(fuse_add),
            wblk,
            *_accessor(y_t),
            *_accessor(n),
            int(y_local),
            int(use_rows and GAMMA_W),
            *_accessor(g_t),
        ],
        runtime_args=[
            ((c.x, c.y), [y_addr, n_addr, cnt, start, g_addr, i % n_copies]) for i, (c, cnt, start) in enumerate(work)
        ],
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=DEBUG["fidelity"], math_approx_mode=False, fp32_dest_acc_en=True)
    if fuse_add and not fpu_add:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i, t in ((A_CB, a), (B_CB, b)):
            if t.dtype == ttnn.float32:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[
            wt,
            blk,
            _f32_bits(1.0 / ref.shape[-1]),
            _f32_bits(eps),
            int(fuse_add),
            int(DEBUG["use_gamma"]),
            int(fpu_add),
            int(DEBUG["fast"] != 0),
        ],
        runtime_args=[((c.x, c.y), [cnt]) for c, cnt, _ in work],
        config=cfg,
    )
    io = ([a, b, g_t, n] if y_inplace else [a, b, g_t, y, n]) if fuse_add else [a, g_t, n]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs))
    return y, n


def _run_split(
    a, b, gamma, eps, n, y, y_t, b_t, wt, num_rows, ref, a_local, y_local, y_inplace, gamma_rows, gamma_rows16=None
):
    """SPLIT program (see _split_tiles): same CB ids / CTAs as _run's fused-add path plus the partial
    exchange: c_27 send (2), c_28 own (2), c_29 / c_30 mailboxes (1 each, fp32, unpacked straight to DST)."""
    device = a.device()
    all_cores, work = _split_tiles(device, num_rows, wt)
    blk, rblk, wblk = 2, SPLIT_U, SPLIT_U
    slots = max(t1 - t0 for _, t0, t1 in work)
    od = DEBUG["od"] or wt
    od = max(wblk, od - od % wblk)
    norm_dtype = n.dtype
    use_rows = (
        GAMMA_ROWS
        and gamma_rows is not None
        and gamma_rows.layout == ttnn.ROW_MAJOR_LAYOUT
        and gamma_rows.dtype == ttnn.float32
        and tuple(gamma_rows.padded_shape)[-1] == wt * TILE
        and gamma.dtype == ttnn.float32
    )
    if SPLIT_SUM and gamma_rows16 is not None and wt & (wt - 1) == 0:
        return _run_split_sum(a, b, gamma_rows16, eps, n, y, y_t, b_t, wt, all_cores, work, a_local, y_local, y_inplace)
    g_t = gamma_rows if use_rows else gamma
    f32 = ttnn.float32
    cbs = [
        _cb(A_CB, 2 * rblk, a.dtype, all_cores),
        _cb(SCALER_CB, 1, ttnn.bfloat16, all_cores),
        _cb(GAMMA_CB, wt, gamma.dtype, all_cores),
        _cb(N_OUT_CB, od, norm_dtype, all_cores),
        _cb(SQ_CB, wt, DEBUG["sq_dtype"], all_cores),
        _cb(RSTD_CB, 1, DEBUG["rstd_dtype"], all_cores),
        _cb(B_CB, 2 * rblk, b.dtype, all_cores),
        _cb(Y_OUT_CB, od, a.dtype, all_cores),
        _cb(Y_CB, max(2 * wt, slots), a.dtype, all_cores),
        _cb(27, 2, f32, all_cores),
        _cb(28, 2, f32, all_cores),
        _cb(29, 1, f32, all_cores),
        _cb(30, 1, f32, all_cores),
    ]
    if use_rows:
        cbs.append(_cb(STAGE_CB, math.ceil(wt * TILE * 4 / 4096), ttnn.float32, all_cores))
    n_copies = tuple(gamma_rows.padded_shape)[0] if use_rows else 1
    a_addr, b_addr, y_addr, n_addr, g_addr = (t.buffer_address() for t in (a, b_t, y_t, n, g_t))
    xy = [device.worker_core_from_logical_core(c) for c, _, _ in work]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_split.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[
            wt,
            blk,
            1,
            rblk,
            *_accessor(a),
            *_accessor(b_t),
            *_accessor(g_t),
            int(not use_rows and GAMMA_ROW0 and gamma.dtype == ttnn.float32 and tuple(gamma.padded_shape)[-2] == TILE),
            int(a_local),
            (2 if GAMMA_W else 1) if use_rows else 0,
        ],
        runtime_args=[
            ((c.x, c.y), [a_addr, b_addr, t0, t1, g_addr, i % n_copies]) for i, (c, t0, t1) in enumerate(work)
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    wr = []
    for i, (c, t0, t1) in enumerate(work):
        lft = xy[i - 1] if i > 0 else xy[i]
        rgt = xy[i + 1] if i + 1 < len(xy) else xy[i]
        wr.append(((c.x, c.y), [y_addr, n_addr, t0, t1, g_addr, i % n_copies, lft.x, lft.y, rgt.x, rgt.y]))
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_split.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[
            wt,
            blk,
            1,
            wblk,
            *_accessor(y_t),
            *_accessor(n),
            int(y_local),
            int(use_rows and GAMMA_W),
            *_accessor(g_t),
        ],
        runtime_args=wr,
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=DEBUG["fidelity"], math_approx_mode=False, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (28, 29, 30):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_split.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[
            wt,
            blk,
            _f32_bits(1.0 / ref.shape[-1]),
            _f32_bits(eps),
            1,
            int(DEBUG["use_gamma"]),
            1,
            int(DEBUG["sfast"] != 0),
        ],
        runtime_args=[((c.x, c.y), [t0, t1]) for c, t0, t1 in work],
        config=cfg,
    )
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(2)]
    io = [a, b, g_t, n] if y_inplace else [a, b, g_t, y, n]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs, semaphores=sems))
    return y, n


def _run_split_sum(a, b, gamma_rows, eps, n, y, y_t, b_t, wt, all_cores, work, a_local, y_local, y_inplace):
    """The split program with one pack per tile and result (kernels *_halves.cpp)."""
    device = a.device()
    f32, b16 = ttnn.float32, ttnn.bfloat16
    slots = max(t1 - t0 for _, t0, t1 in work)
    depth = SPLIT_SUM_DEPTH
    n_copies = tuple(gamma_rows.padded_shape)[0]
    cbs = [
        _cb(A_CB, SPLIT_U if a_local else depth * SPLIT_U, a.dtype, all_cores),
        _cb(4, depth * SPLIT_U, b.dtype, all_cores),
        _cb(B_CB, depth * SPLIT_U, b.dtype, all_cores),
        _cb(SCALER_CB, 1, b16, all_cores),
        _cb(GAMMA_CB, wt, b16, all_cores),
        _cb(STAGE_CB, math.ceil(wt * TILE / 1024), b16, all_cores),
        _cb(N_OUT_CB, wt, n.dtype, all_cores),
        _cb(Y_CB, slots, a.dtype, all_cores),
        _cb(31, slots, b16, all_cores),
        _cb(SQ_CB, 2, f32, all_cores),
        _cb(RSTD_CB, 1, f32, all_cores),
        _cb(27, 2, f32, all_cores),
        _cb(28, 2, f32, all_cores),
        _cb(29, 1, f32, all_cores),
        _cb(30, 1, f32, all_cores),
    ]
    a_addr, b_addr, y_addr, n_addr, g_addr = (t.buffer_address() for t in (a, b_t, y_t, n, gamma_rows))
    xy = [device.worker_core_from_logical_core(c) for c, _, _ in work]
    rd, wr, cp = [], [], []
    for i, (c, t0, t1) in enumerate(work):
        lft, rgt = xy[max(i - 1, 0)], xy[min(i + 1, len(xy) - 1)]
        rd.append(((c.x, c.y), [a_addr, b_addr, t0, t1]))
        wr.append(((c.x, c.y), [y_addr, n_addr, t0, t1, g_addr, i % n_copies, lft.x, lft.y, rgt.x, rgt.y, b_addr]))
        cp.append(((c.x, c.y), [t0, t1, a_addr, y_addr]))
    scaler = _f32_bits(1.0 / (wt * TILE)) >> 16

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            core_ranges=all_cores,
            compile_time_args=ct,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            runtime_args=rt,
            config=config,
        )

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=SPLIT_SUM_FID, math_approx_mode=False, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (28, 29, 30):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    kernels = [
        kernel(
            "reader_halves.cpp",
            [wt, depth, scaler | scaler << 16, int(a_local), *_accessor(a), *_accessor(b_t)],
            rd,
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer_halves.cpp",
            [wt, depth, int(y_local), *_accessor(y_t), *_accessor(n), *_accessor(gamma_rows), *_accessor(b_t)],
            wr,
            ttnn.WriterConfigDescriptor(),
        ),
        kernel("compute_halves.cpp", [wt, _f32_bits(eps), int(a_local), int(y_local)], cp, cfg),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=v) for i, v in enumerate((0, 0, 1))]
    io = [a, b, gamma_rows, n] if y_inplace else [a, b, gamma_rows, y, n]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y, n
