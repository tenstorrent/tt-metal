# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""2D column-group row-owning matmul, one ttnn.generic_op. Kernels: tt/kernels/mm_col/.

    y = col_matmul(x, w, out_dtype=ttnn.bfloat8_b, fidelity="lofi", fp32_acc=False, swiglu=True)
    qkv, z = col_matmul(x, w, w2=w_z, ...)  # DUAL: x read once, two outputs

Why: at M = 4096 rows (8 rows of 512 tokens) minimal_matmul runs the dense K=1024 projections at 41-47 % of the LoFi peak
(swiglu 195 us vs 92 floor): ~1/3 lost in-core (2x2-grid probe: 63 %) and ~1/6 to its store-and-forward chains and
synchronous output writes at the full grid. The FPU itself reaches 98 % with operands resident
in L1. Here x is resident and the weight comes as full-K panels multicast per column:
core (cx, cy) of the gx x gy grid owns the tile rows of grid row cy (all of K, read once into L1) and the panels
(Kt x pw tiles) of grid column cx; the column's top core reads each panel from DRAM once and multicasts it down the
column (gy - 1 destinations). Every output tile is one full-K DST accumulation (no partials), packed straight to the
output by a separate writer RISC. x rows of a core (ceil(Mt / gy) x Kt tiles) must fit L1: K = 1024 at <= ~4.6k rows.
x / w / y DRAM or L1 interleaved, TILE. More rows than fit go in row passes (each pass re-streams the weight panels).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt import placement

TILE = 32
KDIR = Path(__file__).resolve().parent / "kernels" / "mm_col"
_TB = {"BFLOAT16": 2048, "FLOAT32": 4096, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}
_FID = {
    "lofi": ttnn.MathFidelity.LoFi,
    "hifi2": ttnn.MathFidelity.HiFi2,
    "hifi3": ttnn.MathFidelity.HiFi3,
    "hifi4": ttnn.MathFidelity.HiFi4,
}
_FID_ENUM = {
    ttnn.MathFidelity.LoFi: "lofi",
    ttnn.MathFidelity.HiFi2: "hifi2",
    ttnn.MathFidelity.HiFi3: "hifi3",
    ttnn.MathFidelity.HiFi4: "hifi4",
}

# routing switch: PPLX_MM_COL=0 disables; per-site PPLX_MM_COL_SITES
# (comma list of swiglu, gdn) restricts it
ENABLED = os.environ.get("PPLX_MM_COL", "1") == "1"
SITES = set(os.environ.get("PPLX_MM_COL_SITES", "swiglu,gdn").split(","))
CB_BUDGET = int(os.environ.get("PPLX_MM_COL_CB_KB", "800")) * 1024  # static CB bytes per core (L1 resid/d/n share L1)
MIN_ROWS = int(os.environ.get("PPLX_MM_COL_MIN_ROWS", "4"))  # tile rows per grid row (below: too little per core)
SLOTS = int(os.environ.get("PPLX_MM_COL_SLOTS", "2"))
PW = int(os.environ.get("PPLX_MM_COL_PW", "0"))  # force the panel width (probes)
OUT_DEPTH = int(os.environ.get("PPLX_MM_COL_OUT_DEPTH", "16"))  # output CB tiles
# x rows read once per grid row by its first core and multicast along it (0: every core reads its own rows, slow;
# spreading the sends over the row's cores was slower: swiglu 197 vs 154 us)
XMC = int(os.environ.get("PPLX_MM_COL_XMC", "1"))
# x rows owned round-robin by the first XS cores of the grid row (1 = the single x sender)
XS = int(
    os.environ.get("PPLX_MM_COL_XS", "4")
)  # default 4: swiglu 4096 154 -> 139 us, DUAL 207 -> 190, 8192 291 -> 266 / 389 -> 346

DBG = 0  # probe only: reader / writer DBG bits (see the kernels)
GRID = None  # (gx, gy) override for tests (sub-grid)


def _grid(device):
    if GRID is not None:
        return ttnn.CoreCoord(*GRID)
    return device.compute_with_storage_grid_size()


def _tb(dtype) -> int:
    return _TB[str(dtype).split(".")[-1]]


def _cb(index, pages, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=pages * _tb(dtype),
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=_tb(dtype))],
    )


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _xy(device, cx, cy):
    c = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
    return [c.x, c.y]


def _split(total: int, parts: int, i: int) -> tuple[int, int]:
    """balanced split (split_work_to_cores order): part i's [start, count)."""
    base, extra = divmod(total, parts)
    return i * base + min(i, extra), base + (1 if i < extra else 0)


MAX_PASSES = int(os.environ.get("PPLX_MM_COL_MAX_PASSES", "2"))  # row passes (each re-streams the weights)


def plan(device, M, K, N, N2, x_dtype, w_dtype, fp32_acc, swiglu, out_dtype=ttnn.bfloat8_b):
    """(pw, rt, R, cb_bytes) or None; R = rows per pass (the x CB holds R rows)."""
    g = _grid(device)
    Mt, Kt, Nt, Nt2 = math.ceil(M / TILE), K // TILE, N // TILE, N2 // TILE
    if (
        K % TILE
        or N % TILE
        or N2 % TILE
        or Mt < (min(MIN_ROWS, placement.COL_MIN_ROWS) if placement.active() else MIN_ROWS) * g.y
    ):
        return None
    rows = math.ceil(Mt / g.y)
    max_dst = 4 if fp32_acc else 8
    best = None
    cands = [PW] if PW else [4, 2, 8, 1]
    for pw in cands:
        if pw > max_dst or Nt % pw or Nt2 % pw or (swiglu and pw % 2):
            continue
        P = (Nt + Nt2) // pw
        work = math.ceil(P / g.x) * pw  # weight tiles of the busiest column
        fixed = SLOTS * Kt * pw * _tb(w_dtype) + OUT_DEPTH * _tb(out_dtype)
        rfit = (CB_BUDGET - fixed) // (Kt * _tb(x_dtype))
        if rfit < 1:
            continue
        npass = math.ceil(rows / rfit)
        if npass > MAX_PASSES:
            continue
        if pw == 1 and npass > 1:
            # HANG: pw = 1 with more than one row pass hangs at the first call (2-7 passes, bf8/bf16, DRAM/L1 out,
            # K 1024/3584); pw = 1 in one pass and pw = 2 in 4 passes are fine. A plan without this check picks it for
            # GDN DUAL at M 12192-13440 (12x10) -> excluded (those M fall back to the stock path).
            continue
        R = math.ceil(rows / npass)
        rt = max(1, min(max_dst // pw, R))
        cb = R * Kt * _tb(x_dtype) + fixed
        # few rows: a panel's multicast and handshake cost more than one more panel of matmul on the busiest column
        key = (npass, placement.active() and pw != 4, work, -pw * rt)
        if best is None or key < best[0]:
            best = (key, (pw, rt, R, cb))
    return best[1] if best else None


def use_col(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu=False, site="swiglu", N2=0, out_dtype=ttnn.bfloat8_b):
    if not ENABLED or site not in SITES:
        return False
    return plan(device, M, K, N, N2, x_dtype, w_dtype, fp32_acc, swiglu, out_dtype) is not None


def col_matmul(
    x, w, *, out_dtype=ttnn.bfloat8_b, fidelity="lofi", fp32_acc=False, swiglu=False, w2=None, memory_config=None
):
    """y = x @ w (swiglu: silu(gate) * up of the tile-pair interleaved [gate|up] w, N / 2 wide); with w2 (DUAL):
    (x @ w, x @ w2)."""
    device = x.device()
    M, K = x.shape[-2], x.shape[-1]
    fidelity = _FID_ENUM.get(fidelity, fidelity)
    N = w.shape[-1]
    dual = w2 is not None
    N2 = w2.shape[-1] if dual else 0
    assert not (dual and swiglu)
    pl = plan(device, M, K, N, N2, x.dtype, w.dtype, fp32_acc, swiglu, out_dtype)
    if pl is None:
        raise ValueError(f"col_matmul: no plan for M={M} K={K} N={N} N2={N2}")
    pw, rt, R, _ = pl
    Mt, Kt, Nt, Nt2 = math.ceil(M / TILE), K // TILE, N // TILE, N2 // TILE
    P1, P = Nt // pw, (Nt + Nt2) // pw
    pwo = pw // 2 if swiglu else pw
    Nto = Nt // 2 if swiglu else Nt
    g = _grid(device)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out_shape = list(x.shape)
    out_shape[-1] = Nto * TILE
    y = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, mem)
    y2 = None
    if dual:
        out_shape2 = list(x.shape)
        out_shape2[-1] = N2
        y2 = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape2), out_dtype, ttnn.TILE_LAYOUT, device, mem)
    w2_ = w2 if dual else w
    y2_ = y2 if dual else y
    xs = max(1, min(XS, g.x)) if (XMC and g.x > 1) else 1
    rd_rt, wr_rt, cp_rt = [], [], []
    for cx in range(g.x):
        p0, np_ = _split(P, g.x, cx)
        top = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, 0))
        bot = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, g.y - 1))
        for cy in range(g.y):
            r0, nr = _split(Mt, g.y, cy)
            lft = device.worker_core_from_logical_core(ttnn.CoreCoord(0, cy))
            rgt = device.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, cy))
            rd_rt.append(
                (
                    (cx, cy),
                    [
                        x.buffer_address(),
                        w.buffer_address(),
                        w2_.buffer_address(),
                        r0,
                        nr,
                        int(cy == 0),
                        top.x,
                        top.y,
                        bot.x,
                        bot.y,
                        top.x,
                        top.y,
                        p0,
                        np_,
                        int(cx == 0),
                        lft.x,
                        lft.y,
                        rgt.x,
                        rgt.y,
                        lft.x,
                        lft.y,
                    ]
                    + ([cx if cx < xs else xs] + [v for o in range(xs) for v in _xy(device, o, cy)] if xs > 1 else []),
                )
            )
            wr_rt.append(((cx, cy), [y.buffer_address(), y2_.buffer_address(), r0, nr, p0, np_]))
            cp_rt.append(((cx, cy), [nr, np_]))
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[
                Kt,
                Nt,
                Nt2 if dual else Nt,
                P1 if dual else P,
                pw,
                g.y,
                SLOTS,
                g.x,
                XMC,
                DBG,
                R,
                xs,
                *_acc(x),
                *_acc(w),
                *_acc(w2_),
            ],
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Nto, Nt2 if dual else Nto, P1 if dual else P, pwo, DBG, R, *_acc(y), *_acc(y2_)],
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[
                Kt,
                pw,
                int(swiglu),
                int(out_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)),
                rt,
                R,
                int(XMC != 0 and g.x > 1),
            ],
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=_FID[fidelity], fp32_dest_acc_en=fp32_acc),
        ),
    ]
    cbs = [
        _cb(0, R * Kt, x.dtype, cores),
        _cb(1, SLOTS * Kt * pw, w.dtype, cores),
        _cb(16, OUT_DEPTH, out_dtype, cores),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(max(4, 3 + xs))]
    io = [x, w] + ([w2] if dual else []) + ([y2] if dual else []) + [y]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return (y, y2) if dual else y
