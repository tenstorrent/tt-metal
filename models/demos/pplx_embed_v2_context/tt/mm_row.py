# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Row-owning matmul, one ttnn.generic_op . Kernels: tt/kernels/mm_row/.

    y = row_matmul(x, w, out_dtype=ttnn.bfloat8_b, fidelity="lofi", fp32_acc=False, swiglu=True)

x [1, 1, M, K] TILE DRAM interleaved; w [1, 1, K, N] TILE DRAM interleaved (bfp8). Every core owns whole tile rows
of x (all of K, read once into L1); w is streamed as full-K column panels of pw tiles that one sender core reads
from DRAM once and multicasts to all cores. Each output tile is one DST accumulation over all of K, packed straight
to the output (no partial sums / L1 accumulation / copy pass as in minimal_matmul). swiglu: w is the tile-pair
interleaved [gate|up] weight (tt/mlp.py swiglu_interleave), output N/2 wide = silu(gate) * up.
Mt tile rows are split over G cores (4.27 rows per core at M = 16384 on 12x10: the busiest core has 5).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.policy import pick

TILE = 32
KDIR = Path(__file__).resolve().parent / "kernels" / "mm_row"
_TB = {"BFLOAT16": 2048, "FLOAT32": 4096, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}
_FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3,
        "hifi4": ttnn.MathFidelity.HiFi4}
_FID_INT = {"lofi": 0, "hifi2": 2, "hifi3": 3, "hifi4": 4}  # ckernel::MathFidelity values (compute CTA)
_FID_ENUM = {ttnn.MathFidelity.LoFi: "lofi", ttnn.MathFidelity.HiFi2: "hifi2", ttnn.MathFidelity.HiFi3: "hifi3",
             ttnn.MathFidelity.HiFi4: "hifi4"}
CB_BUDGET = 1100 * 1024  # same cap as mm_config.MM_CB_BUDGET (the L1 residual stream shares L1)


def _grid(device):
    return device.compute_with_storage_grid_size()


def _tb(dtype) -> int:
    return _TB[str(dtype).split(".")[-1]]


def _cb(index, pages, dtype, cores):
    return ttnn.CBDescriptor(total_size=pages * _tb(dtype), core_ranges=cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                         page_size=_tb(dtype))])


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


SLOTS = 2  # weight panel slots per core (pipeline depth)
# wide non-SwiGLU outputs (GDN qkv, N = 6144, bf16 out: write-bound) take a 3rd slot
SLOTS_WIDE_NT = 192


def _slots(Nt, swiglu):
    return 3 if not swiglu and Nt >= SLOTS_WIDE_NT else SLOTS


# Prologue (residual add + RMSNorm inside the matmul, see row_matmul(norm=...)): CB bytes on top of the matmul's
# (h / d chunks 2 x rblk, y out 2 x rblk, y row Kt, y^2 row Kt, gamma Kt, rstd + scaler)
NORM_GAMMA_DTYPE = ttnn.bfloat16
NORM_RBLK = 4
NORM_AB_DEPTH = 2  # h / d CBs: chunks of rblk tiles


def norm_cb_bytes(Kt, h_dtype=ttnn.bfloat16, d_dtype=ttnn.bfloat16, g_dtype=None):
    g_dtype = g_dtype or NORM_GAMMA_DTYPE
    rb = min(NORM_RBLK, Kt)
    return (NORM_AB_DEPTH * rb * (_tb(h_dtype) + _tb(d_dtype)) + 2 * rb * _tb(h_dtype) + Kt * (_tb(h_dtype) + 2048)
            + Kt * _tb(g_dtype) + 2048 + 2048 + 3 * 2048)  # + token mask (2) + masked rstd


def plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu, pw=None, norm=False):
    """(pw, rows per core max, CB bytes, rt) or None when the shape does not fit."""
    g = _grid(device)
    G = g.x * g.y
    Mt, Kt, Nt = math.ceil(M / TILE), math.ceil(K / TILE), math.ceil(N / TILE)
    rmax = Mt // G + 2  # x CB rows: the busiest core's rows plus margin
    if norm:  # the exact x CB size
        rmax = Mt // G + (1 if Mt % G else 0)
    max_pw = 4 if fp32_acc else 8
    cands = [pw] if pw else [p for p in (8, 4, 2, 1) if p <= max_pw]
    for p in cands:
        if Nt % p or (swiglu and p % 2):
            continue
        rt = max(1, min(max_pw // p, rmax))
        cb = (rmax * Kt * _tb(x_dtype) + _slots(Nt, swiglu) * Kt * p * _tb(w_dtype)
              + _out_depth(swiglu, norm) * rt * p * 2048)
        if norm:
            cb += norm_cb_bytes(Kt) + (0 if fp32_acc else 4096)  # fp32 row-sum tile of the bf16-DEST reduce
        if cb <= CB_BUDGET:
            return p, rmax, cb, rt
    return None


# Routing (tt/mm_config.py, tt/mlp.py, tt/attention.py): the row-owning matmul for K <= ROW_MAX_K at >= ROW_MIN_RPC
# tile rows per core (M = 16384 = 4.3 rows/core on 12x10); below that the single weight stream (~15 GB/s) loses to
# minimal_matmul. K = 2048 / 3584 (o / out / down) lose: every core reads all its x rows before its first full-K panel.
# Row-owning matmul is off on the precise path.
ROW_ENABLED = pick(True, False)
ROW_MAX_K = 1024
ROW_MIN_RPC = 4


def _out_depth(swiglu, norm=False):
    # output CB = depth * rt * pwo tiles; deeper lets the matmul run ahead of the (write-bound) writer. The add+norm
    # prologue uses 12: 16 leaves no room for its CBs.
    return 2 if swiglu else (12 if norm else 16)


# Prologue limits: shapes outside the stressed row counts keep the separate add+norm program.
NORM_MAX_M = 16384
NORM_MAX_RPC = 5  # tile rows per core
NORM_FID = pick("hifi2", "hifi4")  # the norm's multiply fidelity


def _grow0(norm) -> int:
    """Bytes per datum of the gamma ([32, K], equal rows) read as 64 B per face + local replication, else 0."""
    if norm is None:
        return 0
    gm = norm["gamma"]
    if tuple(gm.padded_shape)[-2] != TILE or gm.layout != ttnn.TILE_LAYOUT:
        return 0
    return {ttnn.bfloat16: 2, ttnn.float32: 4}.get(gm.dtype, 0)


def use_norm(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu, h, d) -> bool:
    """row_matmul(norm=...) possible: whole tile rows, bf16 h and d of shape [.., M, K] (TILE)."""
    if not ROW_ENABLED:
        return False
    if M > NORM_MAX_M:
        # the prologue hung at 32768 rows; only the stressed row counts take it
        return False
    if swiglu and fp32_acc:
        # SwiGLU + prologue with fp32 DEST hung once at 32768 rows
        return False
    if h.dtype != ttnn.bfloat16 or d.dtype != ttnn.bfloat16 or h.layout != ttnn.TILE_LAYOUT or d.layout != ttnn.TILE_LAYOUT:
        return False
    if tuple(h.padded_shape) != tuple(d.padded_shape) or h.shape[-1] != K or M % TILE or K % TILE or K > ROW_MAX_K:
        return False
    g = _grid(device)
    if math.ceil(M / TILE) < ROW_MIN_RPC * g.x * g.y or N % TILE:
        return False
    if math.ceil(math.ceil(M / TILE) / (g.x * g.y)) > NORM_MAX_RPC:
        # a stray write appeared at 10 tile rows per core (11x10); the stressed row counts give <= 5 per core on
        # 11x10 / 12x10, so the guard is grid-relative
        return False
    pn = plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu, norm=True)
    p0 = plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu)
    # only where the prologue's CBs leave the matmul its own panel width (32768 rows would drop swiglu to pw 4)
    return pn is not None and p0 is not None and pn[0] == p0[0]


# GDN input add+RMSNorm in the DUAL (qkv + z) prologue, normed x also written out for the gates kernel
# (tt/decoder_layer.py defers the end-of-layer add+norm into the next GDN layer).
def use_dual_norm(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, h, d, fidelity=None) -> bool:
    if not use_dual(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, fidelity=fidelity):
        return False
    if not use_norm(device, M, K, N1 + N2, x_dtype, w_dtype, fp32_acc, False, h, d):
        return False
    pn = dual_plan(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, norm=True)
    return pn is not None and pn[0] == dual_plan(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc)[0]


def use_row(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu=False, fidelity=None) -> bool:
    if not ROW_ENABLED or K > ROW_MAX_K or K % TILE or N % TILE:
        return False
    g = _grid(device)
    if math.ceil(M / TILE) < ROW_MIN_RPC * g.x * g.y:
        return False
    return plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu) is not None


# DUAL: GDN qkv + z over the same x in one op (x read once, one weight stream). Where the 2D column-group matmul
# (tt/mm_col.py) applies, row_matmul(w2=...) runs it instead.
def use_dual(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, fidelity=None) -> bool:
    if _col_dual(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc):
        return True
    return (use_row(device, M, K, N1 + N2, x_dtype, w_dtype, fp32_acc, fidelity=fidelity)
            and dual_plan(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc) is not None)


def _col_dual(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc) -> bool:
    from models.demos.pplx_embed_v2_context.tt import mm_col

    return mm_col.use_col(device, M, K, N1, x_dtype, w_dtype, fp32_acc, N2=N2)


def dual_plan(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, norm=False):
    """plan() for x @ [w | w2] with every panel inside one of the two weights (pw divides both widths)."""
    for p in (8, 4, 2, 1):
        if (N1 // TILE) % p == 0 and (N2 // TILE) % p == 0:
            pl = plan(device, M, K, N1 + N2, x_dtype, w_dtype, fp32_acc, False, p, norm=norm)
            if pl is not None:
                return pl
    return None


def row_matmul(x, w, *, out_dtype=ttnn.bfloat16, fidelity="lofi", fp32_acc=True, swiglu=False, pw=None,
               memory_config=None, w2=None, norm=None):
    """y = x @ w (SwiGLU: silu(gate) * up of it). w2 (DUAL): (x @ w, x @ w2) from one op -- x read once, one weight
    stream over w's panels then w2's (GDN qkv + z).
    norm = dict(h, d, gamma, eps, x_dtype, yres): x is not an input (pass None); the op computes
    yres = h + d (bf16; yres may be h itself: in-place residual update) and x = rms_norm(yres) * gamma (x_dtype, in L1
    only) in its prologue (gamma: fused_norm.make_gamma, fp32 [1, 1, 32, K])."""
    if norm is None and w2 is not None and not swiglu and _col_dual(
            x.device(), x.shape[-2], x.shape[-1], w.shape[-1], w2.shape[-1], x.dtype, w.dtype, fp32_acc):
        from models.demos.pplx_embed_v2_context.tt import mm_col

        return mm_col.col_matmul(x, w, w2=w2, out_dtype=out_dtype, fidelity=fidelity, fp32_acc=fp32_acc,
                                 memory_config=memory_config)
    if norm is not None:
        h = norm["h"]
        device = h.device()
        M, K = h.shape[-2], h.shape[-1]
        x_dtype = norm["x_dtype"]
        x = h  # shapes / allocation only; never read
    else:
        device = x.device()
        M, K = x.shape[-2], x.shape[-1]
        x_dtype = x.dtype
    fidelity = _FID_ENUM.get(fidelity, fidelity)
    N = w.shape[-1]
    Mt, Kt, Nt = math.ceil(M / TILE), K // TILE, N // TILE
    dual = w2 is not None
    N2 = w2.shape[-1] if dual else 0
    Nt2 = N2 // TILE
    if dual:
        assert not swiglu and w2.dtype == w.dtype and w2.shape[-2] == K, (w.shape, w2.shape)
        pl = dual_plan(device, M, K, N, N2, x_dtype, w.dtype, fp32_acc, norm=norm is not None)
    else:
        pl = plan(device, M, K, N, x_dtype, w.dtype, fp32_acc, swiglu, pw, norm=norm is not None)
    if pl is None:
        raise ValueError(f"row_matmul: no plan for M={M} K={K} N={N} N2={N2}")
    pw, _, _, rt = pl
    slots = _slots(Nt + Nt2, swiglu)
    S = 1  # weight-panel sender cores
    n_panels = (Nt + Nt2) // pw
    P1 = Nt // pw
    pwo = pw // 2 if swiglu else pw
    Nto = Nt // 2 if swiglu else Nt
    g = _grid(device)
    G = g.x * g.y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    out_shape = list(x.shape)
    out_shape[-1] = Nto * TILE
    y = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device,
                                       memory_config or ttnn.DRAM_MEMORY_CONFIG)
    y2 = None
    if dual:
        out_shape2 = list(x.shape)
        out_shape2[-1] = N2
        y2 = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape2), out_dtype, ttnn.TILE_LAYOUT, device,
                                            memory_config or ttnn.DRAM_MEMORY_CONFIG)
    lo = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    hi = device.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, g.y - 1))
    sender_cores = list(ttnn.corerange_to_cores(cores, row_wise=True))[:S]
    snd = [device.worker_core_from_logical_core(c) for c in sender_cores]
    snd_rt = [v for c in snd for v in (c.x, c.y)]
    rd_rt, wr_rt, cp_rt = [], [], []
    n_out = None
    mask = norm.get("mask") if norm is not None else None
    if mask is not None:
        assert mask.layout == ttnn.TILE_LAYOUT and mask.padded_shape[-2] == M and mask.padded_shape[-1] == TILE
    if norm is not None and norm.get("n_out") is not None:
        n_out = norm["n_out"]
        assert n_out.dtype == x_dtype and tuple(n_out.padded_shape) == tuple(norm["h"].padded_shape)
    if norm is not None:
        nt = (norm["h"], norm["d"], norm["gamma"], norm["yres"])
        norm_rt = [t.buffer_address() for t in nt]
        norm_acc = [v for t in nt for v in _acc(t)]
    else:
        norm_rt, norm_acc = [], [v for _ in range(4) for v in _acc(y)]
    rd_acc_n = len(norm_acc) - len(_acc(norm["yres"] if norm is not None else y))  # h, d, gamma accessors
    base, extra = divmod(Mt, G)
    row = 0
    for i, c in enumerate(ttnn.corerange_to_cores(cores, row_wise=True)):
        n = base + (1 if i < extra else 0)
        me = i if i < S else S
        rd_rt.append(((c.x, c.y), [x.buffer_address(), w.buffer_address(), row, n, me, lo.x, lo.y, hi.x, hi.y,
                                   (w2 if dual else w).buffer_address(), *snd_rt, *norm_rt[:3],
                                   *([mask.buffer_address()] if mask is not None else [])]))
        wr_rt.append(((c.x, c.y), [y.buffer_address(), row, n, (y2 if dual else y).buffer_address(), *norm_rt,
                                   *([n_out.buffer_address()] if n_out is not None else [])]))
        cp_rt.append(((c.x, c.y), [n]))
        row += n
    rmax = base + (1 if extra else 0)
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "reader.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[Kt, Nt, pw, n_panels, G, S, slots,
                                                 P1 if dual else n_panels, Nt2, int(norm is not None),
                                                 *_acc(x), *_acc(w),
                                                 *_acc(w2 if dual else w), min(NORM_RBLK, Kt), *norm_acc[:rd_acc_n],
                                                 *_acc(mask if mask is not None else y), int(mask is not None),
                                                 _grow0(norm)],
                              runtime_args=rd_rt,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "writer.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[Nto, pwo, n_panels, P1 if dual else n_panels, Nt2,
                                                 int(norm is not None) | (4 if norm is not None and norm.get("n_out") is not None else 0),
                                                 Kt, min(NORM_RBLK, Kt),
                                                 *_acc(y), *_acc(y2 if dual else y), *norm_acc, *_acc(n_out or y)],
                              runtime_args=wr_rt,
                              config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "compute.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[Kt, pw, n_panels, int(swiglu),
                                                 int(out_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)), rt,
                                                 int(norm is not None), _f32_bits(1.0 / K),
                                                 _f32_bits(norm["eps"] if norm is not None else 0.0),
                                                 _FID_INT[norm.get("fid", NORM_FID) if norm is not None else "lofi"],
                                                 int(mask is not None)],
                              runtime_args=cp_rt,
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=_FID[fidelity],
                                                                  fp32_dest_acc_en=fp32_acc)),
    ]
    cbs = [_cb(0, max(1, rmax) * Kt, x_dtype, cores), _cb(1, slots * Kt * pw, w.dtype, cores),
           _cb(16, _out_depth(swiglu, norm is not None) * rt * pwo, out_dtype, cores)]
    if norm is not None:
        rb = min(NORM_RBLK, Kt)
        hd, dd, gd = norm["h"].dtype, norm["d"].dtype, norm["gamma"].dtype
        cbs += [_cb(2, NORM_AB_DEPTH * rb, hd, cores), _cb(3, NORM_AB_DEPTH * rb, dd, cores), _cb(4, 1, ttnn.bfloat16, cores),
                _cb(5, Kt, gd, cores), _cb(17, 2 * rb, hd, cores), _cb(24, Kt, hd, cores),
                _cb(25, Kt, ttnn.bfloat16, cores), _cb(26, 1, ttnn.bfloat16, cores)]
        if mask is not None:
            cbs += [_cb(6, 2, mask.dtype, cores), _cb(27, 1, ttnn.bfloat16, cores)]
        if not fp32_acc:
            cbs += [_cb(28, 1, ttnn.float32, cores)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(1 + S)]
    if dual:
        ttnn.generic_op([x, w, w2, y2, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
        return y, y2
    if norm is not None:
        io = [norm["h"], norm["d"], norm["gamma"], w] + ([w2] if dual else []) + (
            [] if norm["yres"] is norm["h"] else [norm["yres"]]) + ([n_out] if n_out is not None else []) + (
            [mask] if mask is not None else []) + (
            [y2] if dual else []) + [y]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
        return (y, y2) if dual else y
    ttnn.generic_op([x, w, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y
