# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Row-owning matmul, one ttnn.generic_op. Kernels: tt/kernels/mm_row/.

    y = row_matmul(x, w, out_dtype=ttnn.bfloat8_b, fidelity="lofi", fp32_acc=False, swiglu=True)

x [1, 1, M, K] TILE DRAM interleaved; w [1, 1, K, N] TILE DRAM interleaved (bfp8). Every core owns whole tile rows
of x (all of K, read once into L1); w is streamed as full-K column panels of pw tiles that one sender core reads
from DRAM once and multicasts to all cores. Each output tile is one DST accumulation over all of K, packed straight
to the output (no partial sums / L1 accumulation / copy pass as in minimal_matmul). swiglu: w is the tile-pair
interleaved [gate|up] weight (tt/mlp.py swiglu_interleave), output N/2 wide = silu(gate) * up.
Load balance: Mt tile rows over G cores (4.27 rows per core at M = 16384 on 12x10 -> max 5 = 85 %).
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

import ttnn

TILE = 32
KDIR = Path(__file__).resolve().parent / "kernels" / "mm_row"
_TB = {"BFLOAT16": 2048, "FLOAT32": 4096, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}
_FID = {
    "lofi": ttnn.MathFidelity.LoFi,
    "hifi2": ttnn.MathFidelity.HiFi2,
    "hifi3": ttnn.MathFidelity.HiFi3,
    "hifi4": ttnn.MathFidelity.HiFi4,
}
_FID_INT = {"lofi": 0, "hifi2": 2, "hifi3": 3, "hifi4": 4}  # ckernel::MathFidelity values (compute CTA)
_FID_ENUM = {
    ttnn.MathFidelity.LoFi: "lofi",
    ttnn.MathFidelity.HiFi2: "hifi2",
    ttnn.MathFidelity.HiFi3: "hifi3",
    ttnn.MathFidelity.HiFi4: "hifi4",
}
CB_BUDGET = 1100 * 1024  # same cap as mm_config.MM_CB_BUDGET (the L1 residual stream shares L1)


GRID = None  # (gx, gy) override: tests run the op on a sub-grid of the device grid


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


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


SENDERS = 1  # weight-panel sender cores (each reads + multicasts Kt / S panel rows); 4 was slower
DBG = 0  # probe only (reader.cpp DBG bits)
# weight multicast groups: "grid" = one sender multicasts each panel to all G cores (measured ~31 GB/s: 119 acks per
# 16 KB packet); "row" = the first core of every grid row reads the panel from DRAM itself and multicasts it along its
# row only (gx - 1 destinations, the rows' trees use disjoint links; DRAM reads of w x gy)
GROUP = os.environ.get("PPLX_MM_ROW_GROUP", "grid")
SLOTS = int(os.environ.get("PPLX_MM_ROW_SLOTS", "2"))  # weight panel slots per core (pipeline depth)
# wide non-SwiGLU outputs (GDN qkv, N=6144, bf16 out: write-bound) take a 3rd slot: 0.981/0.982 ->
# 0.934/0.938 ms at M=16384 (gdn_z 0.27 -> 0.28, attn_qkv 0.358 -> 0.37, swiglu neutral, so only there); 0 = off
SLOTS_WIDE_NT = int(os.environ.get("PPLX_MM_ROW_SLOTS_WIDE_NT", "192"))


def _slots(Nt, swiglu):
    return 3 if SLOTS == 2 and SLOTS_WIDE_NT and not swiglu and Nt >= SLOTS_WIDE_NT else SLOTS


BALANCE = os.environ.get("PPLX_MM_ROW_BALANCE", "0") == "1"  # partial-row balance: neutral


# NORM prologue (residual add + RMSNorm inside the matmul, see row_matmul(norm=...)): CB bytes on top of the
# matmul's (h / d chunks 2 x rblk, y out 2 x rblk, y row Kt, y^2 row Kt, gamma Kt fp32, rstd + scaler)
# 11x10, M=16384, h in L1, traced: old two-op path (add_rms_norm 0.185 + swiglu 0.539) 0.717 ms ->
# 0.698 (fp32 gamma) / 0.672 (bf16 gamma, default; PPLX_MM_ROW_NORM_GAMMA=fp32), cos vs torch 0.999489 (old) /
# 0.999467 / 0.999469; rblk 8 0.678-0.688 (no gain); norm fidelity hifi4 / hifi2 / lofi 0.672 / 0.667 / 0.662 (lofi cos
# 0.99900). h in DRAM: 0.860 -> 0.782. Split: SFPU square 38 us, phase-3 math 14, h/d reads ~85 (the d
# DRAM floor), packs/reduce/inits ~44 -> compute and IO only half overlap (a/b CBs hold half a row).
# y^2 on the FPU from the y row CB instead of the SFPU (SQF): 0.670 -> 0.636 ms (HiFi4;
# HiFi2 0.629), bit-identical; h/d CB depth 4 / 6 chunks 0.641 / 0.647 (no gain) -> depth 2. DRAM h: 0.858 -> 0.747.
NORM_GAMMA_DTYPE = {"fp32": ttnn.float32, "bf16": ttnn.bfloat16}[os.environ.get("PPLX_MM_ROW_NORM_GAMMA", "bf16")]
NORM_RBLK = int(os.environ.get("PPLX_MM_ROW_NORM_RBLK", "4"))


def norm_cb_bytes(Kt, h_dtype=ttnn.bfloat16, d_dtype=ttnn.bfloat16, g_dtype=None):
    g_dtype = g_dtype or NORM_GAMMA_DTYPE
    rb = min(NORM_RBLK, Kt)
    return (
        NORM_AB_DEPTH * rb * (_tb(h_dtype) + _tb(d_dtype))
        + 2 * rb * _tb(h_dtype)
        + Kt * (_tb(h_dtype) + 2048)
        + Kt * _tb(g_dtype)
        + 2048
        + 2048
        + 3 * 2048
    )  # + token mask (2) + masked rstd


def plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu, pw=None, norm=False):
    """(pw, rows per core max, CB bytes, rt) or None when the shape does not fit."""
    g = _grid(device)
    G = g.x * g.y
    Mt, Kt, Nt = math.ceil(M / TILE), math.ceil(K / TILE), math.ceil(N / TILE)
    rmax = Mt // G + 2  # full rows + up to 2 partial rows (balance, see row_matmul)
    if norm:  # no balance with the prologue: the exact x CB size
        rmax = Mt // G + (1 if Mt % G else 0)
    max_pw = 4 if fp32_acc else 8
    cands = [pw] if pw else [p for p in (8, 4, 2, 1) if p <= max_pw]
    for p in cands:
        if Nt % p or (swiglu and p % 2):
            continue
        rt = max(1, min(max_pw // p, rmax))
        cb = (
            rmax * Kt * _tb(x_dtype)
            + _slots(Nt, swiglu) * Kt * p * _tb(w_dtype)
            + _out_depth(swiglu, norm) * rt * p * 2048
        )
        if norm:
            cb += norm_cb_bytes(Kt) + (4096 if NORM_RTREE == 2 and not fp32_acc else 0)
        if cb <= CB_BUDGET:
            return p, rmax, cb, rt
    return None


# Routing (tt/mm_config.py, tt/mlp.py, tt/attention.py): the row-owning matmul for K <= ROW_MAX_K at >= ROW_MIN_RPC
# tile rows per core (M = 16384 = 4.3 rows/core on 12x10); below that the single weight stream (~15 GB/s) loses to
# minimal_matmul. K = 2048 / 3584 (o / out / down) lose: every core
# reads all its x rows before its first full-K panel.
# env PPLX_MM_ROW=0 disables everywhere.
ROW_ENABLED = os.environ.get("PPLX_MM_ROW", "1") == "1"
ROW_MAX_K = 1024
# K = 2048 with a block-float x (= attention o: bfp8 gated input, LoFi) once the output CB is deep:
# attn_o M=16384 row 0.267 ms (depth 16) vs minimal 0.296 (gdn out, bf16 x HiFi2: 0.477 vs 0.339 -> stays minimal)
# in-model it was noise -> default off
ROW_MAX_K_BFP = int(os.environ.get("PPLX_MM_ROW_MAX_K_BFP", "1024"))
# sender: read panel p+1 while panel p multicasts: no gain (swiglu s3 0.541 -> 0.536, s2 0.536 -> 0.701)
PIPE = os.environ.get("PPLX_MM_ROW_PIPE", "0") == "1"
WB = os.environ.get("PPLX_MM_ROW_WB", "0") == "1"  # writer: one wait / flush per full row (pwo tiles), not per tile
# output CB = depth * rt * pwo tiles; deeper lets the matmul run ahead of the (write-bound) writer.
# At M=16384: gdn_qkv depth 2/4/8/12/16/24 = 0.933/0.904/0.865/0.839/0.837/0.838 ms, gdn_z 0.270 ->
# 0.254 at 16, swiglu flat (0.535-0.536) -> 16 for non-SwiGLU, 2 for SwiGLU. PPLX_MM_ROW_OUT_DEPTH=<n> forces n.
OUT_DEPTH = int(os.environ.get("PPLX_MM_ROW_OUT_DEPTH", "0"))


def _out_depth(swiglu, norm=False):
    # 12 with the add+norm prologue (DUAL with bf16 x: 16 leaves no room for the prologue CBs; 12 vs 16 was
    # 0.839 vs 0.837 ms for gdn_qkv)
    return OUT_DEPTH or (2 if swiglu else (12 if norm else 16))


ROW_GATE = os.environ.get("PPLX_MM_ROW_GATE", "1") == "1"  # attention 'minmul' gate on row_matmul (tt/attention.py)
# block configs / routes for few rows (512-token rows, B=8 / 16); PPLX_DENSE_SMALLM=0 reverts
SMALLM = os.environ.get("PPLX_DENSE_SMALLM", "1") == "1"
ROW_MIN_RPC = int(os.environ.get("PPLX_MM_ROW_MIN_RPC", "4"))  # env knob for the small-batch A/B


# post_attention add+RMSNorm in the SwiGLU row_matmul's prologue (tt/decoder_layer.py, tt/mlp.py); 0 reverts to
# the separate fused add+norm program (tt/fused_norm.py). PPLX_MM_ROW_NORM_FID: the norm's multiply fidelity.
NORM_PRO = os.environ.get("PPLX_MM_ROW_NORM", "1") == "1"
NORM_MAX_M = int(os.environ.get("PPLX_MM_ROW_NORM_MAX_M", "16384"))  # see use_norm (hang at 32768 rows)
NORM_MAX_RPC = int(os.environ.get("PPLX_MM_ROW_NORM_MAX_RPC", "5"))  # tile rows per core: largest tested
NORM_SWIGLU_F32 = (
    os.environ.get("PPLX_MM_ROW_NORM_SWIGLU_F32", "0") == "1"
)  # can hang (see use_norm); for experiments only
# hifi2 default: faster and, with the bf16-DEST prologue, MORE accurate than hifi4
NORM_FID = os.environ.get("PPLX_MM_ROW_NORM_FID", "hifi2")
NORM_DBG = 0  # probe only (compute.cpp NDBG bits)
# bf16-DEST sum(y^2) as 8 partial accumulations + add tree (compute.cpp RTREE); fp32 DEST (DUAL) is unaffected
# 2 = RL1: per-tile row sums accumulated in fp32 in L1 by the packer (one more fp32 CB tile)
NORM_RTREE = int(os.environ.get("PPLX_MM_ROW_NORM_RTREE", "2"))
NORM_SQF = os.environ.get("PPLX_MM_ROW_NORM_SQF", "1") == "1"  # y^2 on the FPU from the y row (0: SFPU in phase 1)
# the prologue's gamma ([32, K], equal rows) read as 64 B per face from DRAM + local replication instead of
# Kt full tiles per core (64 KB bf16 per core = ~7.7 MB per call); bit-identical. PPLX_MM_ROW_NORM_GAMMA_ROW0=0 reverts.
NORM_GAMMA_ROW0 = os.environ.get("PPLX_MM_ROW_NORM_GAMMA_ROW0", "1") == "1"


# per-core row-major bf16 gamma replicas (norm["gamma_rows"], [cores, K] DRAM): each core reads its own page
# (reader GROW0 mode 8). PPLX_MM_ROW_NORM_GAMMA_ROWS=0 reverts to the row-0 reads of the shared [32, K] gamma.
# Bit-exact, but no gain (B8 15.010 vs 14.999 ms, B16 / B32 within noise) -> default off
NORM_GAMMA_ROWS = os.environ.get("PPLX_MM_ROW_NORM_GAMMA_ROWS", "0") == "1"


def _use_grows(norm) -> bool:
    if norm is None or not NORM_GAMMA_ROWS or norm.get("gamma_rows") is None:
        return False
    gr, gm = norm["gamma_rows"], norm["gamma"]
    return (
        gm.dtype == ttnn.bfloat16
        and gr.dtype == ttnn.bfloat16
        and gr.layout == ttnn.ROW_MAJOR_LAYOUT
        and tuple(gr.padded_shape)[-1] == tuple(gm.padded_shape)[-1]
        and gm.padded_shape[-1] <= 1024
    )


def _grow0(norm) -> int:
    if _use_grows(norm):
        return 8
    if norm is None or not NORM_GAMMA_ROW0:
        return 0
    gm = norm["gamma"]
    if tuple(gm.padded_shape)[-2] != TILE or gm.layout != ttnn.TILE_LAYOUT:
        return 0
    return {ttnn.bfloat16: 2, ttnn.float32: 4}.get(gm.dtype, 0)


NORM_AB_DEPTH = int(os.environ.get("PPLX_MM_ROW_NORM_AB_DEPTH", "2"))  # h / d CBs: chunks of rblk tiles


def use_norm(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu, h, d) -> bool:
    """row_matmul(norm=...) possible: whole tile rows, bf16 h and d of shape [.., M, K] (TILE), no balance mode."""
    if not (NORM_PRO and ROW_ENABLED and not BALANCE and GROUP == "grid" and not PIPE):
        return False
    if M > NORM_MAX_M:
        # the GDN DUAL prologue can hang at 32768 rows (32 x 1024 tokens); the prologues are tested up to 16384 rows,
        # so only those row counts take them
        return False
    if swiglu and fp32_acc and not NORM_SWIGLU_F32:
        # SwiGLU + prologue with fp32 DEST can hang at 32768 rows (32 x 1024 tokens) -> not used
        return False
    if (
        h.dtype != ttnn.bfloat16
        or d.dtype != ttnn.bfloat16
        or h.layout != ttnn.TILE_LAYOUT
        or d.layout != ttnn.TILE_LAYOUT
    ):
        return False
    if tuple(h.padded_shape) != tuple(d.padded_shape) or h.shape[-1] != K or M % TILE or K % TILE or K > ROW_MAX_K:
        return False
    g = _grid(device)
    if math.ceil(M / TILE) < ROW_MIN_RPC * g.x * g.y or N % TILE:
        return False
    if math.ceil(math.ceil(M / TILE) / (g.x * g.y)) > NORM_MAX_RPC:
        # the failure at 32768 rows was at 10 tile rows per core (11x10); the tested row counts give <= 5 per core
        # on 11x10 / 12x10 -> limit the rows per core too
        return False
    pn = plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu, norm=True)
    p0 = plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu)
    # only where the prologue's CBs leave the matmul its own panel width (32768 rows would drop swiglu to pw 4)
    return pn is not None and p0 is not None and pn[0] == p0[0]


# GDN input add+RMSNorm in the DUAL (qkv + z) prologue, normed x also written out for the gates kernel
# (tt/decoder_layer.py defers the end-of-layer add+norm into the next GDN layer). PPLX_MM_ROW_GDN_NORM=0 reverts.
GDN_NORM = os.environ.get("PPLX_MM_ROW_GDN_NORM", "1") == "1"


def use_dual_norm(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, h, d, fidelity=None) -> bool:
    if not (GDN_NORM and use_dual(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, fidelity=fidelity)):
        return False
    if not use_norm(device, M, K, N1 + N2, x_dtype, w_dtype, fp32_acc, False, h, d):
        return False
    pn = dual_plan(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, norm=True)
    return pn is not None and pn[0] == dual_plan(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc)[0]


def use_row(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu=False, fidelity=None) -> bool:
    lofi = fidelity is None or _FID_ENUM.get(fidelity, fidelity) == "lofi"
    bfp_x = x_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)
    kmax = max(ROW_MAX_K, ROW_MAX_K_BFP) if bfp_x and lofi and not swiglu else ROW_MAX_K
    if not ROW_ENABLED or K > kmax or K % TILE or N % TILE:
        return False
    g = _grid(device)
    if math.ceil(M / TILE) < ROW_MIN_RPC * g.x * g.y:
        return False
    return plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, swiglu) is not None


# DUAL: GDN qkv + z over the same x in one op (x read once, one weight stream): M=16384 0.719 ms vs
# 0.567 + 0.260 separate (cos identical). PPLX_MM_ROW_DUAL=0 reverts (tt/gated_deltanet.py call site).
DUAL = os.environ.get("PPLX_MM_ROW_DUAL", "1") == "1"


def use_dual(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, fidelity=None) -> bool:
    # the 2D column-group matmul (tt/mm_col.py, PPLX_MM_COL) takes DUAL (GDN qkv + z) where it applies
    # (M <= ~4.5k rows); row_matmul(w2=...) dispatches to it, so the call site (tt/gated_deltanet.py) is unchanged
    if DUAL and _col_dual(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc):
        return True
    return (
        DUAL
        and use_row(device, M, K, N1 + N2, x_dtype, w_dtype, fp32_acc, fidelity=fidelity)
        and dual_plan(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc) is not None
    )


def _col_dual(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc) -> bool:
    from models.demos.pplx_embed_v2_context.tt import mm_col

    return mm_col.use_col(device, M, K, N1, x_dtype, w_dtype, fp32_acc, site="gdn", N2=N2)


def dual_plan(device, M, K, N1, N2, x_dtype, w_dtype, fp32_acc, norm=False):
    """plan() for x @ [w | w2] with every panel inside one of the two weights (pw divides both widths)."""
    for p in (8, 4, 2, 1):
        if (N1 // TILE) % p == 0 and (N2 // TILE) % p == 0:
            pl = plan(device, M, K, N1 + N2, x_dtype, w_dtype, fp32_acc, False, p, norm=norm)
            if pl is not None:
                return pl
    return None


def row_matmul(
    x,
    w,
    *,
    out_dtype=ttnn.bfloat16,
    fidelity="lofi",
    fp32_acc=True,
    swiglu=False,
    pw=None,
    memory_config=None,
    w2=None,
    norm=None,
):
    """y = x @ w (SwiGLU: silu(gate) * up of it). w2 (DUAL): (x @ w, x @ w2) from one op -- x read once, one weight
    stream over w's panels then w2's (GDN qkv + z).
    norm = dict(h, d, gamma, eps, x_dtype, yres): x is not an input (pass None); the op computes
    yres = h + d (bf16; yres may be h itself: in-place residual update) and x = rms_norm(yres) * gamma (x_dtype, in L1
    only) in its prologue (gamma: fused_norm.make_gamma, fp32 [1, 1, 32, K])."""
    if (
        norm is None
        and w2 is not None
        and not swiglu
        and _col_dual(x.device(), x.shape[-2], x.shape[-1], w.shape[-1], w2.shape[-1], x.dtype, w.dtype, fp32_acc)
    ):
        from models.demos.pplx_embed_v2_context.tt import mm_col

        return mm_col.col_matmul(
            x, w, w2=w2, out_dtype=out_dtype, fidelity=fidelity, fp32_acc=fp32_acc, memory_config=memory_config
        )
    if norm is not None:
        assert not BALANCE and GROUP == "grid" and not PIPE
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
    S = next(v for v in (SENDERS, 4, 2, 1) if Kt % v == 0)
    if GROUP == "row":
        S = 1
    n_panels = (Nt + Nt2) // pw
    P1 = Nt // pw
    pwo = pw // 2 if swiglu else pw
    Nto = Nt // 2 if swiglu else Nt
    g = _grid(device)
    G = g.x * g.y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    out_shape = list(x.shape)
    out_shape[-1] = Nto * TILE
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    y2 = None
    if dual:
        out_shape2 = list(x.shape)
        out_shape2[-1] = N2
        y2 = ttnn.allocate_tensor_on_device(
            ttnn.Shape(out_shape2), out_dtype, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
        )
    # balance (BALANCE): every core gets `base` full rows plus, in every panel, a fixed column slice of <= 2 of the E
    # leftover rows (the multicast runs in lockstep, so per-panel work must be equal; panel-range slices were neutral)
    base, E = divmod(Mt, G) if BALANCE else (Mt // G, 0)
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
        g_used = norm["gamma_rows"] if _use_grows(norm) else norm["gamma"]
        nt = (norm["h"], norm["d"], g_used, norm["yres"])
        norm_rt = [t.buffer_address() for t in nt]
        norm_acc = [v for t in nt for v in _acc(t)]
    else:
        norm_rt, norm_acc = [], [v for _ in range(4) for v in _acc(y)]
    rd_acc_n = len(norm_acc) - len(_acc(norm["yres"] if norm is not None else y))  # h, d, gamma accessors
    if not BALANCE:
        base, extra = divmod(Mt, G)
    row = 0
    for i, c in enumerate(ttnn.corerange_to_cores(cores, row_wise=True)):
        if BALANCE:
            # the E leftover rows x (pw / unit) column units of EVERY panel, split into G contiguous ranges (each
            # <= one row's units -> <= 2 partial rows); unit = 1 tile, or one gate/up pair (2 tiles) with swiglu
            n = base
            ut = 2 if swiglu else 1
            upp = pw // ut
            U = E * upp
            u, u1 = i * U // G, (i + 1) * U // G
            ex = []  # (global row, first unit col, end unit col)
            while u < u1:
                e, c0 = divmod(u, upp)
                c1 = min(upp, c0 + (u1 - u))
                ex.append((G * base + e, c0, c1))
                u += c1 - c0
            assert len(ex) <= 2, ex
        else:
            n = base + (1 if i < extra else 0)
            ex = []
        ex2 = ex + [(0, 0, 0)] * (2 - len(ex))
        if GROUP == "row":
            a = device.worker_core_from_logical_core(ttnn.CoreCoord(0, c.y))
            b = device.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, c.y))
            me = 0 if c.x == 0 else 1
            rect, snd_c = [a.x, a.y, b.x, b.y], [a.x, a.y]
        else:
            me = i if i < S else S
            rect, snd_c = [lo.x, lo.y, hi.x, hi.y], snd_rt
        rd_rt.append(
            (
                (c.x, c.y),
                [
                    x.buffer_address(),
                    w.buffer_address(),
                    row,
                    n,
                    me,
                    *rect,
                    len(ex),
                    ex2[0][0],
                    ex2[1][0],
                    (w2 if dual else w).buffer_address(),
                    *snd_c,
                    *norm_rt[:3],
                    *([mask.buffer_address()] if mask is not None else []),
                    *([i % norm["gamma_rows"].padded_shape[0]] if _use_grows(norm) else []),
                ],
            )
        )
        ut = 2 if swiglu else 1
        uo = 1  # output tiles per unit
        wr_rt.append(
            (
                (c.x, c.y),
                [
                    y.buffer_address(),
                    row,
                    n,
                    len(ex),
                    *(v for r_, a_, b_ in ex2 for v in (r_, a_ * uo, b_ * uo)),
                    (y2 if dual else y).buffer_address(),
                    *norm_rt,
                    *([n_out.buffer_address()] if n_out is not None else []),
                ],
            )
        )
        cp_rt.append(((c.x, c.y), [n, len(ex), *(v for _, a_, b_ in ex2 for v in (a_ * ut, b_ * ut))]))
        row += n
    rmax = base + 2 if BALANCE else base + (1 if extra else 0)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[
                Kt,
                Nt,
                pw,
                n_panels,
                g.x if GROUP == "row" else G,
                S,
                DBG,
                slots,
                int(PIPE),
                P1 if dual else n_panels,
                Nt2,
                int(norm is not None),
                *_acc(x),
                *_acc(w),
                *_acc(w2 if dual else w),
                min(NORM_RBLK, Kt),
                *norm_acc[:rd_acc_n],
                *_acc(mask if mask is not None else y),
                int(mask is not None),
                _grow0(norm),
            ],
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[
                Nto,
                pwo,
                n_panels,
                int(WB and not BALANCE),
                P1 if dual else n_panels,
                Nt2,
                int(norm is not None)
                | (2 if norm is not None and NORM_DBG & 32 else 0)
                | (4 if norm is not None and norm.get("n_out") is not None else 0),
                Kt,
                min(NORM_RBLK, Kt),
                *_acc(y),
                *_acc(y2 if dual else y),
                *norm_acc,
                *_acc(n_out or y),
            ],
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
                n_panels,
                int(swiglu),
                int(out_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)),
                rt,
                int(norm is not None),
                _f32_bits(1.0 / K),
                _f32_bits(norm["eps"] if norm is not None else 0.0),
                _FID_INT[norm.get("fid", NORM_FID) if norm is not None else "lofi"],
                NORM_DBG,
                int(NORM_SQF),
                int(mask is not None),
                int(NORM_RTREE),
            ],
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=_FID[fidelity], fp32_dest_acc_en=fp32_acc),
        ),
    ]
    cbs = [
        _cb(0, max(1, rmax) * Kt, x_dtype, cores),
        _cb(1, slots * Kt * pw, w.dtype, cores),
        _cb(16, _out_depth(swiglu, norm is not None) * rt * pwo, out_dtype, cores),
    ]
    if norm is not None:
        rb = min(NORM_RBLK, Kt)
        hd, dd, gd = norm["h"].dtype, norm["d"].dtype, norm["gamma"].dtype
        cbs += [
            _cb(2, NORM_AB_DEPTH * rb, hd, cores),
            _cb(3, NORM_AB_DEPTH * rb, dd, cores),
            _cb(4, 1, ttnn.bfloat16, cores),
            _cb(5, Kt, gd, cores),
            _cb(17, 2 * rb, hd, cores),
            _cb(24, Kt, hd, cores),
            _cb(25, Kt, ttnn.bfloat16, cores),
            _cb(26, 1, ttnn.bfloat16, cores),
        ]
        if mask is not None:
            cbs += [_cb(6, 2, mask.dtype, cores), _cb(27, 1, ttnn.bfloat16, cores)]
        if NORM_RTREE == 2 and not fp32_acc:
            cbs += [_cb(28, 1, ttnn.float32, cores)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(1 + S)]
    if dual:
        ttnn.generic_op([x, w, w2, y2, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
        return y, y2
    if norm is not None:
        io = (
            [norm["h"], norm["d"], g_used, w]
            + ([w2] if dual else [])
            + ([] if norm["yres"] is norm["h"] else [norm["yres"]])
            + ([n_out] if n_out is not None else [])
            + ([mask] if mask is not None else [])
            + ([y2] if dual else [])
            + [y]
        )
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
        return (y, y2) if dual else y
    ttnn.generic_op([x, w, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y
