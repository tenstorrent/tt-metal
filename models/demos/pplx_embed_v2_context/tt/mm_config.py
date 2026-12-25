# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefill matmul configuration helper.

    from models.demos.pplx_embed_v2_context.tt.mm_config import prefill_linear_kwargs
    y = ttnn.linear(x, w, **prefill_linear_kwargs(device, M, K, N, w_dtype=w.dtype, act_dtype=x.dtype,
                                                   out_dtype=ttnn.bfloat16, fidelity="lofi"))

M = rows of x (B * S_pad, packed), K = x width, N = w width; x [1, 1, M, K] TILE DRAM interleaved,
w [1, 1, K, N] TILE DRAM interleaved. Returns dict(program_config=..., compute_kernel_config=...,
memory_config=DRAM, dtype=out_dtype). The program config is the 2D multicast config with a larger
in0_block_w and output block chosen to fit L1 (the ttnn default fixes in0_block_w=4).
`grid` defaults to device.compute_with_storage_grid_size() (never hard-coded).
"""

from __future__ import annotations

import math
import os

import ttnn
from models.demos.pplx_embed_v2_context.tt import mm_nn, mm_row

TILE = 32
_TILE_BYTES = {
    "BFLOAT16": 2048,
    "FLOAT32": 4096,
    "BFLOAT8_B": 1088,
    "BFLOAT4_B": 576,
}
_FIDELITY = {
    "lofi": ttnn.MathFidelity.LoFi,
    "hifi2": ttnn.MathFidelity.HiFi2,
    "hifi3": ttnn.MathFidelity.HiFi3,
    "hifi4": ttnn.MathFidelity.HiFi4,
}
L1_BUDGET = 1_200_000  # bytes of CBs per core we allow (BH L1 1.5 MB minus runtime reserve)


def tile_bytes(dtype) -> int:
    name = str(dtype).split(".")[-1].upper()
    return _TILE_BYTES[name]


def ckc(fidelity="lofi", fp32_acc=True, packer_l1_acc=True, approx=False) -> ttnn.WormholeComputeKernelConfig:
    f = _FIDELITY[fidelity] if isinstance(fidelity, str) else fidelity
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=f, math_approx_mode=approx, fp32_dest_acc_en=fp32_acc, packer_l1_acc=packer_l1_acc
    )


def _divisors_desc(n: int):
    return [d for d in range(n, 0, -1) if n % d == 0]


def _subblock(bh: int, bw: int, max_tiles: int) -> tuple[int, int]:
    """Largest h*w <= max_tiles with h | bh, w | bw; prefer wide (w), required h=1 unless w == bw."""
    best = (1, 1)
    for w in _divisors_desc(bw):
        if w > max_tiles:
            continue
        for h in _divisors_desc(bh):
            if h * w > max_tiles:
                continue
            if h > 1 and w != bw:
                continue
            if h * w > best[0] * best[1]:
                best = (h, w)
            break
    return best


def cb_bytes(bh, bw, kw, act_dtype, w_dtype, out_dtype, fp32_acc, packer_l1_acc) -> int:
    in0 = 2 * bh * kw * tile_bytes(act_dtype)
    in1 = 2 * bw * kw * tile_bytes(w_dtype)
    out = bh * bw * tile_bytes(out_dtype)
    interm_tile = 4096 if fp32_acc else 2048
    interm = bh * bw * interm_tile if (packer_l1_acc or tile_bytes(out_dtype) != interm_tile) else 0
    return in0 + in1 + out + interm


def _best_sub(bh: int, bw: int, max_tiles: int) -> int:
    sh, sw = _subblock(bh, bw, max_tiles)
    return sh * sw


_SUB_EFF = {1: 0.4, 2: 0.7, 3: 0.85}  # relative throughput of small output subblocks (measured trend, 1x1 stalls)


def _choose_pn(nt: int, gx: int, max_sub: int) -> int:
    """per_core_N minimizing modeled time pn / subblock_eff over grid widths gx .. gx/2."""
    best = None
    for cols in range(gx, max(1, gx // 2) - 1, -1):
        pn = math.ceil(nt / cols)
        cost = pn / _SUB_EFF.get(_best_sub(1, pn, max_sub), 1.0)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, pn)
    return best[1]


def prefill_program_config(
    grid,
    M: int,
    K: int,
    N: int,
    *,
    act_dtype=ttnn.bfloat16,
    w_dtype=ttnn.bfloat8_b,
    out_dtype=ttnn.bfloat16,
    fp32_acc: bool = True,
    packer_l1_acc: bool = True,
    in0_block_w: int | None = None,
    out_block_h: int | None = None,
    per_core_N: int | None = None,
    fused_activation=None,
    max_block_h: int = 16,
    l1_budget: int = L1_BUDGET,
):
    """2D multicast config for [M, K] x [K, N] on grid (gx, gy): M split over y, N over x.

    The output block is the full per-core width (bw = per_core_N) and out_block_h rows; per_core_M is
    rounded up to a multiple of out_block_h (a prime per_core_M would force 1-row blocks)."""
    gx, gy = (grid.x, grid.y) if hasattr(grid, "x") else grid
    mt, kt, nt = math.ceil(M / TILE), math.ceil(K / TILE), math.ceil(N / TILE)
    max_sub = 4 if fp32_acc else 8
    pn = per_core_N or _choose_pn(nt, gx, max_sub)
    gx_used = math.ceil(nt / pn)
    pm0 = math.ceil(mt / gy)
    kws = [in0_block_w] if in0_block_w else [d for d in _divisors_desc(kt) if d <= 8]
    best = None
    for kw in kws:
        bhs = [out_block_h] if out_block_h else range(min(pm0, max_block_h), 0, -1)
        for bh in bhs:
            if cb_bytes(bh, pn, kw, act_dtype, w_dtype, out_dtype, fp32_acc, packer_l1_acc) > l1_budget:
                continue
            pm = math.ceil(pm0 / bh) * bh
            waste = pm / pm0
            sub = _best_sub(bh, pn, max_sub)
            # modeled cost: padded rows, small subblock stalls, short K blocks (per-block overhead)
            cost = waste / _SUB_EFF.get(sub, 1.0) * (1.0 + 0.5 / kw) * (1.0 + 1.0 / bh)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, kw, bh, pm)
    if best is None:
        raise ValueError(f"no matmul block fits L1 for M={M} K={K} N={N}")
    _, kw, bh, pm = best
    sh, sw = _subblock(bh, pn, max_sub)
    gy_used = math.ceil(mt / pm)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx_used, gy_used),
        in0_block_w=kw,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=bh,
        out_block_w=pn,
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=False,
        fused_activation=fused_activation,
        fuse_batch=True,
    )


def prefill_linear_kwargs(
    device,
    M: int,
    K: int,
    N: int,
    *,
    act_dtype=ttnn.bfloat16,
    w_dtype=ttnn.bfloat8_b,
    out_dtype=ttnn.bfloat16,
    fidelity="lofi",
    fp32_acc: bool = True,
    packer_l1_acc: bool = True,
    fused_activation=None,
    memory_config=None,
    **pc_overrides,
) -> dict:
    grid = device.compute_with_storage_grid_size()
    if math.ceil(N / TILE) < 4 and not pc_overrides:
        # tiny N (e.g. GDN ba, N=32): the ttnn default (1D) is as good; a 2D config would use one column
        return dict(
            compute_kernel_config=ckc(fidelity, fp32_acc, packer_l1_acc),
            memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
            dtype=out_dtype,
        )
    pc = prefill_program_config(
        grid,
        M,
        K,
        N,
        act_dtype=act_dtype,
        w_dtype=w_dtype,
        out_dtype=out_dtype,
        fp32_acc=fp32_acc,
        packer_l1_acc=packer_l1_acc,
        fused_activation=fused_activation,
        **pc_overrides,
    )
    return dict(
        program_config=pc,
        compute_kernel_config=ckc(fidelity, fp32_acc, packer_l1_acc),
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        dtype=out_dtype,
    )


# static CB bytes per core a minimal_matmul may take. The residual stream lives in L1 (tt/decoder_layer.py,
# ~280 KB/core at 16384 rows) while the projections run; the (8,16,8) GDN-z blocks needed 1.33 MB of CBs and clashed
# with it. Blocks are shrunk (K first) until they fit. PPLX_MM_CB_BUDGET_KB=0 disables the cap.
MM_O_OLD = os.environ.get("PPLX_MM_O_OLD", "0") == "1"
MM_CB_BUDGET = int(os.environ.get("PPLX_MM_CB_BUDGET_KB", "1100")) * 1024
_TB = {"BFLOAT16": 2048, "FLOAT32": 4096, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}


def _tile_bytes(dtype) -> int:
    return _TB.get(str(dtype).split(".")[-1], 2048)


def minimal_cb_bytes(mb, kb, nb, in0_dtype, in1_dtype, out_dtype, fp32_acc=True) -> int:
    """Static CB bytes of one minimal_matmul core (minimal_matmul_program_factory.cpp: in0/in1/out double buffered,
    fp32 or bf16 intermediate block, + bias row)."""
    t0, t1, to = _tile_bytes(in0_dtype), _tile_bytes(in1_dtype), _tile_bytes(out_dtype)
    return 2 * mb * kb * t0 + 2 * kb * nb * t1 + 2 * mb * nb * to + mb * nb * (4096 if fp32_acc else 2048) + nb * to


def _is_lofi(fidelity) -> bool:
    return fidelity == "lofi" or fidelity == ttnn.MathFidelity.LoFi


def minimal_block_config(device, M: int, K: int, N: int, dtypes=None, fidelity=None):
    blocks = _minimal_block_config(device, M, K, N, lofi=_is_lofi(fidelity))
    if blocks is None:
        return None
    mb, kb, nb, sh, sw = blocks
    if dtypes is None:  # callers without dtypes (attention._linear) get the conservative bf16 estimate
        dtypes = (ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16, True)
    while MM_CB_BUDGET > 0 and dtypes is not None and minimal_cb_bytes(mb, kb, nb, *dtypes) > MM_CB_BUDGET and kb > 1:
        kb //= 2
    while MM_CB_BUDGET > 0 and dtypes is not None and minimal_cb_bytes(mb, kb, nb, *dtypes) > MM_CB_BUDGET and nb > sw:
        nb //= 2
    return ttnn.MinimalMatmulConfig(
        M_block_size=mb,
        K_block_size=kb,
        N_block_size=nb,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )


def _minimal_block_config(device, M: int, K: int, N: int, lofi: bool = False):
    """Tuned ttnn.experimental.minimal_matmul blocks for the model's projection shapes, or None when the 2D-mcast
    ttnn.linear config is better: gdn_qkv 1.366 -> 1.215, gdn_z 0.504 -> 0.455, gdn_out 0.364 -> 0.337,
    attn_qkv 0.756 -> 0.656, attn_gate 0.510 -> 0.457, attn_o 0.363 -> 0.339 (similar or better at 65536)."""
    nt = math.ceil(N / TILE)
    if lofi and K < 2 * N and M > 4096:
        # LoFi: the FPU is no longer the limit; N >= 4096: M16K8N4 4x1 (gdn_qkv 1.202 -> 1.155 ms); N < 4096: ttnn.linear + 2D config wins
        # (gdn_z 0.445 -> 0.427 ms, bfp8 output 0.338 -> 0.299).
        if nt < 128:
            return None
        blocks = (16, 8, 4, 4, 1)
    elif K >= 2 * N:
        # At LoFi and M > 4096 (only the attention o-proj, K 2048 N 1024, bfp8 x) M8K8N8 2x2 beats
        # M4K8N4 1x4; env PPLX_MM_O_OLD=1 reverts
        blocks = (8, 8, 8, 2, 2) if lofi and M > 4096 and not MM_O_OLD else (4, 8, 4, 1, 4)
    elif mm_row.SMALLM and nt >= 128 and lofi and M <= 4096:
        # gdn qkv, N 6144, LoFi, M=4096: M4K8N16 2x2 0.319 -> 2D linear 0.267 ms
        return None
    elif mm_row.SMALLM and nt >= 128 and M <= 4096:
        # gdn qkv, N 6144, HiFi2, M=4096: M4K8N16 2x2 0.362 -> M2K8N8 1x4 0.327 ms
        blocks = (2, 8, 8, 1, 4)
    elif nt >= 128:  # N >= 4096
        blocks = (4, 8, 16, 2, 2) if M <= 4096 else (8, 16, 4, 2, 2)
    elif M <= 4096:
        return None
    else:
        blocks = (8, 16, 8, 4, 1)
    mb, kb, nb, sh, sw = blocks
    kt = math.ceil(K / TILE)
    while kt % kb:
        kb //= 2
    return mb, kb, nb, sh, sw


def prefill_matmul(
    x, w, *, out_dtype=ttnn.bfloat16, fidelity="hifi2", fp32_acc=True, memory_config=None, fused_activation=None
):
    """x [1, 1, M, K] @ w [1, 1, K, N] (both TILE, DRAM interleaved) with the measured-best op per shape:
      N < 4 tiles      -> ttnn.linear default (1D)                               e.g. GDN ba
      tuned table hit  -> ttnn.experimental.minimal_matmul + minimal_block_config  (all projections at M > 4096,
                          K >= 2N and N >= 4096 at every M)
      otherwise        -> ttnn.linear + prefill_program_config                    (N 2048-3072 at M <= 4096)
    fused_activation: ttnn.UnaryWithParam applied to the output tile (e.g. SIGMOID for the attention gate).
    """
    M, K, N = x.shape[-2], x.shape[-1], w.shape[-1]
    mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if math.ceil(N / TILE) < 4:
        kw = dict(compute_kernel_config=ckc(fidelity, fp32_acc, True), memory_config=mem, dtype=out_dtype)
        y = ttnn.linear(x, w, **kw)
        if fused_activation is not None:
            raise ValueError("fused_activation is not supported for N < 128")
        return y
    if fused_activation is None and mm_nn.use_nn(
        x.device(), M, K, N, x.dtype, w.dtype, fp32_acc, out_dtype, site="out"
    ):
        # narrow-N generic_op matmul (tt/mm_nn.py, PPLX_MM_NN) -- in practice the GDN out projection K=2048
        return mm_nn.nn_matmul(
            x, w, out_dtype=out_dtype, fidelity=fidelity, fp32_acc=fp32_acc, memory_config=memory_config
        )
    if (
        fused_activation is None
        and memory_config is None
        and mm_row.use_row(x.device(), M, K, N, x.dtype, w.dtype, fp32_acc, fidelity=fidelity)
    ):
        # row-owning generic_op matmul (tt/mm_row.py) for the K=1024 projections at >= 4 rows/core
        return mm_row.row_matmul(x, w, out_dtype=out_dtype, fidelity=fidelity, fp32_acc=fp32_acc)
    cfg = minimal_block_config(x.device(), M, K, N, dtypes=(x.dtype, w.dtype, out_dtype, fp32_acc), fidelity=fidelity)
    if cfg is not None:
        return ttnn.experimental.minimal_matmul(
            x,
            w,
            config=cfg,
            fused_activation=fused_activation,
            compute_kernel_config=ckc(fidelity, fp32_acc, True),
            memory_config=mem,
            dtype=out_dtype,
        )
    kw = prefill_linear_kwargs(
        x.device(),
        M,
        K,
        N,
        act_dtype=x.dtype,
        w_dtype=w.dtype,
        out_dtype=out_dtype,
        fidelity=fidelity,
        fp32_acc=fp32_acc,
        memory_config=mem,
        fused_activation=fused_activation,
    )
    return ttnn.linear(x, w, **kw)
