# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Row-split tensors and weights of the MAGI-2 refiner.

Every sequence-parallel shard's rows are split over the tensor-parallel devices too (device t of a shard holds its
rows t * R / tp ...), so the norms, residual adds, swiglu and all linears run on a device's own rows with the full
weights (replicated, gathered once on device from the checkpoint's TP shards) and no all-reduce. Only attention needs
heads over TP: q / k / v go row-split -> head-split by one all-to-all each over the TP axis (rows concatenated in
device order: the shard's row order), the attention output back by one all-to-all.
"""

from __future__ import annotations

import torch

import ttnn

from ....utils import tensor
from .layers_magi2 import matmul

HEAD_DIM = 128
TILE = 32
MIN_BLOCKED_ROWS = 4096

# minimal_matmul blockings (M, K, N block, subblock h, w) on a 12x10 grid for the full-size refiner linears (16,384
# rows per device), by (K tiles, N tiles): qkv, proj / down, up_gate (also the fused swiglu's)
_BLOCKINGS = {(128, 192): (16, 8, 4, 4, 1), (128, 128): (16, 8, 4, 4, 1), (128, 688): (8, 8, 8, 2, 2),
              (344, 128): (16, 8, 4, 4, 1)}  # fmt: skip
_SWIGLU_BLOCKING = (8, 8, 8, 2, 2)


def _mm_config(blocking) -> ttnn.MinimalMatmulConfig:
    mb, kb, nb, sh, sw = blocking
    return ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=sh, subblock_w=sw,
                                    compute_with_storage_grid_size=ttnn.CoreCoord(12, 10))  # fmt: skip


def _matmul(x: ttnn.Tensor, w: ttnn.Tensor, compute) -> ttnn.Tensor:
    """x @ w -> bf16 (fp32 accumulation): the refiner's blockings at full size, else layers_magi2.matmul."""
    blocking = _BLOCKINGS.get((w.padded_shape[-2] // TILE, w.padded_shape[-1] // TILE))
    if blocking is not None and x.padded_shape[-2] >= MIN_BLOCKED_ROWS and x.dtype == ttnn.bfloat16:
        return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=_mm_config(blocking),
                                                compute_kernel_config=compute, dtype=ttnn.bfloat16)  # fmt: skip
    return matmul(x, w, compute=compute, dtype=ttnn.bfloat16)


# ---------------------------------------------------------------- row-split tensors


def rs_axes(layout) -> list:
    axes = [None, None, None, None]
    axes[0], axes[2] = layout.tp_axis, layout.sp_axis
    return axes


def rs_upload(layout, host: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
    """host [P, C] in device row order (P = sp * rows per shard) -> device [1, 1, P / (sp * tp), C]: device (t, s)
    holds rows s * P / sp + t * P / (sp * tp) ... Sent row-major and tilized on device (a host tilize over 32
    devices is slow)."""
    sp, tp = layout.sp, layout.tp
    p, c = host.shape
    rq = p // (sp * tp)
    x = host.reshape(sp, tp, rq, c).permute(1, 0, 2, 3).reshape(tp, 1, sp * rq, c).contiguous()
    t = tensor.from_torch(x.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16), device=layout.mesh_device,
                          dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=rs_axes(layout))  # fmt: skip
    return ttnn.to_layout(t, ttnn.TILE_LAYOUT)


def rs_download(layout, t: ttnn.Tensor) -> torch.Tensor:
    """rs_upload's inverse: [P, C] in device row order."""
    sp, tp = layout.sp, layout.tp
    y = tensor.to_torch(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), mesh_axes=rs_axes(layout))  # [tp, 1, sp * rq, C]
    rq, c = y.shape[2] // sp, y.shape[-1]
    return y.reshape(tp, sp, rq, c).permute(1, 0, 2, 3).reshape(sp * tp * rq, c)


def all_to_all(layout, x: ttnn.Tensor, *, in_dim: int, out_dim: int) -> ttnn.Tensor:
    """Over the TP axis: x split in tp chunks along `out_dim`, chunk u to device u, the received chunks concatenated
    along `in_dim` in device order."""
    ccl = layout.ccl_manager
    return ttnn.experimental.all_to_all_async_generic(
        x, in_dim=in_dim, out_dim=out_dim, num_links=ccl.num_links, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        topology=ccl.topology, cluster_axis=layout.tp_axis,
    )  # fmt: skip


# ---------------------------------------------------------------- full weights from the TP shards


def _gather(layout, w: ttnn.Tensor, dim: int) -> ttnn.Tensor:
    """A TP-sharded 2D weight [K, N] -> its TP ranks' copies concatenated along `dim` (2 or 3 of [1, 1, K, N]), on
    every device."""
    w4 = ttnn.reshape(w, [1, 1, w.shape[-2], w.shape[-1]])
    return layout.ccl_manager.all_gather(w4, dim=dim, mesh_axis=layout.tp_axis, use_hyperparams=False)


def _col_full(layout, w: ttnn.Tensor, m: int, segs: list[int]) -> ttnn.Tensor:
    """Col-parallel shards [in, M * local_out] (local_out = segments side by side) -> [1, 1, in, M * out] with each
    segment's TP parts concatenated in rank order (exact copies, on device)."""
    g = _gather(layout, w, 3)  # [1, 1, in, tp * M * local_out]
    k, local = g.shape[2], sum(segs)
    offs = [sum(segs[:i]) for i in range(len(segs))]
    pieces = []
    for mi in range(m):
        for i in range(len(segs)):
            for t in range(layout.tp):
                c0 = (t * m + mi) * local + offs[i]
                pieces.append(ttnn.slice(g, [0, 0, 0, c0], [1, 1, k, c0 + segs[i]]))
    out = ttnn.concat(pieces, dim=3)
    for p in pieces + [g]:
        ttnn.deallocate(p)
    return out


def _kcat(w: ttnn.Tensor, m: int) -> ttnn.Tensor:
    """[1, 1, K, M * N] (modality blocks side by side) -> [1, 1, M * K, N] (stacked), on device."""
    k, n = w.shape[2], w.shape[3] // m
    blocks = [ttnn.slice(w, [0, 0, 0, i * n], [1, 1, k, (i + 1) * n]) for i in range(m)]
    out = ttnn.concat(blocks, dim=2)
    for b in blocks + [w]:
        ttnn.deallocate(b)
    return out


def interleave_pairs(w: ttnn.Tensor) -> ttnn.Tensor:
    """[1, 1, K, 2n] (gate | up) -> [1, 1, K, 2n] with gate tile p at column tile 2p and up tile p at 2p + 1, the
    fused swiglu's layout (exact copies, on device)."""
    k, n2 = w.shape[2], w.shape[3]
    nt = n2 // (2 * TILE)
    # bfloat8_b: whole tiles move, so each tile's shared exponents stay as they are (exact round trip)
    w16 = w if w.dtype == ttnn.bfloat16 else ttnn.typecast(w, ttnn.bfloat16)
    rm = ttnn.to_layout(w16, ttnn.ROW_MAJOR_LAYOUT)
    p = ttnn.permute(ttnn.reshape(rm, [k, 2, nt, TILE]), (0, 2, 1, 3))
    out = ttnn.to_layout(ttnn.reshape(p, [1, 1, k, n2]), ttnn.TILE_LAYOUT)
    for t in (rm, p) + ((w16,) if w16 is not w else ()):
        ttnn.deallocate(t)
    if w.dtype != ttnn.bfloat16:
        o8 = ttnn.typecast(out, w.dtype)
        ttnn.deallocate(out)
        out = o8
    return out


class RowWeights:
    """One RefinerLayer's weights for the row-split layout, replicated bf16 / bf8 [1, 1, K, N] made on device from
    the TP shards. Multi-modality layers: K-concatenated [M * K, N] (see `linear`) plus the video block [K, N].
    The gate linear keeps only its real columns: [K, 32], column h = head h."""

    def __init__(self, layer):
        att, mlp = layer.attention, layer.mlp
        lay = att.layout
        m = self.m = att.num_modality
        hq, hkv = att.hq, att.hkv
        self.heads, self.kv_heads = hq * lay.tp, hkv * lay.tp
        self.compute = att.linear_qkv.compute
        self.qkv = _col_full(lay, att.linear_qkv.weight.data, m, [hq * HEAD_DIM, hkv * HEAD_DIM, hkv * HEAD_DIM])
        gl = att.linear_g.local_out  # hq real gate columns per rank, then zero padding
        g = _col_full(lay, att.linear_g.weight.data, m, [gl])
        self.proj = _gather(lay, att.linear_proj.weight.data, 2)
        half = mlp.up_gate_proj.local_out // 2
        self.up_gate = _col_full(lay, mlp.up_gate_proj.weight.data, m, [half, half])
        self.down = _gather(lay, mlp.down_proj.weight.data, 2)
        if m > 1:
            g = _kcat(g, m)
            for name in ("qkv", "proj", "up_gate", "down"):
                setattr(self, name, _kcat(getattr(self, name), m))
        # the gate's real columns by an exact 0/1 selection matmul: column t * gl + j -> head t * hq + j
        assert self.heads <= TILE, self.heads
        sel = torch.zeros(lay.tp * gl, TILE)
        for t in range(lay.tp):
            for j in range(hq):
                sel[t * gl + j, t * hq + j] = 1.0
        s = lay.replicated(sel.view(1, 1, *sel.shape), dtype=ttnn.bfloat16)
        self.g = ttnn.matmul(g, s, dtype=ttnn.bfloat16, compute_kernel_config=att.compute)
        ttnn.deallocate(s)
        ttnn.deallocate(g)
        if m == 1:
            il = interleave_pairs(self.up_gate)
            ttnn.deallocate(self.up_gate)
            self.up_gate = il
        self.video = {}  # multi-modality: weight -> its video modality's block
        if m > 1:
            for name in ("qkv", "g", "proj", "up_gate", "down"):
                w = getattr(self, name)
                self.video[name] = ttnn.slice(w, [0, 0, 0, 0], [1, 1, w.shape[2] // m, w.shape[3]])

    def deallocate(self) -> None:
        for t in [self.qkv, self.g, self.proj, self.up_gate, self.down, *self.video.values()]:
            ttnn.deallocate(t)


def linear(rw: RowWeights, name: str, x: ttnn.Tensor, masks, text_rows: list[tuple[int, int]]) -> ttnn.Tensor:
    """x @ weight `name`, bf16 out. Multi-modality layers: x @ W_video on every row, and on the local row ranges
    `text_rows` (every non-video row of every device) one matmul over the K-concatenated masked input
    [m_0 x | m_1 x | m_2 x] and the stacked weights (each row's sum holds only its modality's products, the others
    exact zeros)."""
    w = getattr(rw, name)
    if rw.m == 1:
        return _matmul(x, w, rw.compute)
    from .eltwise_kernel import mask_kcat

    mk = list(masks)[: rw.m]
    y = _matmul(x, rw.video[name], rw.compute)
    r, n = x.shape[2], w.shape[-1]
    pieces, prev = [], 0
    for a, b in text_rows:
        xs = ttnn.slice(x, [0, 0, a, 0], [1, 1, b, x.shape[-1]])
        ms = [ttnn.slice(m, [0, 0, a, 0], [1, 1, b, m.shape[-1]]) for m in mk]
        xc = mask_kcat(xs, ms)
        ys = _matmul(xc, w, rw.compute)
        for t in [xs, xc] + ms:
            ttnn.deallocate(t)
        if a > prev:
            pieces.append(ttnn.slice(y, [0, 0, prev, 0], [1, 1, a, n]))
        pieces.append(ys)
        prev = b
    if prev < r:
        pieces.append(ttnn.slice(y, [0, 0, prev, 0], [1, 1, r, n]))
    out = ttnn.concat(pieces, dim=2)
    for t in pieces + [y]:
        ttnn.deallocate(t)
    return out


def up_gate_swiglu(rw: RowWeights, x: ttnn.Tensor) -> ttnn.Tensor:
    """swiglu7(x @ W_up_gate) as one minimal_matmul with the clamped (gpt-oss) SwiGLU fused, single-modality layers:
    the [R, 2 * 11008] product is never written."""
    return ttnn.experimental.minimal_matmul(
        input_tensor=x, weight_tensor=rw.up_gate, config=_mm_config(_SWIGLU_BLOCKING), compute_kernel_config=rw.compute,
        dtype=ttnn.bfloat16, fuse_swiglu=True, swiglu_oai=True,
    )  # fmt: skip
