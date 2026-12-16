# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Row-split tensors and weights of the MAGI-2 refiner.

Every sequence-parallel shard's rows are split over the tensor-parallel devices too (device t of a shard holds its
rows t * R / tp ...), so the norms, residual adds, swiglu and all linears run on a device's own rows with the full
weights (replicated, all-gathered on device when the layer runs: RowWeightBuffers) and no all-reduce. Only attention
needs heads over TP: q / k / v go row-split -> head-split by one all-to-all each over the TP axis (rows concatenated
in device order: the shard's row order), the attention output back by one all-to-all.
"""

from __future__ import annotations

import torch

import ttnn

from ....utils import tensor
from .eltwise_kernel import mask_kcat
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


def _build(layer, sel: ttnn.Tensor):
    """`layer`'s row-split weights (see RowWeights) one at a time as (name, tensor), made on device from its TP
    shards; `sel` is the gate's column selection."""
    att, mlp = layer.attention, layer.mlp
    lay, m = att.layout, att.num_modality

    def kcat(w: ttnn.Tensor) -> ttnn.Tensor:
        return _kcat(w, m) if m > 1 else w

    yield "qkv", kcat(_col_full(lay, att.linear_qkv.weight.data, m, [att.hq * HEAD_DIM, att.hkv * HEAD_DIM,
                                                                     att.hkv * HEAD_DIM]))  # fmt: skip
    g = kcat(_col_full(lay, att.linear_g.weight.data, m, [att.linear_g.local_out]))
    yield "g", ttnn.matmul(g, sel, dtype=ttnn.bfloat16, compute_kernel_config=att.compute)
    ttnn.deallocate(g)
    yield "proj", kcat(_gather(lay, att.linear_proj.weight.data, 2))
    half = mlp.up_gate_proj.local_out // 2
    up_gate = _col_full(lay, mlp.up_gate_proj.weight.data, m, [half, half])
    if m == 1:
        il = interleave_pairs(up_gate)
        ttnn.deallocate(up_gate)
        up_gate = il
    yield "up_gate", kcat(up_gate)
    yield "down", kcat(_gather(lay, mlp.down_proj.weight.data, 2))


class RowWeights:
    """The row-split weights of one RefinerLayer kind (single- or multi-modality), replicated bf16 / bf8 [1, 1, K, N]
    in one preallocated set. Each weight is all-gathered over TP from the bound layer's K-split shards (see
    RowWeightBuffers) right before the layer's first matmul with it. The gather writes into the TP peers' sets
    without waiting for them; a peer's last read of that weight (an earlier layer's) came before an all-to-all this
    device has since completed, so no peer still reads it. Multi-modality layers: K-concatenated [M * K, N] (see
    `linear`) plus the video block [K, N]. The gate linear keeps only its real columns: [K, 32], column h = head h."""

    def __init__(self, layer, shards: dict[str, ttnn.Tensor]):
        att = layer.attention
        lay = self.layout = att.layout
        self.m = att.num_modality
        self.heads, self.kv_heads = att.hq * lay.tp, att.hkv * lay.tp
        self.full = {}
        for name, s in shards.items():
            shape = [1, 1, s.shape[2] * lay.tp, s.shape[3]]
            self.full[name] = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), s.dtype, ttnn.TILE_LAYOUT,
                                                             lay.mesh_device, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        self.video = {}  # multi-modality: weight -> its video modality's block
        if self.m > 1:
            for name, w in self.full.items():
                shape = [1, 1, w.shape[2] // self.m, w.shape[3]]
                self.video[name] = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), w.dtype, ttnn.TILE_LAYOUT,
                                                                  lay.mesh_device, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        self.shards, self.loaded = None, set()

    def bind(self, layer, shards: dict[str, ttnn.Tensor]) -> None:
        if shards is not self.shards:
            self.shards, self.loaded = shards, set()
        self.compute = layer.attention.linear_qkv.compute

    def weight(self, name: str) -> ttnn.Tensor:
        """The bound layer's weight `name` (and its video block), gathered on first use."""
        w = self.full[name]
        if name not in self.loaded:
            lay, shard = self.layout, self.shards[name]
            ccl = lay.ccl_manager
            ttnn.experimental.all_gather_async(
                shard, persistent_output_buffer=w, dim=2,
                multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(lay.tp_axis), num_links=ccl.num_links,
                topology=ccl.topology, cluster_axis=lay.tp_axis, **ccl.get_ag_hyperparams(shard.shape),
            )  # fmt: skip
            if self.m > 1:
                v = self.video[name]
                ttnn.slice(w, [0, 0, 0, 0], list(v.shape), output_tensor=v)
            self.loaded.add(name)
        return w


class RowWeightBuffers:
    """The refiner layers' row-split weights without a full copy per layer. `prepare` makes every layer's weights
    once in the row-split layout and keeps on each device only its 1 / tp of the rows (device t of the TP axis: rows
    t * K / tp ...), freeing the layer's TP shards; a layer about to run gets one RowWeights set per layer kind, into
    which a plain all-gather of each K-split shard puts the finished weight. The gathers share the compute cores with
    the layers, so they run in turn."""

    def __init__(self):
        self.shards = {}  # layer -> {name: K-split shard}
        self.sets: dict[int, RowWeights] = {}

    def prepare(self, layers) -> None:
        todo = [layer for layer in layers if layer not in self.shards]
        if not todo:
            return
        att = todo[0].attention
        lay, hq, gl = att.layout, att.hq, att.linear_g.local_out  # hq real gate columns per rank, then zero padding
        # the gate's real columns by an exact 0/1 selection matmul: column t * gl + j -> head t * hq + j
        assert hq * lay.tp <= TILE, hq * lay.tp
        sel = torch.zeros(lay.tp * gl, TILE)
        for t in range(lay.tp):
            for j in range(hq):
                sel[t * gl + j, t * hq + j] = 1.0
        sel = lay.replicated(sel.view(1, 1, *sel.shape), dtype=ttnn.bfloat16)
        for layer in todo:
            shards = self.shards[layer] = {}
            for name, w in _build(layer, sel):
                shards[name] = ttnn.mesh_partition(w, 2, cluster_axis=lay.tp_axis)
                ttnn.deallocate(w)
            a, p = layer.attention, layer.mlp
            for lin in (a.linear_qkv, a.linear_g, a.linear_proj, p.up_gate_proj, p.down_proj):
                ttnn.deallocate(lin.weight.data)
            m = a.num_modality
            if m not in self.sets:
                self.sets[m] = RowWeights(layer, shards)
        ttnn.deallocate(sel)

    def load(self, layer) -> RowWeights:
        self.prepare([layer])
        rw = self.sets[layer.attention.num_modality]
        rw.bind(layer, self.shards[layer])
        return rw


def linear(rw: RowWeights, name: str, x: ttnn.Tensor, masks, text_rows: list[tuple[int, int]]) -> ttnn.Tensor:
    """x @ weight `name`, bf16 out. Multi-modality layers: x @ W_video on every row, and on the local row ranges
    `text_rows` (every non-video row of every device) one matmul over the K-concatenated masked input
    [m_0 x | m_1 x | m_2 x] and the stacked weights (each row's sum holds only its modality's products, the others
    exact zeros)."""
    w = rw.weight(name)
    if rw.m == 1:
        return _matmul(x, w, rw.compute)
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
        input_tensor=x, weight_tensor=rw.weight("up_gate"), config=_mm_config(_SWIGLU_BLOCKING),
        compute_kernel_config=rw.compute,
        dtype=ttnn.bfloat16, swiglu_mode=ttnn.experimental.SwigluMode.Oai,
    )  # fmt: skip
