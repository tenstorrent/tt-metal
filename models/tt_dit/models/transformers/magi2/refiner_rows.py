# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner, row-split layout (stage 4, a45; `RF["rows"]`, MAGI2_RF_ROWS=1).

The TP layout (transformer_magi2_refiner) keeps every sequence-parallel shard's 65,536 rows on all 4 tensor-parallel
devices: the fp32 residual, the norms, residual adds and every elementwise op run 4x redundantly, and the two
row-parallel linears per layer end in an all-reduce of [65,536, 4096] bf16 (1.6 GB of fabric traffic per layer and
device).

Here the shard's rows are split over the TP devices too (16,384 rows each, device t holding rows t * 16,384 ... of
its shard): the norms, residual adds, swiglu and all linears run on a device's own rows with the full weights
(replicated, rebuilt once from the TP shards), no all-reduce. Only attention needs heads over TP: q / k / v go
row-split -> head-split by one all-to-all each over the TP axis (rows concatenated in device order: the shard's row
order), the attention output back by one all-to-all. FLOPs per device are the same; elementwise bytes / 4; fabric
traffic ~0.35 GB per layer and device instead of 1.6 GB. The math is the TP layout's minus its TP partial sums (the
linears' K sums are no longer split over devices and rounded to bf16 per part before the all-reduce: closer to the
reference).
"""

from __future__ import annotations

import os
import time

import torch

import ttnn

from ....utils import tensor
from .layers_magi2 import matmul_rf, swiglu7_halves, to_bf16, to_f32

HEAD_DIM = 128
TILE_W = 32


# ---------------------------------------------------------------- row-split tensors


def rs_axes(layout) -> list:
    axes = [None, None, None, None]
    axes[0], axes[2] = layout.tp_axis, layout.sp_axis
    return axes


# "rm": host <-> device transfers of the row-split inputs / outputs in row-major layout, tilized / untilized on device
# (the host tilize of [P, C] over 32 devices is slow); data movement only
IO = {"rm": os.environ.get("MAGI2_RF_RMIO", "1") == "1",
      # a51: RowSeq.upload_video / download_video, default on (254737: 11.91 -> 11.54 s per CFG pass, bit-identical)
      "vio": os.environ.get("MAGI2_RF_VIO", "1") == "1"}  # fmt: skip


def rs_upload(layout, host: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
    """host [P, C] in device row order (P = sp * rows per shard) -> device [1, 1, P / (sp * tp), C]: device (t, s)
    holds rows s * P / sp + t * P / (sp * tp) ..."""
    sp, tp = layout.sp, layout.tp
    p, c = host.shape
    rq = p // (sp * tp)
    x = host.reshape(sp, tp, rq, c).permute(1, 0, 2, 3).reshape(tp, 1, sp * rq, c).contiguous()
    if IO["rm"]:
        t = tensor.from_torch(x.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16),
                              device=layout.mesh_device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_axes=rs_axes(layout))  # fmt: skip
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT)
    return tensor.from_torch(x, device=layout.mesh_device, dtype=dtype, mesh_axes=rs_axes(layout))


def rs_download(layout, t: ttnn.Tensor) -> torch.Tensor:
    sp, tp = layout.sp, layout.tp
    if IO["rm"] and t.layout == ttnn.TILE_LAYOUT:
        t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
    y = tensor.to_torch(t, mesh_axes=rs_axes(layout))  # [tp, 1, sp * rq, C]
    rq, c = y.shape[2] // sp, y.shape[-1]
    return y.reshape(tp, sp, rq, c).permute(1, 0, 2, 3).reshape(sp * tp * rq, c)


class RowSeq:
    """Row-split companions of a RefinerSequence (modality masks; text rows per prompt), built on first use."""

    def __init__(self, seq):
        self.seq = seq
        lay = seq.layout
        modality = torch.tensor([0] * seq.n_video + [2] * seq.n_text)
        row_mod = torch.full((seq.rows.padded_len,), -1)
        row_mod[seq.real] = modality[seq.row_token]
        host = [(row_mod == m).float().view(-1, 1) for m in range(3)]
        self.masks = [rs_upload(lay, h, ttnn.float32) for h in host]
        self.text: dict = {}

    def upload(self, x_tokens: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        """[n, C] in refiner token order -> row-split device rows."""
        return rs_upload(self.seq.layout, self.seq.to_rows(x_tokens), dtype)

    def download(self, t: ttnn.Tensor) -> torch.Tensor:
        """row-split device rows -> [n, C] in refiner token order."""
        seq = self.seq
        flat = rs_download(seq.layout, t).float()
        out = torch.zeros(seq.n, flat.shape[-1])
        out[seq.row_token] = flat[seq.real_rows]
        return out

    # a51 "vio": the video tokens' host <-> device path with one precomputed gather each way (raster video token <->
    # position in the [tp, sp * rq] host order of the row-split tensor): the same values as upload / download plus
    # the video_order reorders, without the intermediate [n, C] / [P, C] copies and the host permute.
    def _vio_maps(self):
        if getattr(self, "_vio", None) is None:
            seq = self.seq
            lay = seq.layout
            sp, tp, p = lay.sp, lay.tp, seq.rows.padded_len
            rq = p // (sp * tp)
            row = torch.arange(p)
            s, rem = row // (tp * rq), row % (tp * rq)
            t, q = rem // rq, rem % rq
            host_pos = t * (sp * rq) + s * rq + q  # row r -> its index in the [tp, sp * rq] host order
            is_vid = seq.row_token < seq.n_video
            rows_v = seq.real_rows[is_vid]  # device rows holding video tokens
            tok_v = seq.row_token[is_vid]  # their refiner token index
            raster = seq.video_order[tok_v]  # their raster video index
            pos = host_pos[rows_v]
            dl = torch.empty(seq.n_video, dtype=torch.int64)
            dl[raster] = pos
            self._vio = (pos, raster, dl, p)
        return self._vio

    def upload_video(self, video_tokens: torch.Tensor, channels: int) -> ttnn.Tensor:
        """video_tokens [n_video, c <= channels] raster order -> row-split fp32 device rows [.., channels]."""
        pos, raster, _, p = self._vio_maps()
        lay = self.seq.layout
        host = torch.zeros(p, channels, dtype=torch.float32)
        host[pos, : video_tokens.shape[-1]] = video_tokens.float()[raster]
        x = host.view(lay.tp, 1, p // lay.tp, channels)
        if IO["rm"]:
            t = tensor.from_torch(x, device=lay.mesh_device, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                  mesh_axes=rs_axes(lay))  # fmt: skip
            return ttnn.to_layout(t, ttnn.TILE_LAYOUT)
        return tensor.from_torch(x, device=lay.mesh_device, dtype=ttnn.float32, mesh_axes=rs_axes(lay))

    def download_video(self, t: ttnn.Tensor, c: int) -> torch.Tensor:
        """row-split device rows -> [n_video, c] fp32 in raster order."""
        _, _, dl, p = self._vio_maps()
        lay = self.seq.layout
        if IO["rm"] and t.layout == ttnn.TILE_LAYOUT:
            t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
        y = tensor.to_torch(t, mesh_axes=rs_axes(lay))  # [tp, 1, sp * rq, C]
        return y.reshape(p, y.shape[-1])[dl, :c].float()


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
    every device (an all-gather over the TP axis: data movement)."""
    w4 = ttnn.reshape(w, [1, 1, w.shape[-2], w.shape[-1]])
    return layout.ccl_manager.all_gather(w4, dim=dim, mesh_axis=layout.tp_axis, use_hyperparams=False)


def _col_full(layout, w: ttnn.Tensor, m: int, seg_local: list[int], seg_keep: list[int],
              rank_major: bool = False) -> ttnn.Tensor:  # fmt: skip
    """Col-parallel shards [in, M * local_out] (local_out = segments side by side, each zero-padded) -> [1, 1, in,
    M * out] with each segment's TP parts concatenated in rank order (keeping seg_keep columns of each local
    segment), on device (all-gather, slices, concat: exact copies). `rank_major` (a51): rank t's segments side by side,
    then rank t + 1's (the TP shards' own column order)."""
    g = _gather(layout, w, 3)  # [1, 1, in, tp * M * local_out]
    k, local = g.shape[2], sum(seg_local)
    pieces = []
    for mi in range(m):
        offs = [sum(seg_local[:i]) for i in range(len(seg_local))]
        order = ([(t, i) for t in range(layout.tp) for i in range(len(seg_local))] if rank_major
                 else [(t, i) for i in range(len(seg_local)) for t in range(layout.tp)])  # fmt: skip
        for t, i in order:
            c0 = (t * m + mi) * local + offs[i]
            pieces.append(ttnn.slice(g, [0, 0, 0, c0], [1, 1, k, c0 + seg_keep[i]]))
    out = ttnn.concat(pieces, dim=3)
    for p in pieces:
        ttnn.deallocate(p)
    ttnn.deallocate(g)
    return out


class RowWeights:
    """One RefinerLayer's weights for the row-split layout: replicated bf16 [1, 1, K, N] made on device from the TP
    shards (fp32 norms reused as they are)."""

    def __init__(self, layer, qkv_rank_major: bool = False):
        att, mlp = layer.attention, layer.mlp
        lay = att.layout
        self.m = att.num_modality
        hq, hkv = att.hq, att.hkv
        q_l, kv_l = hq * HEAD_DIM, hkv * HEAD_DIM
        # a51 "qkva2a": qkv columns in TP-rank order ([q_t | k_t | v_t] per rank t) so one all-to-all hands each
        # device its heads' q / k / v
        self.qkv_rank_major = qkv_rank_major
        self.qkv = _col_full(lay, att.linear_qkv.weight.data, self.m, [q_l, kv_l, kv_l], [q_l, kv_l, kv_l],
                             rank_major=qkv_rank_major)  # fmt: skip
        gl = att.linear_g.local_out  # 32: hq real gate columns per rank, zero padding after (kept: tile-aligned)
        self.g = _col_full(lay, att.linear_g.weight.data, self.m, [gl], [gl])
        self.proj = _gather(lay, att.linear_proj.weight.data, 2)
        half = mlp.up_gate_proj.local_out // 2
        self.up_gate = _col_full(lay, mlp.up_gate_proj.weight.data, self.m, [half, half], [half, half])
        self.down = _gather(lay, mlp.down_proj.weight.data, 2)
        self.heads = hq * lay.tp
        self.kv_heads = hkv * lay.tp
        # gate columns t * gl + j (j < hq) -> head t * hq + j's 128 columns; zero rows for the padding columns
        e = torch.zeros(lay.tp * gl, self.heads * HEAD_DIM)
        for t in range(lay.tp):
            for j in range(hq):
                h = t * hq + j
                e[t * gl + j, h * HEAD_DIM : (h + 1) * HEAD_DIM] = 1.0
        self.expand = lay.replicated(e.view(1, 1, lay.tp * gl, self.heads * HEAD_DIM), dtype=ttnn.bfloat16)
        self.compute = att.linear_qkv.compute  # the linears' (low precision: its fidelity)
        self.gate_compute = att.compute  # HiFi4 (the 0/1 expand of the gate)
        self._gl, self._hq = gl, hq
        self.g32 = None
        if self.m > 1:  # K-concatenated layout [M * K, N] (see _linear)
            for name in ("qkv", "g", "proj", "up_gate", "down"):
                setattr(self, name, _kcat(getattr(self, name), self.m))

    def compact_gate(self, lay) -> None:
        """a66 "gexp": the gate weight's real columns only, [.., 32] with column h = head h (= TP rank t's column
        t * gl + j for h = t * hq + j), made on device by an exact 0/1 selection matmul (HiFi4, fp32 accumulate: every
        output is one weight times 1 plus zeros); expand32 [32, C] is the matching 0/1 head broadcast (the reference
        path's gate matmul). The gate linear then writes [R, 32] instead of [R, tp * gl] and the gate multiply reads
        it directly (a36 gate_mul_g), instead of the [R, C] fp32 expand product."""
        sel = torch.zeros(lay.tp * self._gl, TILE_W)
        exp = torch.zeros(TILE_W, self.heads * HEAD_DIM)
        for t in range(lay.tp):
            for j in range(self._hq):
                h = t * self._hq + j
                sel[t * self._gl + j, h] = 1.0
                exp[h, h * HEAD_DIM : (h + 1) * HEAD_DIM] = 1.0
        assert self.heads <= TILE_W, self.heads
        s = lay.replicated(sel.view(1, 1, *sel.shape), dtype=ttnn.bfloat16)
        self.g32 = ttnn.matmul(self.g, s, dtype=ttnn.bfloat16, compute_kernel_config=self.gate_compute)
        ttnn.deallocate(s)
        self.expand32 = lay.replicated(exp.view(1, 1, *exp.shape), dtype=ttnn.bfloat16)


def _kcat(w: ttnn.Tensor, m: int) -> ttnn.Tensor:
    """[1, 1, K, M * N] (modality blocks side by side) -> [1, 1, M * K, N] (stacked), on device."""
    k, n = w.shape[2], w.shape[3] // m
    blocks = [ttnn.slice(w, [0, 0, 0, i * n], [1, 1, k, (i + 1) * n]) for i in range(m)]
    out = ttnn.concat(blocks, dim=2)
    for b in blocks + [w]:
        ttnn.deallocate(b)
    return out


# a51 "mmbig" (MAGI2_RF_MMBIG=1): the refiner's row-split linear shapes (16,384 rows per device at 10 s) in a46's
# MM_BIG table as minimal_matmul on 12x10 with the blockings of the sweep test_refiner_mm_sweep (254689, TDP off,
# outputs equal to the current path): qkv 8.81 -> 7.63 ms, proj 7.43 -> 4.91, up_gate 38.77 -> 32.68, down 22.47 ->
# 15.48. Same fidelity and fp32 accumulation, K blocking may differ. (K tiles, N tiles) -> (M, K, N block, subblock
# h, w), with the multi-modality layers' K-concat forms.
_B16 = (16, 8, 4, 4, 1)
_B8 = (8, 8, 8, 2, 2)
_MMBIG_SHAPES = {(128, 192): _B16, (128, 128): _B16, (128, 688): _B8, (344, 128): _B16,
                 (384, 192): _B16, (384, 128): _B16, (384, 688): _B8, (1032, 128): _B16}  # fmt: skip


def set_mm_big(on: bool) -> None:
    from . import layers_magi2 as lm

    for (k, n), blk in _MMBIG_SHAPES.items():
        for w in ("DataType.BFLOAT16", "DataType.BFLOAT8_B"):
            key = (k, n, "DataType.BFLOAT16", w, "DataType.BFLOAT16")
            if on:
                lm.MM_BIG_CFG[key] = ("mm", 12, 10, *blk)
            else:
                lm.MM_BIG_CFG.pop(key, None)


# default on with MAGI2_REFINER_FAST (254686: CFG pass 12.80 -> 11.95 s on a functional node, velocity PCC 0.99999)
if os.environ.get("MAGI2_RF_MMBIG", os.environ.get("MAGI2_REFINER_FAST", "1")) == "1":
    set_mm_big(True)


# a73 "mmfill": mmsplit's text-row products written into x @ W_video in place (one paged_fill_cache over the
# [R / B, 1, B, N] view, page table = the text blocks), instead of slicing the video product around them and
# concatenating (two slices + a concat of the whole [R, N] output: ~10 ms per multi-modality layer at full size).
# Same values (self-checked bitwise against the concat path once per shape). MAGI2_RF_MMFILL=1, opt-in until measured.
MMFILL = {"on": os.environ.get("MAGI2_RF_MMFILL", "0") == "1"}
_FILL_PT: dict = {}


def a36k_ok(name: str) -> bool:
    from . import a36_kernels as a36k

    return a36k.A36.get(name, True)


def _linear_fill(rw, x, w, w0, masks, mk, minimal, text_rows):
    from . import a36_kernels as a36k
    from .eltwise_kernel import mask_kcat

    bsz = text_rows[0][1] - text_rows[0][0]
    if any(b - a != bsz or a % bsz for a, b in text_rows) or x.shape[2] % bsz:
        return None
    r, n = x.shape[2], w.shape[-1]
    dev = x.device()
    blocks = tuple(a // bsz for a, _ in text_rows)
    pk = (id(dev), blocks)
    if pk not in _FILL_PT:
        pt = torch.tensor([list(blocks)], dtype=torch.int32)
        _FILL_PT[pk] = ttnn.from_torch(pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(dev))  # fmt: skip
    pt = _FILL_PT[pk]

    def text_product():
        parts = []
        for a, b in text_rows:
            xs = ttnn.slice(x, [0, 0, a, 0], [1, 1, b, x.shape[-1]])
            ms = [ttnn.slice(m, [0, 0, a, 0], [1, 1, b, m.shape[-1]]) for m in mk]
            xc = mask_kcat(xs, ms)
            parts.append(matmul_rf(xc, w, compute=rw.compute, dtype=ttnn.bfloat16, minimal=minimal))
            for t in [xs, xc] + ms:
                ttnn.deallocate(t)
        ys = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        if len(parts) > 1:
            for t in parts:
                ttnn.deallocate(t)
        return ys

    def fast():
        y = matmul_rf(x, w0, compute=rw.compute, dtype=ttnn.bfloat16, minimal=minimal)
        ys = text_product()
        ttnn.experimental.paged_fill_cache(ttnn.view(y, ttnn.Shape([r // bsz, 1, bsz, n])),
                                           ttnn.view(ys, ttnn.Shape([1, 1, len(blocks) * bsz, n])), pt, batch_idx=0)  # fmt: skip
        ttnn.deallocate(ys)
        return y

    def ref():
        MMFILL["on"] = False
        try:
            return _linear(rw, x, w, masks, minimal=minimal, text_rows=text_rows)
        finally:
            MMFILL["on"] = True

    return a36k.checked("rf_mmfill", (r, x.shape[-1], n), fast, ref)


def _linear(rw: RowWeights, x: ttnn.Tensor, w: ttnn.Tensor, masks, *, minimal: bool, text_rows=None) -> ttnn.Tensor:
    """x @ w, bf16 out. Several modalities: one matmul over the K-concatenated masked input [m_0 x | m_1 x | m_2 x]
    and the stacked weights (MagiLinear's KCAT: each row's sum holds only its modality's products, the others exact
    zeros; rounded once), no fp32 [R, M * N] intermediate (the per-modality select needed ~10 GB at 16k rows).
    `text_rows` (a51 mmsplit): local row ranges holding every non-video row of every device: x @ W_video on all rows,
    the K-concatenated product on those ranges only."""
    if rw.m == 1:
        return matmul_rf(x, w, compute=rw.compute, dtype=ttnn.bfloat16, minimal=minimal)
    from .eltwise_kernel import mask_kcat

    mk = list(masks)[: rw.m]
    if text_rows:
        w0s = rw.__dict__.setdefault("_w0", {})
        if id(w) not in w0s:
            k = x.shape[-1]
            w0s[id(w)] = ttnn.slice(w, [0, 0, 0, 0], [1, 1, k, w.shape[-1]])  # the video modality's block
        if MMFILL["on"] and a36k_ok("rf_mmfill"):
            got = _linear_fill(rw, x, w, w0s[id(w)], masks, mk, minimal, text_rows)
            if got is not None:
                return got
        y = matmul_rf(x, w0s[id(w)], compute=rw.compute, dtype=ttnn.bfloat16, minimal=minimal)
        r, n = x.shape[2], w.shape[-1]
        pieces, prev = [], 0
        for a, b in text_rows:
            xs = ttnn.slice(x, [0, 0, a, 0], [1, 1, b, x.shape[-1]])
            ms = [ttnn.slice(m, [0, 0, a, 0], [1, 1, b, m.shape[-1]]) for m in mk]
            xc = mask_kcat(xs, ms)
            ys = matmul_rf(xc, w, compute=rw.compute, dtype=ttnn.bfloat16, minimal=minimal)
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
    xc = mask_kcat(x, mk)
    y = matmul_rf(xc, w, compute=rw.compute, dtype=ttnn.bfloat16, minimal=minimal)
    ttnn.deallocate(xc)
    return y


# a66 "swfuse": the MLP's up/gate linear and swiglu7 as one minimal_matmul (fuse_swiglu with the swiglu7 variant,
# selected by fused_activation HARDTANH): the weight's gate / up column tiles interleaved in pairs; the SFPU applies
# swiglu7 to each pair in the last K block on the pack thread (gate / up rounded to bf16 first, as the linear's bf16
# output), so the [R, 2 * 11008] bf16 product is never written nor read back. Single-modality layers. Checked against
# the two-op path on its first call (max diff <= 1 bf16 ulp of the largest value, PCC >= 0.99999); off for good on a
# mismatch.
SWFUSE = {"ok": True}


def _interleave_pairs(w: ttnn.Tensor) -> ttnn.Tensor:
    """[1, 1, K, 2n] (gate | up) -> [1, 1, K, 2n] with gate tile p at column tile 2p and up tile p at 2p + 1 (exact
    copies, on device)."""
    k, n2 = w.shape[2], w.shape[3]
    nt = n2 // (2 * TILE_W)
    # bfloat8_b (low precision): whole tiles move, so each tile's shared exponents stay as they are (exact round trip)
    w16 = w if w.dtype == ttnn.bfloat16 else ttnn.typecast(w, ttnn.bfloat16)
    rm_ = ttnn.to_layout(w16, ttnn.ROW_MAJOR_LAYOUT)
    r = ttnn.reshape(rm_, [k, 2, nt, TILE_W])
    p = ttnn.permute(r, (0, 2, 1, 3))
    out = ttnn.to_layout(ttnn.reshape(p, [1, 1, k, n2]), ttnn.TILE_LAYOUT)
    for t in (rm_, p) + ((w16,) if w16 is not w else ()):  # (reshapes are views)
        ttnn.deallocate(t)
    if w.dtype != ttnn.bfloat16:
        o8 = ttnn.typecast(out, w.dtype)
        ttnn.deallocate(out)
        out = o8
    return out


def _up_gate_swiglu(rw: RowWeights, xn: ttnn.Tensor) -> ttnn.Tensor | None:
    from . import a36_kernels as a36k
    from . import layers_magi2 as lm

    if not SWFUSE["ok"]:
        return None
    if getattr(rw, "up_gate_il", None) is None:
        rw.up_gate_il = _interleave_pairs(rw.up_gate)
    wt = rw.up_gate.shape[2] // TILE_W, rw.up_gate.shape[3] // TILE_W
    cfg = lm.MM_BIG_CFG.get((wt[0], wt[1], str(xn.dtype), str(rw.up_gate.dtype), "DataType.BFLOAT16"))
    gx, gy, mb, kb, nb, sh, sw = cfg[1:] if cfg else (12, 10, 8, 8, 8, 2, 2)
    mc = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=sh, subblock_w=sw,
                                  compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))  # fmt: skip

    def fast():
        return ttnn.experimental.minimal_matmul(
            input_tensor=xn, weight_tensor=rw.up_gate_il, config=mc, compute_kernel_config=rw.compute,
            dtype=ttnn.bfloat16, fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.HARDTANH), fuse_swiglu=True,
        )  # fmt: skip

    def ref():
        u = matmul_rf(xn, rw.up_gate, compute=rw.compute, dtype=ttnn.bfloat16)
        s = swiglu7_halves(u)
        ttnn.deallocate(u)
        return s

    key = tuple(xn.padded_shape) + tuple(rw.up_gate.padded_shape)
    got = a36k.checked("rf_swfuse", key, fast, ref, close=True)
    if got is None or not a36k.CHECKED.get(("rf_swfuse", key), True):
        SWFUSE["ok"] = False
    return got


def layer_forward_rows(layer, x: ttnn.Tensor, seq, rseq: RowSeq, rf: dict) -> ttnn.Tensor:
    """RefinerLayer.forward in the row-split layout: x [1, 1, R / tp, 4096] (bf16 for layer 0, else fp32) -> fp32."""
    from . import transformer_magi2_refiner as rm

    att, mlp = layer.attention, layer.mlp
    lay = att.layout
    qkva2a = bool(rf.get("qkva2a"))
    rw = getattr(layer, "_rows_w", None)
    if rw is None or rw.qkv_rank_major != qkva2a:
        layer._rows_w = None
        rw = layer._rows_w = RowWeights(layer, qkv_rank_major=qkva2a)
    mm = bool(rf.get("mm"))
    masks = rseq.masks
    # a51 mmsplit: the local rows of the text blocks (the same on every device), multi-modality layers only
    tl = getattr(seq.rows, "tail_local", None)
    trows = None
    if rf.get("mmsplit") and rw.m > 1 and tl:
        bsz = seq.rows.block
        assert x.shape[2] == seq.rows.bps // lay.tp * bsz, (x.shape, seq.rows.bps, bsz)
        trows = [(b * bsz, (b + 1) * bsz) for b in tl]
    # attention
    xn = rm.norm_bf16(att.pre_norm, x, masks)
    gexp = bool(rf.get("gexp"))
    if gexp and getattr(rw, "g32", None) is None:
        rw.compact_gate(lay)
    g = _linear(rw, xn, rw.g32 if gexp else rw.g, masks, minimal=False, text_rows=trows)
    qkv = _linear(rw, xn, rw.qkv, masks, minimal=mm, text_rows=trows)
    ttnn.deallocate(xn)
    if qkva2a:  # a51: one all-to-all of [R, 6144] (rank-major columns), then this device's heads
        qkv_h = all_to_all(lay, qkv, in_dim=2, out_dim=3)
        ttnn.deallocate(qkv)
        q_h, k_h, v_h = ttnn.experimental.nlp_create_qkv_heads(qkv_h, num_heads=att.hq, num_kv_heads=att.hkv,
                                                               transpose_k_heads=False)  # fmt: skip
        ttnn.deallocate(qkv_h)
    else:
        q_r, k_r, v_r = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=rw.heads, num_kv_heads=rw.kv_heads,
                                                               transpose_k_heads=False)  # fmt: skip
        ttnn.deallocate(qkv)
        q_h, k_h, v_h = (all_to_all(lay, t, in_dim=2, out_dim=1) for t in (q_r, k_r, v_r))
        for t in (q_r, k_r, v_r):
            ttnn.deallocate(t)
    att_out = att.attend_heads(q_h, k_h, v_h, seq.rope, seq.masks, seq.routing, seq.rows.padded_len)
    side_rows = None
    if isinstance(att_out, tuple):  # a63: (attention, merged text rows of this device's heads)
        att_out, side_rows = att_out
    o_r = all_to_all(lay, att_out, in_dim=1, out_dim=2)
    ttnn.deallocate(att_out)
    out = ttnn.experimental.nlp_concat_heads(o_r)
    ttnn.deallocate(o_r)
    if side_rows is not None:
        from .ops_magi2 import side_write

        side_write(out, side_rows, att._side, lay, rows=True)
        ttnn.deallocate(side_rows)
    gated = None
    if gexp:  # a66: gate_mul with the gate broadcast per head in the reader (a52's preview kernel)
        from . import a36_kernels as a36k

        def ref():
            gate = ttnn.matmul(g, rw.expand32, dtype=ttnn.float32, compute_kernel_config=rw.gate_compute)
            res = att.gate_out(out, gate)
            ttnn.deallocate(gate)
            return res

        if a36k.A36.get("gexp", True) and a36k._ok(out, ttnn.bfloat16) and a36k._ok(g, ttnn.bfloat16):
            gated = a36k.checked(
                "rf_gexp", tuple(out.padded_shape), lambda: a36k.gate_mul_g(out, g, HEAD_DIM // 32), ref
            )
        if gated is None:
            gated = ref()
        ttnn.deallocate(g)
        ttnn.deallocate(out)
    else:
        gate = ttnn.matmul(g, rw.expand, dtype=ttnn.float32, compute_kernel_config=rw.gate_compute)
        ttnn.deallocate(g)
        gated = att.gate_out(out, gate)
        ttnn.deallocate(out)
        ttnn.deallocate(gate)
    a = _linear(rw, gated, rw.proj, masks, minimal=mm, text_rows=trows)
    ttnn.deallocate(gated)
    if x.dtype == ttnn.bfloat16:  # layer 0: bf16 + bf16 stays bf16 in torch
        h = to_f32(to_bf16(ttnn.add(to_f32(x), to_f32(a))))
    else:
        h = rm.residual_add(x, a)
    ttnn.deallocate(a)
    # MLP
    xn = rm.norm_bf16(mlp.pre_norm, h, masks)
    s = _up_gate_swiglu(rw, xn) if rf.get("swfuse") and rw.m == 1 else None
    if s is None:
        u = _linear(rw, xn, rw.up_gate, masks, minimal=mm, text_rows=trows)
        s = swiglu7_halves(u)
        ttnn.deallocate(u)
    ttnn.deallocate(xn)
    d = _linear(rw, s, rw.down, masks, minimal=mm, text_rows=trows)
    ttnn.deallocate(s)
    out = rm.residual_add(h, d)
    ttnn.deallocate(d)
    ttnn.deallocate(h)
    return out


def model_forward_rows(model, seq, text_rows: ttnn.Tensor, video_tokens: torch.Tensor, rf: dict) -> torch.Tensor:
    """Magi2RefinerTransformer.forward in the row-split layout (the text rows rebuilt row-split from the prompt
    features prepare_text kept on `seq`)."""
    rseq = getattr(seq, "_rows", None)
    if rseq is None:
        rseq = seq._rows = RowSeq(seq)
    key = id(text_rows)
    if key not in rseq.text:
        feat = seq._text_feat[key]
        xt = torch.zeros(seq.n, model.pre_adapter.channels[2])
        xt[seq.n_video :, : feat.shape[-1]] = feat.float()
        out = model.pre_adapter.text_embedder(rseq.upload(xt), dtype=ttnn.float32)
        rseq.text[key] = ttnn.multiply(out, rseq.masks[2])
    timing = os.environ.get("MAGI2_RF_TIMING") == "1"  # synchronized host timing of the forward's parts (logged)
    marks = []

    def mark(name):
        if timing:
            ttnn.synchronize_device(seq.layout.mesh_device)
            marks.append((name, time.time()))

    mark("start")
    nv = seq.n_video
    if IO["vio"]:
        xd = rseq.upload_video(video_tokens, model.pre_adapter.channels[0])
    else:
        x = torch.zeros(seq.n, model.pre_adapter.channels[0])
        x[:nv, : video_tokens.shape[-1]] = video_tokens.float()[seq.video_order]
        xd = rseq.upload(x)
    mark("upload")
    v = model.pre_adapter.video_embedder(xd, dtype=ttnn.float32)
    h = to_bf16(ttnn.add(ttnn.multiply(v, rseq.masks[0]), rseq.text[key]))
    mark("pre_adapter")
    for layer in model.layers:
        h = layer_forward_rows(layer, h, seq, rseq, rf)
    mark("layers")
    y = model.post_adapter(h, rseq.masks)
    mark("post_adapter")
    if IO["vio"]:
        video = rseq.download_video(y, 48)
        mark("download")
    else:
        out = rseq.download(y)
        mark("download")
        video = torch.empty(nv, 48)
        video[seq.video_order] = out[:nv, :48]
    mark("host_reorder")
    if timing:
        from loguru import logger

        logger.info("REFINER FORWARD TIMING " + ", ".join(
            f"{b[0]} {1000 * (b[1] - a[1]):.0f} ms" for a, b in zip(marks, marks[1:])))  # fmt: skip
    return video
