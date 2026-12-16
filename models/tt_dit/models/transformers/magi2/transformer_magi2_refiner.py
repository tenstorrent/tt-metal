# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner DiT (SandAI-org/MAGI-2-preview @ f68a0f9, `inference/model/magi2_refiner.py`): 30 dense layers of
attention (GQA 32:8, 3D block-window attention on `sparse_ring_sdpa`, output gate) and a swiglu7 MLP, between the
preview's adapters (`transformer_magi2.PreAdapter` / `PostAdapter` with width 4096).

Rows are those of `window_attention_magi2.RefinerWindowLayout`, split over the SP axis; the layers' residual is split
along its 4096 columns over the TP axis (device t: columns t * 1024 ...). The norms take their row statistics summed
over TP; column-parallel linears (qkv, gate, up_gate) gather the normed input's columns under the matmul (fused
all-gather matmul); attention runs on each device's 8 q and 2 kv heads; row-parallel linears (projection, down) give
the residual's columns by the fused matmul + reduce-scatter. The adapters run on rows split over both axes.

Precision follows the reference: attention input and output bf16, q / k norm and RoPE fp32, the MLP's output rounded
to bf16 then added in fp32; the residual is fp32 from layer 0's MLP on (bf16 + fp32 in torch).
"""

from __future__ import annotations

import os

import torch
from loguru import logger

import ttnn

from ....layers.module import Module, ModuleList
from ....utils import tensor
from .eltwise_kernel import mask_kcat, norm_apply, row_sumsq
from .layer_kernels import gate_mul_g, qk_norm_rope, swiglu7
from .layers_magi2 import (
    TILE,
    MagiLinear,
    MeshLayout,
    MultiModalityRMSNorm,
    PartialRope,
    deinterleave_perm,
    fourier_rope_table,
    matmul,
    modality_masks,
    reduce_scatter,
    sdpa_setup,
    text_slots,
    to_bf16,
    to_f32,
)
from .reference_magi2 import RefinerWindowGeometry
from .rf_kernels import add_sumsq
from .transformer_magi2 import Magi2PreviewTransformer, PostAdapter, PreAdapter, _safetensors_weight_map, get_coords
from .window_attention_magi2 import BLOCK, RefinerWindowLayout, refiner_window_attention

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 4096, 128, 32, 8
INTERMEDIATE = int(HIDDEN * 4 * 2 / 3) // 4 * 4  # 10920
MM_LAYERS = (0, 1, 28, 29)
VIDEO, TEXT = 0, 2  # modality ids (no audio tokens in the refiner)
NUM_LAYERS = 30
# configs/magi2_refiner.json attn_config: 8x4x4 window blocks, grid mode, radius 2 on each axis.
BLOCK_SIZES, RADIUS = (8, 4, 4), (2, 2, 2)
K_CHUNK = 256
# Fabric buffers per channel of the all-gather matmuls' muxes (the last core row): 16 keeps their circular buffers
# (6 channels x 16 x 8 KB) below the window attention's L1 semaphores on that row; 24 reaches past them.
AG_MUX_BUFFERS = 16
WORKER_GRID = (11, 10)  # the window attention's cores: all but the CCL column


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


def _cols_axes(layout) -> list:
    return [None, None, layout.sp_axis, layout.tp_axis]


def _tp_sum(layout: MeshLayout, ss: ttnn.Tensor) -> ttnn.Tensor:
    """ss [1, 1, R, 1] fp32 summed over TP (the same order on every device); ss deallocated."""
    g = layout.ccl_manager.all_gather(ss, dim=1, mesh_axis=layout.tp_axis, use_hyperparams=False)
    ttnn.deallocate(ss)
    r = g.shape[2]
    parts = [ttnn.slice(g, [0, t, 0, 0], [1, t + 1, r, 1]) for t in range(layout.tp)]
    out = parts[0]
    for p in parts[1:]:
        acc = ttnn.add(out, p)
        ttnn.deallocate(out)
        ttnn.deallocate(p)
        out = acc
    ttnn.deallocate(g)
    return out


def _norm(norm: MultiModalityRMSNorm, x: ttnn.Tensor, ss: ttnn.Tensor | None, masks, layout) -> ttnn.Tensor:
    """bf16(norm(x, masks)) for x [1, 1, R, 4096 / tp] fp32 or bf16 (this device's columns; MultiModalityRMSNorm.exact's
    arithmetic); `ss`: x's row sums of squares (this device's columns) when the residual add made them (deallocated
    here), else computed."""
    if ss is None:
        ss = row_sumsq(x)
    ss = _tp_sum(layout, ss)

    def make(w):
        nm = norm.num_modality
        wb = w.view(nm, 1, norm.dim).expand(nm, TILE, norm.dim).reshape(1, 1, TILE * nm, norm.dim).contiguous()
        return tensor.from_torch(wb, device=layout.mesh_device, dtype=ttnn.float32,
                                 mesh_axes=[None, None, None, layout.tp_axis])  # fmt: skip

    mk = list(masks)[: norm.num_modality] if norm.num_modality > 1 else None
    out = norm_apply(x, ss, norm._cached("tp_cols", make), mk, dtype=ttnn.bfloat16, inv_dim=1.0 / norm.dim,
                     eps=norm.eps)  # fmt: skip
    ttnn.deallocate(ss)
    return out


def _mm_linear(lin: MagiLinear, x: ttnn.Tensor, masks, text_rows: list[tuple[int, int]]) -> ttnn.Tensor:
    """lin(x) bf16 for a multi-modality linear: x @ W_video on every row; on the row ranges `text_rows` (the text
    blocks' local rows: text on the text shard, video on the others) the video rows keep it, the text rows take
    their text-masked input @ W_text and rows of no modality give zeros (padding rows elsewhere keep x @ W_video)."""
    w = lin.modality_weight(TEXT)
    y = matmul(x, lin.modality_weight(VIDEO), compute=lin.compute, dtype=ttnn.bfloat16)
    r, n = x.shape[2], w.shape[-1]
    pieces, prev = [], 0
    for a, b in text_rows:
        xs = ttnn.slice(x, [0, 0, a, 0], [1, 1, b, x.shape[-1]])
        mv, mt = (ttnn.slice(masks[m], [0, 0, a, 0], [1, 1, b, 1]) for m in (VIDEO, TEXT))
        xt = mask_kcat(xs, [mt])
        yt = matmul(xt, w, compute=lin.compute, dtype=ttnn.bfloat16)
        ys = ttnn.slice(y, [0, 0, a, 0], [1, 1, b, n])
        yv = ttnn.multiply(ys, mv, dtype=ttnn.bfloat16)
        if a > prev:
            pieces.append(ttnn.slice(y, [0, 0, prev, 0], [1, 1, a, n]))
        pieces.append(ttnn.add(yv, yt))  # each row's one nonzero term (exact)
        for t in (xs, mv, mt, xt, yt, ys, yv):
            ttnn.deallocate(t)
        prev = b
    if prev < r:
        pieces.append(ttnn.slice(y, [0, 0, prev, 0], [1, 1, r, n]))
    out = ttnn.concat(pieces, dim=2)
    for t in pieces + [y]:
        ttnn.deallocate(t)
    return out


def _rows(x: ttnn.Tensor, a: int, b: int) -> ttnn.Tensor:
    """Rows a .. b of x [1, 1, R, C]: x itself when that is all of them (`_free_rows`), else a copy."""
    return x if (a, b) == (0, x.shape[2]) else ttnn.slice(x, [0, 0, a, 0], [1, 1, b, x.shape[-1]])


def _free_rows(part: ttnn.Tensor, x: ttnn.Tensor) -> None:
    """Frees `_rows(x, ...)`, unless it is x."""
    if part is not x:
        ttnn.deallocate(part)


def _row_chunks(seq: RefinerSequence, rows: int, num_modality: int):
    """The chunks of a shard's rows the linears run on: all rows at once in single-modality layers; one chunk per TP
    part in multi-modality layers, whose plain all-gather of the input makes a [chunk, 4096] bf16 temporary (128 MB a
    chunk at full size). Yields (start, end, the chunk's modality masks (multi-modality layers), its text row ranges
    from its start)."""
    step = rows if num_modality == 1 else rows // seq.layout.tp
    for a in range(0, rows, step):
        b = a + step
        masks = [_rows(m, a, b) for m in list(seq.head_masks)[:num_modality]] if num_modality > 1 else None
        trows = [(s - a, e - a) for s, e in seq.text_rows if a <= s < b]
        assert all(e <= step for _, e in trows), (a, b, trows)
        yield a, b, masks, trows
        for m in masks or []:
            ttnn.deallocate(m)


def _cat_rows(parts: list[ttnn.Tensor]) -> ttnn.Tensor:
    if len(parts) == 1:
        return parts[0]
    out = ttnn.concat(parts, dim=2)
    for t in parts:
        ttnn.deallocate(t)
    return out


def _col_parallel_input(lay: MeshLayout, xn: ttnn.Tensor, a: int, b: int) -> ttnn.Tensor:
    """Rows a .. b of xn [1, 1, R, 4096 / tp] with all 4096 columns (gathered over TP)."""
    xs = _rows(xn, a, b)
    x = lay.ccl_manager.all_gather(xs, dim=3, mesh_axis=lay.tp_axis, use_hyperparams=True)
    _free_rows(xs, xn)
    return x


def _row_parallel(lin: MagiLinear, x: ttnn.Tensor, masks, text_rows) -> ttnn.Tensor:
    """The residual's columns [1, 1, r, 4096 / tp] bf16 of a row-parallel linear of x [1, 1, r, K / tp] (one row
    chunk; `masks`, `text_rows`: the chunk's, see `_row_chunks`)."""
    lay = lin.layout
    if lin.num_modality == 1:
        return lay.matmul_reduce_scatter(x, lin.weight.data, lin.compute)
    y = _mm_linear(lin, x, masks, text_rows)
    out = reduce_scatter(lay.ccl_manager, y, dim=3, mesh_axis=lay.tp_axis)
    ttnn.deallocate(y)
    return out


class RefinerAttention(Module):
    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.hq, self.hkv = Q_HEADS // layout.tp, KV_HEADS // layout.tp
        dev = layout.mesh_device
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=dev)
        self.linear_qkv = MagiLinear(HIDDEN, (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM, layout=layout, mode="col",
                                     num_modality=num_modality,
                                     segments=[Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM])  # fmt: skip
        self.linear_g = MagiLinear(HIDDEN, Q_HEADS, layout=layout, mode="col", num_modality=num_modality)
        self.linear_proj = MagiLinear(Q_HEADS * HEAD_DIM, HIDDEN, layout=layout, mode="row", num_modality=num_modality)
        self.q_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        self.k_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        self.program_config, self.sdpa_compute, self.ccl_offset = sdpa_setup(
            dev, q_chunk=BLOCK, k_chunk=K_CHUNK, reserve="column", worker=WORKER_GRID
        )
        self.kv8 = False  # K / V in bfloat8_b (low precision)

    def qkv_gate_weight(self) -> ttnn.Tensor:
        """Single-modality layers: this device's qkv and gate columns side by side, [4096, local qkv + 32], for one
        all-gather matmul with two outputs."""
        g = self.linear_g
        return self.linear_qkv.derived_weight("qkv gate", lambda w: ttnn.concat([w, g.weight.data], dim=-1))

    def forward(self, q_h, k_h, v_h, seq: RefinerSequence) -> ttnn.Tensor:
        """q_h [1, hq, R, D], k_h / v_h [1, hkv, R, D] bf16 (raw projections, this device's heads, its shard's rows)
        -> attention [1, hq, R, D] bf16: q / k norm + RoPE, window attention."""
        rope = seq.rope
        if self.num_modality == 1:
            q, k = qk_norm_rope(q_h, k_h, self.q_norm._weight_bcast(), self.k_norm._weight_bcast(), rope.cos,
                                rope.sin_s, eps=self.q_norm.eps, half=rope.half)  # fmt: skip
        else:
            q = rope.apply(self.q_norm.exact(q_h, seq.head_masks))
            k = rope.apply(self.k_norm.exact(k_h, seq.head_masks))
        ttnn.deallocate(q_h)
        ttnn.deallocate(k_h)
        v = v_h
        if self.kv8:
            k8, v8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            k, v = k8, v8
        out = refiner_window_attention(q, k, v, seq.routing, ccl_manager=self.layout.ccl_manager,
                                       sp_axis=self.layout.sp_axis, program_config=self.program_config,
                                       compute_kernel_config=self.sdpa_compute, ccl_core_grid_offset=self.ccl_offset)  # fmt: skip
        for t in (q, k, v):
            ttnn.deallocate(t)
        return out


def swiglu_pairs(w: ttnn.Tensor) -> ttnn.Tensor:
    """[K, 2n] (gate | up) -> [K, 2n] with gate tile p at column tile 2p and up tile p at 2p + 1, the fused SwiGLU's
    layout (exact copies, on device)."""
    k, n2 = w.shape[-2], w.shape[-1]
    nt = n2 // (2 * TILE)
    # bfloat8_b: whole tiles move, so each tile's shared exponents stay as they are (exact round trip)
    w16 = to_bf16(w)
    rm = ttnn.to_layout(w16, ttnn.ROW_MAJOR_LAYOUT)
    p = ttnn.permute(ttnn.reshape(rm, [k, 2, nt, TILE]), (0, 2, 1, 3))
    out = ttnn.to_layout(ttnn.reshape(p, [k, n2]), ttnn.TILE_LAYOUT)
    for t in (rm, p) + ((w16,) if w16 is not w else ()):
        ttnn.deallocate(t)
    if w.dtype != ttnn.bfloat16:
        typed = ttnn.typecast(out, w.dtype)
        ttnn.deallocate(out)
        out = typed
    return out


class RefinerMLP(Module):
    """swiglu7 MLP, intermediate 10920 (2730 per TP shard of the weights, zero-padded to 2752). Single-modality layers
    fuse swiglu7 (GPT-OSS's clamped SwiGLU) into the up_gate all-gather matmul."""

    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=layout.mesh_device)
        self.up_gate_proj = MagiLinear(HIDDEN, 2 * INTERMEDIATE, layout=layout, mode="col", num_modality=num_modality,
                                       segments=[INTERMEDIATE] * 2, out_perm=deinterleave_perm(2 * INTERMEDIATE))  # fmt: skip
        self.down_proj = MagiLinear(INTERMEDIATE, HIDDEN, layout=layout, mode="row", num_modality=num_modality)

    def swiglu_weight(self) -> ttnn.Tensor:
        """This device's up_gate columns as tile pairs (`swiglu_pairs`)."""
        return self.up_gate_proj.derived_weight("swiglu pairs", swiglu_pairs)

    def forward(self, h: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence) -> ttnn.Tensor:
        """h [1, 1, R, 4096 / tp] fp32 (this device's columns) -> bf16, the same columns."""
        lay, lin = self.layout, self.up_gate_proj
        xn = _norm(self.pre_norm, h, ss, seq.head_masks, lay)
        parts = []
        for a, b, masks, trows in _row_chunks(seq, xn.shape[2], self.num_modality):
            if self.num_modality == 1:
                xs = _rows(xn, a, b)
                s = lay.ag_matmul(xs, self.swiglu_weight(), lin.compute, AG_MUX_BUFFERS,
                                  swiglu_mode=ttnn.experimental.SwigluMode.Oai)  # fmt: skip
            else:
                xs = _col_parallel_input(lay, xn, a, b)
                u = _mm_linear(lin, xs, masks, trows)
                s = swiglu7(u)
                ttnn.deallocate(u)
            _free_rows(xs, xn)
            parts.append(_row_parallel(self.down_proj, s, masks, trows))
            ttnn.deallocate(s)
        ttnn.deallocate(xn)
        return _cat_rows(parts)


class RefinerLayer(Module):
    """`TransformerLayer` (no post norms): h += attention(h); h += mlp(h), on the residual's columns."""

    def __init__(self, layout: MeshLayout, layer_idx: int):
        super().__init__()
        nm = 3 if layer_idx in MM_LAYERS else 1
        self.attention = RefinerAttention(layout, num_modality=nm)
        self.mlp = RefinerMLP(layout, num_modality=nm)

    def attention_out(self, x: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence) -> ttnn.Tensor:
        """attention(x) bf16 for x [1, 1, R, 4096 / tp] (this device's columns; `ss`: see `_norm`), the same
        columns."""
        att = self.attention
        lay, lq, lg = att.layout, att.linear_qkv, att.linear_g
        xn = _norm(att.pre_norm, x, ss, seq.head_masks, lay)
        gs, qkvs = [], []
        for a, b, masks, trows in _row_chunks(seq, xn.shape[2], att.num_modality):
            if att.num_modality == 1:
                xs = _rows(xn, a, b)
                qkv, g = lay.ag_matmul(xs, att.qkv_gate_weight(), lq.compute, AG_MUX_BUFFERS,
                                       chunk_sizes=[lq.local_out, lg.local_out])  # fmt: skip
            else:
                xs = _col_parallel_input(lay, xn, a, b)
                qkv, g = _mm_linear(lq, xs, masks, trows), _mm_linear(lg, xs, masks, trows)
            _free_rows(xs, xn)
            qkvs.append(qkv)
            gs.append(g)
        g, qkv = _cat_rows(gs), _cat_rows(qkvs)
        ttnn.deallocate(xn)
        q_h, k_h, v_h = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=att.hq, num_kv_heads=att.hkv,
                                                               transpose_k_heads=False)  # fmt: skip
        ttnn.deallocate(qkv)
        o_h = att(q_h, k_h, v_h, seq)
        out = ttnn.experimental.nlp_concat_heads(o_h)
        ttnn.deallocate(o_h)
        gated = gate_mul_g(out, g, HEAD_DIM // TILE)  # bf16(out * sigmoid(the row's gate of each head))
        ttnn.deallocate(g)
        ttnn.deallocate(out)
        parts = []
        for r0, r1, masks, trows in _row_chunks(seq, gated.shape[2], att.num_modality):
            xs = _rows(gated, r0, r1)
            parts.append(_row_parallel(att.linear_proj, xs, masks, trows))
            _free_rows(xs, gated)
        ttnn.deallocate(gated)
        return _cat_rows(parts)

    def mlp_out(self, h: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence) -> ttnn.Tensor:
        """mlp(h) bf16 for h [1, 1, R, 4096 / tp] fp32, this device's columns (`ss`: see `_norm`)."""
        return self.mlp(h, ss, seq)

    def forward(self, x: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence):
        """x [1, 1, R, 4096 / tp], this device's columns (bf16 for layer 0, else fp32), ss: x's row sums of squares
        over these columns (None for layer 0) -> (fp32 output, its row sums of squares over these columns)."""
        a = self.attention_out(x, ss, seq)
        if x.dtype == ttnn.bfloat16:  # layer 0: bf16 + bf16 stays bf16 in torch
            h, ss = to_f32(to_bf16(ttnn.add(to_f32(x), to_f32(a)))), None
        else:
            h, ss = add_sumsq(x, a)
        ttnn.deallocate(a)
        d = self.mlp_out(h, ss, seq)
        out, ss = add_sumsq(h, d)
        ttnn.deallocate(d)
        ttnn.deallocate(h)
        return out, ss


class RefinerSequence:
    """One refiner sequence as `Magi2RefinerDataProxy.process_input` packs it with the shipped config (patch 1, no
    audio or reference tokens): video tokens reordered into 8x4x4 window blocks, then the text tokens, on the rows of
    a `RefinerWindowLayout`. Holds what only depends on the shape: the modality masks of the adapters' rows (split over
    both axes, `masks`) and of the layers' (a shard's rows on every TP device, `head_masks`), the RoPE tables (`rope`,
    the layers' rows), the attention's block mask, and the row ranges of the text blocks in a shard (`text_rows`, the
    same on every device). The text blocks are those of `text_slots(n_text)` rows, so every prompt of a text bucket
    has the same shapes."""

    def __init__(self, layout: MeshLayout, video_thw: tuple[int, int, int], n_text: int,
                 rope_bands: torch.Tensor | None = None):  # fmt: skip
        self.layout, self.video_thw, self.n_text = layout, tuple(video_thw), n_text
        g = RefinerWindowGeometry(self.video_thw, BLOCK_SIZES, RADIUS, n_text)
        self.geometry = g
        self.rows = RefinerWindowLayout(g, layout.sp, parts=layout.tp, text_blocks=-(-text_slots(n_text) // BLOCK))
        self.n_video, self.n = g.n_video, g.n_tokens
        self.video_order = g.video_order()  # refiner token i (< n_video) -> raster (t, h, w) video index
        tor = self.rows.token_of_row
        real = tor >= 0
        self.real_rows = torch.nonzero(real).squeeze(1)
        self.row_token = tor[real]
        # spatial_rope_interpolation "extra": the reference grid is the video's own; text at t = -n_text ... -1.
        self.coords = torch.cat([
            get_coords(self.video_thw, self.video_thw)[self.video_order],
            get_coords((n_text, 1, 1), (1, 1, 1), offset_thw=(-n_text, 0, 0)),
        ])  # fmt: skip
        self.rope = PartialRope(self.to_rows(fourier_rope_table(self.coords, HEAD_DIM, rope_bands)), HEAD_DIM, layout)
        modality = torch.tensor([0] * self.n_video + [2] * n_text)
        row_modality = torch.full((self.rows.padded_len,), -1)
        row_modality[real] = modality[self.row_token]
        self.head_masks = modality_masks(row_modality, layout, extras=False)
        self.masks = [rs_upload(layout, (row_modality == m).float().view(-1, 1)) for m in range(3)]
        self.routing = self.rows.upload(layout.mesh_device, Q_HEADS // layout.tp, layout.sp_axis)
        part = self.rows.padded_len // (layout.sp * layout.tp)  # a shard's rows per TP part
        self.text_rows = [(p * part + b * BLOCK, p * part + (b + 1) * BLOCK) for p in range(layout.tp)
                          for b in self.rows.tail_local]  # fmt: skip
        self._video_maps = None

    def to_rows(self, x: torch.Tensor) -> torch.Tensor:
        """[n, C] in refiner token order -> [padded_len, C] in device row order (zeros at pad rows)."""
        out = torch.zeros(self.rows.padded_len, x.shape[-1], dtype=torch.float32)
        out[self.real_rows] = x[self.row_token].float()
        return out

    def upload(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        """[n, C] in refiner token order -> the layers' layout: a shard's rows, columns split over TP."""
        host = self.to_rows(x).to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
        t = tensor.from_torch(host.view(1, 1, *host.shape), device=self.layout.mesh_device, dtype=dtype,
                              layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=_cols_axes(self.layout))  # fmt: skip
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

    def download(self, t: ttnn.Tensor) -> torch.Tensor:
        """The layers' layout -> [n, C] in refiner token order."""
        flat = tensor.to_torch(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), mesh_axes=_cols_axes(self.layout))
        flat = flat.reshape(-1, flat.shape[-1]).float()
        out = torch.zeros(self.n, flat.shape[-1])
        out[self.row_token] = flat[self.real_rows]
        return out

    def _maps(self):
        """(host positions, raster video indices) of the video rows in the [tp, sp * rq] host order of a row-split
        tensor, and the inverse gather (raster video index -> host position)."""
        if self._video_maps is None:
            lay = self.layout
            sp, tp, p = lay.sp, lay.tp, self.rows.padded_len
            rq = p // (sp * tp)
            row = torch.arange(p)
            s, rem = row // (tp * rq), row % (tp * rq)
            host_pos = (rem // rq) * (sp * rq) + s * rq + rem % rq
            is_vid = self.row_token < self.n_video
            pos = host_pos[self.real_rows[is_vid]]
            raster = self.video_order[self.row_token[is_vid]]
            inv = torch.empty(self.n_video, dtype=torch.int64)
            inv[raster] = pos
            self._video_maps = (pos, raster, inv)
        return self._video_maps

    def upload_video(self, video_tokens: torch.Tensor, channels: int) -> ttnn.Tensor:
        """video_tokens [n_video, c <= channels] in raster order -> row-split fp32 device rows [.., channels]."""
        pos, raster, _ = self._maps()
        lay, p = self.layout, self.rows.padded_len
        host = torch.zeros(p, channels, dtype=torch.float32)
        host[pos, : video_tokens.shape[-1]] = video_tokens.float()[raster]
        t = tensor.from_torch(host.view(lay.tp, 1, p // lay.tp, channels), device=lay.mesh_device, dtype=ttnn.float32,
                              layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=rs_axes(lay))  # fmt: skip
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

    def download_video(self, t: ttnn.Tensor, c: int) -> torch.Tensor:
        """Row-split device rows -> [n_video, c] fp32 in raster order."""
        _, _, inv = self._maps()
        y = tensor.to_torch(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), mesh_axes=rs_axes(self.layout))
        return y.reshape(self.rows.padded_len, y.shape[-1])[inv, :c].float()


class Magi2RefinerTransformer(Module):
    """`magi2_refiner.Transformer`: PreAdapter (video / audio / text embedders to 4096; no time input), 30 dense
    layers with 3D block-window attention, PostAdapter. One call runs one sequence (CFG cond and uncond are separate
    calls). State dict keys are the checkpoint's (`pre_adapter.*`, `block.layers.N.*`, `post_adapter.*`)."""

    CACHE_MARKER = "magi2_refiner_cache_complete"

    def __init__(self, layout: MeshLayout, *, num_layers: int = NUM_LAYERS):
        super().__init__()
        self.layout = layout
        self.pre_adapter = PreAdapter(layout, width=HIDDEN)
        self.layers = ModuleList(RefinerLayer(layout, i) for i in range(num_layers))
        self.post_adapter = PostAdapter(layout, width=HIDDEN)
        self.rope_bands = None  # the checkpoint's pre_adapter.rope.bands, for RefinerSequence

    def set_low_precision(self) -> None:
        """The refiner's lossy configuration: the layers' linears at LoFi (fp32 accumulation kept) with bfloat8_b
        weights, the window attention at LoFi with bfloat8_b K / V. Norms, RoPE, residual (fp32) and the adapters stay
        as they are."""
        dev = self.layout.mesh_device
        cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                     math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)  # fmt: skip
        sdpa_cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                          math_approx_mode=False, fp32_dest_acc_en=False,
                                                          packer_l1_acc=False)  # fmt: skip
        for layer in self.layers:
            att, mlp = layer.attention, layer.mlp
            for lin in (att.linear_qkv, att.linear_g, att.linear_proj, mlp.up_gate_proj, mlp.down_proj):
                lin.compute = cfg
                if lin.weight.dtype == ttnn.bfloat16:
                    w = lin.weight.data
                    lin.weight.dtype = ttnn.bfloat8_b
                    lin.weight.data = ttnn.typecast(w, ttnn.bfloat8_b)
                    ttnn.deallocate(w)
                    lin._release_derived()
            att.sdpa_compute = sdpa_cfg
            att.kv8 = True
        logger.info("refiner DiT: low-precision configuration (LoFi, bf8 weights, bf8 attention K / V)")

    def keep_forward_weights(self) -> None:
        """The pipeline's resident weights (as Magi2PreviewTransformer.keep_forward_weights), made now and the loaded
        weights they replace freed: the multi-modality layers' video and text weight blocks, the single-modality
        layers' qkv + gate and SwiGLU-pair up_gate weights."""
        for layer in self.layers:
            att, mlp = layer.attention, layer.mlp
            if att.num_modality > 1:
                for lin in (att.linear_qkv, att.linear_g, att.linear_proj, mlp.up_gate_proj, mlp.down_proj):
                    lin.keep_modality_blocks((VIDEO, TEXT))
            else:
                att.qkv_gate_weight()
                mlp.swiglu_weight()
                for lin in (att.linear_qkv, att.linear_g, mlp.up_gate_proj):
                    ttnn.deallocate(lin.weight.data)
        ttnn.synchronize_device(self.layout.mesh_device)

    def sequence(self, video_thw: tuple[int, int, int], n_text: int) -> RefinerSequence:
        return RefinerSequence(self.layout, video_thw, n_text, rope_bands=self.rope_bands)

    def _groups(self) -> list[tuple[str, Module]]:
        groups = [("pre_adapter.", self.pre_adapter), ("post_adapter.", self.post_adapter)]
        return groups + [(f"block.layers.{i}.", layer) for i, layer in enumerate(self.layers)]

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """Safetensors checkpoint directory (`refiner/`, 13 GB), one submodule at a time."""
        weight_map = _safetensors_weight_map(checkpoint_dir)
        used = set()
        for prefix, module in self._groups():
            state = Magi2PreviewTransformer.read_group(weight_map, prefix)
            used.update(prefix + k for k in state)
            if "rope.bands" in state:
                self.rope_bands = state["rope.bands"].float().clone()
            module.load_torch_state_dict(state)
        unused = sorted(set(weight_map) - used)
        assert not unused, f"checkpoint keys not loaded: {unused[:10]}"
        self._mark_loaded()

    def save_cache(self, cache_dir: str) -> None:
        self.save(cache_dir)
        torch.save({"rope_bands": self.rope_bands}, os.path.join(cache_dir, "extras.pt"))
        open(os.path.join(cache_dir, self.CACHE_MARKER), "w").close()

    @classmethod
    def cache_exists(cls, cache_dir: str) -> bool:
        return os.path.exists(os.path.join(cache_dir, cls.CACHE_MARKER))

    def load_cache(self, cache_dir: str) -> None:
        self.load(cache_dir)
        bands = torch.load(os.path.join(cache_dir, "extras.pt"))["rope_bands"]
        if bands is not None:
            self.rope_bands = bands.float().clone()
        self._mark_loaded()

    def prepare_text(self, seq: RefinerSequence, text_feat: torch.Tensor) -> ttnn.Tensor:
        """Text rows of the PreAdapter output (row-split fp32 [.., 4096], zero on other rows), once per prompt."""
        x = torch.zeros(seq.n, self.pre_adapter.channels[2])
        x[seq.n_video :, : text_feat.shape[-1]] = text_feat.float()
        out = self.pre_adapter.text_embedder(rs_upload(self.layout, seq.to_rows(x)), dtype=ttnn.float32)
        rows = ttnn.multiply(out, seq.masks[2])
        ttnn.deallocate(out)
        return rows

    def forward(self, seq: RefinerSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor) -> torch.Tensor:
        """video_tokens [T*H*W, 48] host fp32 in raster (t, h, w) order -> velocity [T*H*W, 48] fp32 on host."""
        v = self.pre_adapter.video_embedder(seq.upload_video(video_tokens, self.pre_adapter.channels[0]),
                                            dtype=ttnn.float32)  # fmt: skip
        lay = self.layout
        h = to_bf16(ttnn.add(ttnn.multiply(v, seq.masks[0]), text_rows))  # x.to(params_dtype) after the adapter
        rows = lay.rows_full(h)
        h = ttnn.mesh_partition(rows, 3, cluster_axis=lay.tp_axis)
        ttnn.deallocate(rows)
        ss = None
        for layer in self.layers:
            h, ss = layer(h, ss, seq)
        ttnn.deallocate(ss)
        cols = lay.ccl_manager.all_gather(h, dim=3, mesh_axis=lay.tp_axis, use_hyperparams=True)
        ttnn.deallocate(h)
        h = lay.rows_local(cols)
        ttnn.deallocate(cols)
        return seq.download_video(self.post_adapter(h, seq.masks), 48)
