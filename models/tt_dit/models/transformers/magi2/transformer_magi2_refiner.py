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
from .eltwise_kernel import mask_kcat, norm_apply, patch_row_blocks, row_sumsq
from .layer_kernels import gate_mul_gseg, qkv_heads_norm_rope, swiglu7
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
from .rf_kernels import add_norm, add_sumsq, sum_parts
from .transformer_magi2 import Magi2PreviewTransformer, PostAdapter, PreAdapter, _safetensors_weight_map, get_coords
from .window_attention_magi2 import BLOCK, RefinerWindowLayout, refiner_window_attention, window_k_chunk

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 4096, 128, 32, 8
INTERMEDIATE = int(HIDDEN * 4 * 2 / 3) // 4 * 4  # 10920
MM_LAYERS = (0, 1, 28, 29)
VIDEO, TEXT = 0, 2  # modality ids (no audio tokens in the refiner)
NUM_LAYERS = 30
# configs/magi2_refiner.json attn_config: 8x4x4 window blocks, grid mode, radius 2 on each axis.
BLOCK_SIZES, RADIUS = (8, 4, 4), (2, 2, 2)
K_CHUNK = 256  # the window attention's K chunk (larger only where a shard would need more than 512: window_k_chunk)
# Fabric buffers per channel of the all-gather matmuls' muxes (the last core row): 16 keeps their circular buffers
# (6 channels x 16 x 8 KB) below the window attention's L1 semaphores on that row; 24 reaches past them.
AG_MUX_BUFFERS = 16
WORKER_GRID = (11, 10)  # the window attention's cores: all but the CCL column
# The all-gather matmuls and the matmul + reduce-scatters run on this many row chunks of a shard: their gathered
# input (a ping-pong pair) and the reduce-scatter's intermediate are [rows, 4096] bf16 each, which at full size
# (65,536 rows: 512 MB) do not fit beside what the preview leaves resident in the pipeline. In one-modality layers the
# chunks are the row parts the layer's own kernels write and read (eltwise_kernel.split_pages): no slices or concats.
ROW_CHUNKS = 2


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
    out = sum_parts(g)
    ttnn.deallocate(g)
    return out


def _norm_weight(norm: MultiModalityRMSNorm, layout: MeshLayout) -> ttnn.Tensor:
    """The norm's weight rows broadcast over a tile row per modality, this device's columns ([1, 1, 32 M, 4096 / tp]
    fp32: norm_apply's / add_norm's wb)."""

    def make(w):
        nm = norm.num_modality
        wb = w.view(nm, 1, norm.dim).expand(nm, TILE, norm.dim).reshape(1, 1, TILE * nm, norm.dim).contiguous()
        return tensor.from_torch(wb, device=layout.mesh_device, dtype=ttnn.float32,
                                 mesh_axes=[None, None, None, layout.tp_axis])  # fmt: skip

    return norm._cached("tp_cols", make)


def _norm(norm: MultiModalityRMSNorm, x: ttnn.Tensor, ss: ttnn.Tensor | list[ttnn.Tensor] | None, masks, layout,
          parts: int = 1) -> ttnn.Tensor | list[ttnn.Tensor]:  # fmt: skip
    """bf16(norm(x, masks)) for x [1, 1, R, 4096 / tp] fp32 or bf16 (this device's columns; MultiModalityRMSNorm.exact's
    arithmetic); `ss`: x's row sums of squares (this device's columns) when the residual add made them (deallocated
    here), the normed row parts themselves when the add made those (add_norm), else None: computed here. `parts` 2:
    as its two row parts (a list)."""
    if isinstance(ss, list):
        assert len(ss) == parts, (len(ss), parts)
        return ss
    if ss is None:
        ss = row_sumsq(x)
    ss = _tp_sum(layout, ss)
    mk = list(masks)[: norm.num_modality] if norm.num_modality > 1 else None
    out = norm_apply(x, ss, _norm_weight(norm, layout), mk, dtype=ttnn.bfloat16, inv_dim=1.0 / norm.dim,
                     eps=norm.eps, parts=parts)  # fmt: skip
    ttnn.deallocate(ss)
    return out


def _add_then_norm(x: ttnn.Tensor, d: ttnn.Tensor | list[ttnn.Tensor], norm: MultiModalityRMSNorm | None,
                   layout: MeshLayout, fuse: bool) -> tuple[ttnn.Tensor, ttnn.Tensor | list[ttnn.Tensor]]:
    """The residual add h = x + d (x fp32) and what the next sublayer's `_norm` takes: with `fuse` and a one-modality
    next norm its normed row parts (add_norm, the TP sums exchanged inside the op), else h's row sums of squares."""
    if fuse and norm is not None and norm.num_modality == 1:
        return add_norm(x, d, _norm_weight(norm, layout), inv_dim=1.0 / norm.dim, eps=norm.eps,
                        tp_axis=layout.tp_axis, parts=ROW_CHUNKS, num_links=layout.ccl_manager.num_links)  # fmt: skip
    return add_sumsq(x, d)


def _video_bcast(norm: MultiModalityRMSNorm) -> ttnn.Tensor:
    """The video weight's rows of the norm's `_weight_bcast` ([1, 1, 32, dim] fp32, exact copies)."""
    return norm._cached("video bcast", lambda w: tensor.from_torch(
        w[VIDEO].reshape(1, 1, 1, norm.dim).expand(1, 1, TILE, norm.dim).contiguous(), device=norm.mesh_device,
        dtype=ttnn.float32))  # fmt: skip


def _text_ranges(x: ttnn.Tensor | list[ttnn.Tensor], seq: RefinerSequence) -> list[tuple[ttnn.Tensor, int, int]]:
    """(tensor, first row, end row) of each text block (`seq.text_rows`) in x or in its row parts."""
    parts = x if isinstance(x, list) else [x]
    n = parts[0].shape[-2]
    assert all(t.shape[-2] == n for t in parts) and all((b - 1) // n == a // n for a, b in seq.text_rows), n
    return [(parts[a // n], a % n, a % n + b - a) for a, b in seq.text_rows]


def _text_part(x: ttnn.Tensor | list[ttnn.Tensor], seq: RefinerSequence) -> ttnn.Tensor:
    """The rows of x [1, H, R, C] (or of its row parts) in the text blocks' row ranges (`seq.text_rows`),
    concatenated in their order."""
    parts = [ttnn.slice(t, [0, 0, a, 0], [1, t.shape[1], b, t.shape[-1]]) for t, a, b in _text_ranges(x, seq)]
    out = ttnn.concat(parts, dim=2)
    for t in parts:
        ttnn.deallocate(t)
    return out


def _text_input(lay: MeshLayout, x: ttnn.Tensor | list[ttnn.Tensor], seq: RefinerSequence, *,
                gather: bool) -> ttnn.Tensor:  # fmt: skip
    """x's (or its row parts') text-block rows (`_text_part`), all 4096 columns gathered over TP with `gather`, masked
    to the text rows."""
    xt = _text_part(x, seq)
    if gather:
        g = lay.ccl_manager.all_gather(xt, dim=3, mesh_axis=lay.tp_axis, use_hyperparams=True)
        ttnn.deallocate(xt)
        xt = g
    out = mask_kcat(xt, [seq.text_masks[TEXT]])
    ttnn.deallocate(xt)
    return out


def _patch_text(y: ttnn.Tensor | list[ttnn.Tensor], yt: ttnn.Tensor, seq: RefinerSequence) -> None:
    """In place, y's (or its row parts') text-block rows = their video rows of y plus yt (the text rows' text-weight
    result, zero on other rows): each row's one nonzero term (exact); rows of no modality there give zeros. yt is
    deallocated."""
    y0 = y[0] if isinstance(y, list) else y
    yv = ttnn.multiply(_text_part(y, seq), seq.text_masks[VIDEO], dtype=y0.dtype)
    comb = ttnn.add(yv, yt)
    for t in (yv, yt):
        ttnn.deallocate(t)
    patch_row_blocks(y, comb, [a // TILE for a, _ in seq.text_rows], BLOCK // TILE)
    ttnn.deallocate(comb)


def _patch_text_heads(y: ttnn.Tensor, yt: ttnn.Tensor, seq: RefinerSequence) -> None:
    """In place, y [1, H, R, D]'s text-block rows of each head = yt [1, H, text rows, D] (`_text_part` order); yt is
    deallocated."""
    rt = y.padded_shape[-2] // TILE
    starts = [h * rt + a // TILE for h in range(y.shape[1]) for a, _ in seq.text_rows]
    patch_row_blocks(y, yt, starts, BLOCK // TILE)
    ttnn.deallocate(yt)


def _col_text(lin: MagiLinear, y: ttnn.Tensor | list[ttnn.Tensor], xt: ttnn.Tensor, seq: RefinerSequence, *,
              glu: bool = False) -> None:  # fmt: skip
    """A multi-modality column-parallel linear's text rows written into y (x @ W_video on every row, `glu`: after
    swiglu7): xt (`_text_input`, gathered) @ W_text."""
    yt = matmul(xt, lin.modality_weight(TEXT), compute=lin.compute, dtype=ttnn.bfloat16)
    if glu:
        s = swiglu7(yt)
        ttnn.deallocate(yt)
        yt = s
    _patch_text(y, yt, seq)


def _row_chunks(x: ttnn.Tensor) -> list[ttnn.Tensor]:
    """x [1, 1, R, C] as ROW_CHUNKS row slices (copies)."""
    r, c = x.shape[2], x.shape[-1]
    step = r // ROW_CHUNKS
    assert step * ROW_CHUNKS == r and step % TILE == 0, r
    return [ttnn.slice(x, [0, 0, a, 0], [1, 1, a + step, c]) for a in range(0, r, step)]


def _free(t: ttnn.Tensor | list[ttnn.Tensor]) -> None:
    for x in t if isinstance(t, list) else [t]:
        ttnn.deallocate(x)


def _cat_rows(parts: list[ttnn.Tensor]) -> ttnn.Tensor:
    """The row chunks' results in row order; the parts are deallocated."""
    out = ttnn.concat(parts, dim=2)
    for t in parts:
        ttnn.deallocate(t)
    return out


def _ag_matmul_rows(lay: MeshLayout, xn: ttnn.Tensor, w: ttnn.Tensor, compute, **kwargs):
    """MeshLayout.ag_matmul of xn [1, 1, R, 4096 / tp] over `_row_chunks` (a tensor, or a list with chunk_sizes)."""
    outs = []
    for xs in _row_chunks(xn):
        outs.append(lay.ag_matmul(xs, w, compute, AG_MUX_BUFFERS, **kwargs))
        ttnn.deallocate(xs)
    if isinstance(outs[0], list):
        return [_cat_rows(list(o)) for o in zip(*outs)]
    return _cat_rows(outs)


def _mmrs_rows(lay: MeshLayout, x: ttnn.Tensor, w: ttnn.Tensor, compute) -> ttnn.Tensor:
    """MeshLayout.matmul_reduce_scatter of x over `_row_chunks`."""
    outs = []
    for xs in _row_chunks(x):
        outs.append(lay.matmul_reduce_scatter(xs, w, compute))
        ttnn.deallocate(xs)
    return _cat_rows(outs)


def _row_parallel(lin: MagiLinear, x: ttnn.Tensor | list[ttnn.Tensor],
                  seq: RefinerSequence) -> ttnn.Tensor | list[ttnn.Tensor]:  # fmt: skip
    """The residual's columns [1, 1, R, 4096 / tp] bf16 of a row-parallel linear of x [1, 1, R, K / tp] (or of its
    row parts: then as row parts): the fused matmul + reduce-scatter (the video weight block on every row in
    multi-modality layers, then the text rows by the text block, reduce-scattered on their own)."""
    lay = lin.layout
    w = lin.weight.data if lin.num_modality == 1 else lin.modality_weight(VIDEO)
    if isinstance(x, list):
        out = [lay.matmul_reduce_scatter(t, w, lin.compute) for t in x]
    else:
        out = _mmrs_rows(lay, x, w, lin.compute)
    if lin.num_modality == 1:
        return out
    xt = _text_input(lay, x, seq, gather=False)
    yt = matmul(xt, lin.modality_weight(TEXT), compute=lin.compute, dtype=ttnn.bfloat16)
    ttnn.deallocate(xt)
    rt = reduce_scatter(lay.ccl_manager, yt, dim=3, mesh_axis=lay.tp_axis)
    ttnn.deallocate(yt)
    _patch_text(out, rt, seq)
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
        self._program_configs = {K_CHUNK: self.program_config}  # K chunk -> program config
        # K / V in bfloat8_b (low precision); the op's union_walk with it (faster there, slower with bf16 K / V)
        self.kv8 = False

    def qkv_gate_weight(self) -> ttnn.Tensor:
        """This device's qkv and gate columns side by side, [4096, local qkv + 32] (the video blocks in multi-modality
        layers), for one all-gather matmul with two outputs."""
        q, g = self.linear_qkv, self.linear_g
        if self.num_modality == 1:
            return q.derived_weight("qkv gate", lambda w: ttnn.concat([w, g.weight.data], dim=-1))
        return q.derived_weight("qkv gate", lambda w: ttnn.concat([q.modality_weight(VIDEO),
                                                                   g.modality_weight(VIDEO)], dim=-1))  # fmt: skip

    def forward(self, qkv: ttnn.Tensor | list[ttnn.Tensor], seq: RefinerSequence) -> ttnn.Tensor:
        """qkv [1, 1, R, (hq + 2 hkv) D] bf16 (the raw projections of this device's heads, its shard's rows; or its row
        parts) -> attention [1, hq, R, D] bf16: the heads split with q / k norm + RoPE in one op,
        window attention."""
        rope = seq.rope
        rows = sum(t.shape[-2] for t in qkv) if isinstance(qkv, list) else qkv.shape[-2]
        q, k, v = qkv_heads_norm_rope(qkv, self.hq, rows, _video_bcast(self.q_norm), _video_bcast(self.k_norm),
                                      rope.cos, rope.sin_s, eps=self.q_norm.eps, half=rope.half,
                                      kv_heads=self.hkv)  # fmt: skip
        if self.num_modality > 1:  # the text blocks' rows again with each row's modality weight
            part = _text_part(qkv, seq)
            raw = ttnn.experimental.nlp_create_qkv_heads(part, num_heads=self.hq, num_kv_heads=self.hkv,
                                                         transpose_k_heads=False)  # fmt: skip
            ttnn.deallocate(part)
            for norm, x, y in ((self.q_norm, raw[0], q), (self.k_norm, raw[1], k)):
                xn = norm.exact(x, seq.text_masks)
                yt = seq.text_rope.apply(xn)
                ttnn.deallocate(xn)
                _patch_text_heads(y, yt, seq)
            for t in raw:
                ttnn.deallocate(t)
        if self.kv8:
            k8, v8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            k, v = k8, v8
        if seq.k_chunk not in self._program_configs:
            self._program_configs[seq.k_chunk] = sdpa_setup(self.layout.mesh_device, q_chunk=BLOCK, k_chunk=seq.k_chunk,
                                                            reserve="column", worker=WORKER_GRID)[0]  # fmt: skip
        out = refiner_window_attention(q, k, v, seq.routing, ccl_manager=self.layout.ccl_manager,
                                       sp_axis=self.layout.sp_axis, program_config=self._program_configs[seq.k_chunk],
                                       compute_kernel_config=self.sdpa_compute, ccl_core_grid_offset=self.ccl_offset,
                                       union_walk=self.kv8)  # fmt: skip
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
    """swiglu7 MLP, intermediate 10920 (2730 per TP shard of the weights, zero-padded to 2752). swiglu7 (GPT-OSS's
    clamped SwiGLU) is fused into the up_gate all-gather matmul (multi-modality layers: the video block's; their text
    rows by the text block, then the swiglu7 kernel)."""

    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=layout.mesh_device)
        self.up_gate_proj = MagiLinear(HIDDEN, 2 * INTERMEDIATE, layout=layout, mode="col", num_modality=num_modality,
                                       segments=[INTERMEDIATE] * 2, out_perm=deinterleave_perm(2 * INTERMEDIATE))  # fmt: skip
        self.down_proj = MagiLinear(INTERMEDIATE, HIDDEN, layout=layout, mode="row", num_modality=num_modality)

    def swiglu_weight(self) -> ttnn.Tensor:
        """This device's up_gate columns (the video block in multi-modality layers) as tile pairs (`swiglu_pairs`)."""
        lin = self.up_gate_proj
        if self.num_modality == 1:
            return lin.derived_weight("swiglu pairs", swiglu_pairs)
        return lin.derived_weight("swiglu pairs", lambda w: swiglu_pairs(lin.modality_weight(VIDEO)))

    def forward(self, h: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence, *,
                row_parts: bool = True) -> ttnn.Tensor | list[ttnn.Tensor]:  # fmt: skip
        """h [1, 1, R, 4096 / tp] fp32 (this device's columns) -> bf16, the same columns as ROW_CHUNKS row parts
        (multi-modality layers without `row_parts`: one tensor, through row slices and concatenations)."""
        lay, lin = self.layout, self.up_gate_proj
        glu = ttnn.experimental.SwigluMode.Oai
        if self.num_modality == 1:  # each row part through both linears
            outs = []
            for xs in _norm(self.pre_norm, h, ss, seq.head_masks, lay, parts=ROW_CHUNKS):
                sc = lay.ag_matmul(xs, self.swiglu_weight(), lin.compute, AG_MUX_BUFFERS, swiglu_mode=glu)
                ttnn.deallocate(xs)
                outs.append(lay.matmul_reduce_scatter(sc, self.down_proj.weight.data, self.down_proj.compute))
                ttnn.deallocate(sc)
            return outs
        if row_parts:
            xn = _norm(self.pre_norm, h, ss, seq.head_masks, lay, parts=ROW_CHUNKS)
            s = [lay.ag_matmul(xs, self.swiglu_weight(), lin.compute, AG_MUX_BUFFERS, swiglu_mode=glu) for xs in xn]
        else:
            xn = _norm(self.pre_norm, h, ss, seq.head_masks, lay)
            s = _ag_matmul_rows(lay, xn, self.swiglu_weight(), lin.compute, swiglu_mode=glu)
        xt = _text_input(lay, xn, seq, gather=True)
        _col_text(lin, s, xt, seq, glu=True)
        ttnn.deallocate(xt)
        _free(xn)
        out = _row_parallel(self.down_proj, s, seq)
        _free(s)
        return out


class RefinerLayer(Module):
    """`TransformerLayer` (no post norms): h += attention(h); h += mlp(h), on the residual's columns.

    mm_row_parts: multi-modality layers on row parts as one-modality layers (no row slices or concatenations around
    the linears; the text rows read from and patched into the parts); off: whole tensors (bit-identical).
    fuse_add_norm: a residual add followed by a one-modality norm as one op (rf_kernels.add_norm); off: add_sumsq,
    then the norm's TP all-gather and norm_apply (bit-identical)."""

    mm_row_parts = True
    fuse_add_norm = True

    def __init__(self, layout: MeshLayout, layer_idx: int):
        super().__init__()
        nm = 3 if layer_idx in MM_LAYERS else 1
        self.attention = RefinerAttention(layout, num_modality=nm)
        self.mlp = RefinerMLP(layout, num_modality=nm)

    def attention_out(self, x: ttnn.Tensor, ss: ttnn.Tensor | None,
                      seq: RefinerSequence) -> ttnn.Tensor | list[ttnn.Tensor]:  # fmt: skip
        """attention(x) bf16 for x [1, 1, R, 4096 / tp] (this device's columns; `ss`: see `_norm`), the same
        columns as ROW_CHUNKS row parts (multi-modality layers without `mm_row_parts`: one tensor)."""
        att = self.attention
        lay, lq, lg = att.layout, att.linear_qkv, att.linear_g
        mm = att.num_modality > 1
        if mm and not self.mm_row_parts:
            return self._attention_out_whole(x, ss, seq)
        qkv, g = [], []
        xn = _norm(att.pre_norm, x, ss, seq.head_masks, lay, parts=ROW_CHUNKS)
        for xs in xn:  # row parts from the norm to the projection
            q_, g_ = lay.ag_matmul(xs, att.qkv_gate_weight(), lq.compute, AG_MUX_BUFFERS,
                                   chunk_sizes=[lq.local_out, lg.local_out])  # fmt: skip
            if not mm:
                ttnn.deallocate(xs)
            qkv.append(q_)
            g.append(g_)
        if mm:
            xt = _text_input(lay, xn, seq, gather=True)
            _free(xn)
            _col_text(lq, qkv, xt, seq)
            _col_text(lg, g, xt, seq)
            ttnn.deallocate(xt)
        o_h = att(qkv, seq)
        _free(qkv)
        gated = gate_mul_gseg([o_h], g, HEAD_DIM // TILE, parts=ROW_CHUNKS)
        _free(g)
        ttnn.deallocate(o_h)
        out = _row_parallel(att.linear_proj, gated, seq)
        _free(gated)
        return out

    def _attention_out_whole(self, x: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence) -> ttnn.Tensor:
        """A multi-modality layer's attention_out on whole tensors (row slices and concatenations around the
        linears): the reference for the row parts."""
        att = self.attention
        lay, lq, lg = att.layout, att.linear_qkv, att.linear_g
        xn = _norm(att.pre_norm, x, ss, seq.head_masks, lay)
        qkv, g = _ag_matmul_rows(lay, xn, att.qkv_gate_weight(), lq.compute, chunk_sizes=[lq.local_out, lg.local_out])
        xt = _text_input(lay, xn, seq, gather=True)
        _col_text(lq, qkv, xt, seq)
        _col_text(lg, g, xt, seq)
        ttnn.deallocate(xt)
        ttnn.deallocate(xn)
        o_h = att(qkv, seq)
        ttnn.deallocate(qkv)
        # bf16(the heads side by side * sigmoid(the row's gate of each head)), one op
        gated = gate_mul_gseg([o_h], g, HEAD_DIM // TILE)
        ttnn.deallocate(g)
        ttnn.deallocate(o_h)
        out = _row_parallel(att.linear_proj, gated, seq)
        ttnn.deallocate(gated)
        return out

    def mlp_out(self, h: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence) -> ttnn.Tensor:
        """mlp(h) bf16 for h [1, 1, R, 4096 / tp] fp32, this device's columns (`ss`: see `_norm`)."""
        return self.mlp(h, ss, seq, row_parts=self.mm_row_parts)

    def forward(self, x: ttnn.Tensor, ss: ttnn.Tensor | list[ttnn.Tensor] | None, seq: RefinerSequence,
                next_norm: MultiModalityRMSNorm | None = None):  # fmt: skip
        """x [1, 1, R, 4096 / tp], this device's columns (bf16 for layer 0, else fp32), ss: x's row sums of squares
        over these columns, or x's normed row parts (see `_norm`; None for layer 0) -> (fp32 output, its row sums of
        squares over these columns or, with fuse_add_norm and a one-modality `next_norm` (the next layer's attention
        pre-norm), the output's normed row parts)."""
        lay = self.attention.layout
        a = self.attention_out(x, ss, seq)
        if x.dtype == ttnn.bfloat16:  # layer 0: bf16 + bf16 stays bf16 in torch
            if isinstance(a, list):
                a = _cat_rows(a)
            h, ss = to_f32(to_bf16(ttnn.add(to_f32(x), to_f32(a)))), None
        else:
            h, ss = _add_then_norm(x, a, self.mlp.pre_norm, lay, self.fuse_add_norm)
        _free(a)
        d = self.mlp_out(h, ss, seq)
        out, ss = _add_then_norm(h, d, next_norm, lay, self.fuse_add_norm)
        _free(d)
        ttnn.deallocate(h)
        return out, ss


def window_layout(geometry: RefinerWindowGeometry, sp: int, tp: int,
                  text_blocks: int | None = None) -> RefinerWindowLayout:  # fmt: skip
    """The window attention's rows on an sp x tp mesh, its window blocks balanced over the attention's cores
    (WORKER_GRID, this device's q heads, GQA)."""
    return RefinerWindowLayout(geometry, sp, parts=tp, text_blocks=text_blocks, cores=WORKER_GRID[0] * WORKER_GRID[1],
                               q_heads=Q_HEADS // tp, gqa_group=Q_HEADS // KV_HEADS)  # fmt: skip


class RefinerSequence:
    """One refiner sequence as `Magi2RefinerDataProxy.process_input` packs it with the shipped config (patch 1, no
    audio or reference tokens): video tokens reordered into 8x4x4 window blocks, then the text tokens, on the rows of
    a `RefinerWindowLayout`. Holds what only depends on the shape: the modality masks of the adapters' rows (split over
    both axes, `masks`) and of the layers' (a shard's rows on every TP device, `head_masks`), the RoPE tables (`rope`,
    the layers' rows), the attention's block mask, and the row ranges of the text blocks in a shard (`text_rows`, the
    same on every device). The text blocks are those of `text_rows` rows (default `text_slots(n_text)`), so every prompt
    of a text bucket (or up to `text_rows` tokens) has the same shapes."""

    def __init__(self, layout: MeshLayout, video_thw: tuple[int, int, int], n_text: int,
                 rope_bands: torch.Tensor | None = None, text_rows: int | None = None):  # fmt: skip
        self.layout, self.video_thw, self.n_text = layout, tuple(video_thw), n_text
        g = RefinerWindowGeometry(self.video_thw, BLOCK_SIZES, RADIUS, n_text)
        self.geometry = g
        text_rows = text_rows or text_slots(n_text)
        assert n_text <= text_rows, (n_text, text_rows)
        self.rows = window_layout(g, layout.sp, layout.tp, text_blocks=-(-text_rows // BLOCK))
        self.k_chunk = window_k_chunk(self.rows.rows_per_shard, K_CHUNK)  # 256 at full size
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
        table = self.to_rows(fourier_rope_table(self.coords, HEAD_DIM, rope_bands))
        self.rope = PartialRope(table, HEAD_DIM, layout)
        modality = torch.tensor([0] * self.n_video + [2] * n_text)
        row_modality = torch.full((self.rows.padded_len,), -1)
        row_modality[real] = modality[self.row_token]
        self.head_masks = modality_masks(row_modality, layout, extras=False)
        self.masks = [rs_upload(layout, (row_modality == m).float().view(-1, 1)) for m in range(3)]
        self.routing = self.rows.upload(layout.mesh_device, Q_HEADS // layout.tp, layout.sp_axis)
        part = self.rows.padded_len // (layout.sp * layout.tp)  # a shard's rows per TP part
        self.text_rows = [(p * part + b * BLOCK, p * part + (b + 1) * BLOCK) for p in range(layout.tp)
                          for b in self.rows.tail_local]  # fmt: skip
        # those rows' modality masks and RoPE tables (`_text_part` of head_masks and rope)
        rows = torch.cat([torch.arange(a, b) for a, b in self.text_rows])
        local = row_modality.view(layout.sp, -1)[:, rows].reshape(1, 1, -1, 1)
        self.text_masks = [layout.rows((local == m).float(), dtype=ttnn.float32) for m in range(3)]
        self.text_rope = PartialRope(table.view(layout.sp, -1, table.shape[-1])[:, rows].reshape(-1, table.shape[-1]),
                                     HEAD_DIM, layout)  # fmt: skip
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
        weights they replace freed: the qkv + gate and SwiGLU-pair up_gate weights (of the video blocks in
        multi-modality layers), and the multi-modality layers' other weight blocks."""
        for layer in self.layers:
            att, mlp = layer.attention, layer.mlp
            col = (att.linear_qkv, att.linear_g, mlp.up_gate_proj)
            if att.num_modality > 1:
                for lin in col:
                    lin.modality_weight(TEXT)
                for lin in (att.linear_proj, mlp.down_proj):
                    lin.keep_modality_blocks((VIDEO, TEXT))
            att.qkv_gate_weight()
            mlp.swiglu_weight()
            for lin in col:
                if att.num_modality > 1:
                    lin.drop_derived(f"modality {VIDEO}")
                ttnn.deallocate(lin.weight.data)
        ttnn.synchronize_device(self.layout.mesh_device)

    def sequence(self, video_thw: tuple[int, int, int], n_text: int, text_rows: int | None = None) -> RefinerSequence:
        return RefinerSequence(self.layout, video_thw, n_text, rope_bands=self.rope_bands, text_rows=text_rows)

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

    def prepare_text(self, seq: RefinerSequence, text_feat: torch.Tensor, *, blocks_only: bool = False) -> ttnn.Tensor:
        """Text rows of the PreAdapter output (row-split fp32 [.., 4096], zero on other rows), once per prompt. Only
        the rows of the text blocks' local offsets go to the device and through the embedder (on the shard holding the
        text those are the text rows; elsewhere masked to zero), then into a zero tensor: not the whole sequence's
        [rows, 5120] input (about 10 GB at full size). `blocks_only`: the text blocks' rows only ([1, 1, blocks *
        BLOCK, 4096] per device, at the local blocks `seq.rows.tail_local`), not the row-split zero tensor (velocity
        adds them to those rows)."""
        lay, rows = self.layout, seq.rows
        sp, tp, c = lay.sp, lay.tp, self.pre_adapter.channels[2]
        rq = rows.padded_len // (sp * tp)  # a device's rows: part t of shard s
        local = torch.cat([torch.arange(b * BLOCK, (b + 1) * BLOCK) for b in rows.tail_local])
        dev = torch.arange(sp * tp)
        s, t = dev % sp, dev // sp  # device order [tp, sp] of rs_axes
        token = rows.token_of_row[(s * rows.rows_per_shard + t * rq)[:, None] + local[None, :]]  # [devices, L]
        is_text = token >= seq.n_video
        x = torch.zeros(sp * tp, local.numel(), c)
        x[is_text, : text_feat.shape[-1]] = text_feat.float()[token[is_text] - seq.n_video]
        shape = (tp, 1, sp * local.numel())
        xt = tensor.from_torch(x.view(*shape, c), device=lay.mesh_device, dtype=ttnn.float32, mesh_axes=rs_axes(lay))
        mt = tensor.from_torch(is_text.float().view(*shape, 1), device=lay.mesh_device, dtype=ttnn.float32,
                               mesh_axes=rs_axes(lay))  # fmt: skip
        yt = self.pre_adapter.text_embedder(xt, dtype=ttnn.float32)
        ttnn.deallocate(xt)
        y = ttnn.multiply(yt, mt)
        for t_ in (yt, mt):
            ttnn.deallocate(t_)
        if blocks_only:
            return y
        out = ttnn.moreh_full([1, 1, rq, y.shape[-1]], 0.0, lay.mesh_device, dtype=ttnn.float32)
        patch_row_blocks(out, y, [b * BLOCK // TILE for b in rows.tail_local], BLOCK // TILE)
        ttnn.deallocate(y)
        return out

    def forward(self, seq: RefinerSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor) -> torch.Tensor:
        """video_tokens [T*H*W, 48] host fp32 in raster (t, h, w) order -> velocity [T*H*W, 48] fp32 on host."""
        out = self.velocity(seq, text_rows, video_tokens)
        v = seq.download_video(out, 48)
        ttnn.deallocate(out)
        return v

    def embed(self, seq: RefinerSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor, *,
              text_blocks: bool = False) -> ttnn.Tensor:  # fmt: skip
        """The PreAdapter: video tokens through the video embedder, plus the text rows (prepare_text's row-split rows,
        or with `text_blocks` its blocks_only rows, added on the text blocks), rounded to bf16: row-split
        [1, 1, rows / 32, 4096]."""
        v = self.pre_adapter.video_embedder(seq.upload_video(video_tokens, self.pre_adapter.channels[0]),
                                            dtype=ttnn.float32)  # fmt: skip
        vm = ttnn.multiply(v, seq.masks[0])
        ttnn.deallocate(v)
        if not text_blocks:  # prepare_text's row-split rows
            assert text_rows.padded_shape[-2] == vm.padded_shape[-2], (text_rows.shape, vm.shape)
            h = to_bf16(ttnn.add(vm, text_rows))  # x.to(params_dtype) after the adapter
        else:  # the text blocks' rows only (prepare_text blocks_only): added on those rows, the rest + 0 as is
            starts = [b * BLOCK for b in seq.rows.tail_local]
            assert text_rows.padded_shape[-2] == len(starts) * BLOCK, (text_rows.shape, len(starts))
            parts = [ttnn.slice(vm, [0, 0, a, 0], [1, 1, a + BLOCK, vm.shape[-1]]) for a in starts]
            tv = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
            hb = to_bf16(ttnn.add(tv, text_rows))
            for t_ in {id(t_): t_ for t_ in (*parts, tv)}.values():
                ttnn.deallocate(t_)
            h = to_bf16(vm)
            patch_row_blocks(h, hb, [a // TILE for a in starts], BLOCK // TILE)
            ttnn.deallocate(hb)
        ttnn.deallocate(vm)
        return h

    def velocity(self, seq: RefinerSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor, *,
                 text_blocks: bool = False) -> ttnn.Tensor:  # fmt: skip
        """`forward` without the download: the velocity's row-split device rows (`seq.download_video` reads them), so
        the device can run the next forward while the host waits for this one's."""
        lay = self.layout
        h = self.embed(seq, text_rows, video_tokens, text_blocks=text_blocks)
        rows = lay.rows_full(h)
        h = ttnn.mesh_partition(rows, 3, cluster_axis=lay.tp_axis)
        ttnn.deallocate(rows)
        ss = None
        for i, layer in enumerate(self.layers):
            nxt = self.layers[i + 1].attention.pre_norm if i + 1 < len(self.layers) else None
            h, ss = layer(h, ss, seq, nxt)
        _free(ss)
        cols = lay.ccl_manager.all_gather(h, dim=3, mesh_axis=lay.tp_axis, use_hyperparams=True)
        ttnn.deallocate(h)
        h = lay.rows_local(cols)
        ttnn.deallocate(cols)
        out = self.post_adapter(h, seq.masks)
        ttnn.deallocate(h)
        return out
