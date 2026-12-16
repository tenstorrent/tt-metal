# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner DiT (SandAI-org/MAGI-2-preview @ f68a0f9, `inference/model/magi2_refiner.py`): 30 dense layers of
attention (GQA 32:8, 3D block-window attention on `sparse_ring_sdpa`, output gate) and a swiglu7 MLP, between the
preview's adapters (`transformer_magi2.PreAdapter` / `PostAdapter` with width 4096).

Rows are those of `window_attention_magi2.RefinerWindowLayout`, split over both mesh axes (`refiner_rows`): every op
except attention runs on a device's own rows with the full weights; attention gets 8 q and 2 kv heads per device by
all-to-alls over the TP axis.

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
from .eltwise_kernel import norm_apply, row_sumsq
from .layer_kernels import gate_mul_g, qk_norm_rope, swiglu7
from .layers_magi2 import (
    MagiLinear,
    MeshLayout,
    MultiModalityRMSNorm,
    PartialRope,
    deinterleave_perm,
    fourier_rope_table,
    hifi4,
    modality_masks,
    sdpa_setup,
    text_slots,
    to_bf16,
    to_f32,
)
from .reference_magi2 import RefinerWindowGeometry
from .refiner_rows import (
    RowWeightBuffers,
    RowWeights,
    all_to_all,
    linear,
    rs_axes,
    rs_download,
    rs_upload,
    up_gate_swiglu,
)
from .rf_kernels import add_sumsq
from .transformer_magi2 import Magi2PreviewTransformer, PostAdapter, PreAdapter, _safetensors_weight_map, get_coords
from .window_attention_magi2 import BLOCK, RefinerWindowLayout, refiner_window_attention

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 4096, 128, 32, 8
INTERMEDIATE = int(HIDDEN * 4 * 2 / 3) // 4 * 4  # 10920
MM_LAYERS = (0, 1, 28, 29)
NUM_LAYERS = 30
# configs/magi2_refiner.json attn_config: 8x4x4 window blocks, grid mode, radius 2 on each axis.
BLOCK_SIZES, RADIUS = (8, 4, 4), (2, 2, 2)
K_CHUNK = 256
WORKER_GRID = (11, 10)  # the window attention's cores: all but the CCL column


def _norm(norm: MultiModalityRMSNorm, x: ttnn.Tensor, ss: ttnn.Tensor | None, masks) -> ttnn.Tensor:
    """bf16(norm(x, masks)) for x [1, 1, R, C] fp32 or bf16 (MultiModalityRMSNorm.exact's arithmetic); `ss`: x's row
    sums of squares when the residual add made them (deallocated here), else computed."""
    if ss is None:
        ss = row_sumsq(x)
    mk = list(masks)[: norm.num_modality] if norm.num_modality > 1 else None
    out = norm_apply(x, ss, norm._weight_bcast(), mk, dtype=ttnn.bfloat16, inv_dim=1.0 / x.shape[-1], eps=norm.eps)
    ttnn.deallocate(ss)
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
        self.compute = hifi4(dev)  # exact 0/1 selection matmuls
        self.kv8 = False  # K / V in bfloat8_b (low precision)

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


class RefinerMLP(Module):
    """swiglu7 MLP, intermediate 10920 (2730 per TP shard of the weights, zero-padded to 2752)."""

    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=layout.mesh_device)
        self.up_gate_proj = MagiLinear(HIDDEN, 2 * INTERMEDIATE, layout=layout, mode="col", num_modality=num_modality,
                                       segments=[INTERMEDIATE] * 2, out_perm=deinterleave_perm(2 * INTERMEDIATE))  # fmt: skip
        self.down_proj = MagiLinear(INTERMEDIATE, HIDDEN, layout=layout, mode="row", num_modality=num_modality)

    def forward(self, h: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence, rw: RowWeights) -> ttnn.Tensor:
        """h [1, 1, R / tp, 4096] fp32 row-split, with the layer's row-split weights -> bf16."""
        masks, trows = seq.masks, seq.text_rows
        xn = _norm(self.pre_norm, h, ss, masks)
        if rw.m == 1:
            s = up_gate_swiglu(rw, xn)
        else:
            u = linear(rw, "up_gate", xn, masks, trows)
            s = swiglu7(u)
            ttnn.deallocate(u)
        ttnn.deallocate(xn)
        d = linear(rw, "down", s, masks, trows)
        ttnn.deallocate(s)
        return d


class RefinerLayer(Module):
    """`TransformerLayer` (no post norms): h += attention(h); h += mlp(h), on row-split rows."""

    def __init__(self, layout: MeshLayout, layer_idx: int, row_weights: RowWeightBuffers | None = None):
        super().__init__()
        nm = 3 if layer_idx in MM_LAYERS else 1
        self.attention = RefinerAttention(layout, num_modality=nm)
        self.mlp = RefinerMLP(layout, num_modality=nm)
        self.row_weights = row_weights or RowWeightBuffers()  # shared by the model's layers

    def weights(self) -> RowWeights:
        return self.row_weights.load(self)

    def attention_out(self, x: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence) -> ttnn.Tensor:
        """attention(x) bf16 for x [1, 1, R / tp, 4096] row-split (`ss`: see `_norm`)."""
        att, rw = self.attention, self.weights()
        lay = att.layout
        masks, trows = seq.masks, seq.text_rows
        xn = _norm(att.pre_norm, x, ss, masks)
        g = linear(rw, "g", xn, masks, trows)
        qkv = linear(rw, "qkv", xn, masks, trows)
        ttnn.deallocate(xn)
        q_r, k_r, v_r = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=rw.heads, num_kv_heads=rw.kv_heads,
                                                               transpose_k_heads=False)  # fmt: skip
        ttnn.deallocate(qkv)
        q_h, k_h, v_h = (all_to_all(lay, t, in_dim=2, out_dim=1) for t in (q_r, k_r, v_r))
        for t in (q_r, k_r, v_r):
            ttnn.deallocate(t)
        o_h = att(q_h, k_h, v_h, seq)
        o_r = all_to_all(lay, o_h, in_dim=1, out_dim=2)
        ttnn.deallocate(o_h)
        out = ttnn.experimental.nlp_concat_heads(o_r)
        ttnn.deallocate(o_r)
        gated = gate_mul_g(out, g, HEAD_DIM // 32)  # bf16(out * sigmoid(the row's gate of each head))
        ttnn.deallocate(g)
        ttnn.deallocate(out)
        a = linear(rw, "proj", gated, masks, trows)
        ttnn.deallocate(gated)
        return a

    def mlp_out(self, h: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence) -> ttnn.Tensor:
        """mlp(h) bf16 for h [1, 1, R / tp, 4096] fp32 row-split (`ss`: see `_norm`)."""
        return self.mlp(h, ss, seq, self.weights())

    def forward(self, x: ttnn.Tensor, ss: ttnn.Tensor | None, seq: RefinerSequence):
        """x [1, 1, R / tp, 4096] row-split (bf16 for layer 0, else fp32), ss: x's row sums of squares (None for
        layer 0) -> (fp32 output, its row sums of squares)."""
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
    a `RefinerWindowLayout`. Holds what only depends on the shape: the row-split modality masks (`masks`), the
    head-split ones and RoPE tables (`head_masks`, `rope`: a shard's rows on every TP device), the attention's block
    mask, and the local row ranges of the text blocks (`text_rows`, the same on every device). The text blocks are
    those of `text_slots(n_text)` rows, so every prompt of a text bucket has the same shapes."""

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
        self.text_rows = [(b * BLOCK, (b + 1) * BLOCK) for b in self.rows.tail_local]
        self._video_maps = None

    def to_rows(self, x: torch.Tensor) -> torch.Tensor:
        """[n, C] in refiner token order -> [padded_len, C] in device row order (zeros at pad rows)."""
        out = torch.zeros(self.rows.padded_len, x.shape[-1], dtype=torch.float32)
        out[self.real_rows] = x[self.row_token].float()
        return out

    def upload(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        """[n, C] in refiner token order -> row-split device rows."""
        return rs_upload(self.layout, self.to_rows(x), dtype)

    def download(self, t: ttnn.Tensor) -> torch.Tensor:
        """Row-split device rows -> [n, C] in refiner token order."""
        flat = rs_download(self.layout, t).float()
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
        self.row_weights = RowWeightBuffers()
        self.layers = ModuleList(RefinerLayer(layout, i, self.row_weights) for i in range(num_layers))
        self.post_adapter = PostAdapter(layout, width=HIDDEN)
        self.rope_bands = None  # the checkpoint's pre_adapter.rope.bands, for RefinerSequence

    def set_low_precision(self) -> None:
        """The refiner's lossy configuration: the layers' linears at LoFi (fp32 accumulation kept) with bfloat8_b
        weights, the window attention at LoFi with bfloat8_b K / V. Norms, RoPE, residual (fp32) and the adapters stay
        as they are."""
        assert not self.row_weights.shards, "before the first forward: it converts the TP shards"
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
                    w = ttnn.typecast(lin.weight.data, ttnn.bfloat8_b)
                    lin.weight.dtype = ttnn.bfloat8_b
                    lin.weight.data = w
            att.sdpa_compute = sdpa_cfg
            att.kv8 = True
        logger.info("refiner DiT: low-precision configuration (LoFi, bf8 weights, bf8 attention K / V)")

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
        out = self.pre_adapter.text_embedder(seq.upload(x), dtype=ttnn.float32)
        rows = ttnn.multiply(out, seq.masks[2])
        ttnn.deallocate(out)
        return rows

    def forward(self, seq: RefinerSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor) -> torch.Tensor:
        """video_tokens [T*H*W, 48] host fp32 in raster (t, h, w) order -> velocity [T*H*W, 48] fp32 on host."""
        self.row_weights.prepare(self.layers)
        v = self.pre_adapter.video_embedder(seq.upload_video(video_tokens, self.pre_adapter.channels[0]),
                                            dtype=ttnn.float32)  # fmt: skip
        h = to_bf16(ttnn.add(ttnn.multiply(v, seq.masks[0]), text_rows))  # x.to(params_dtype) after the adapter
        ss = None
        for layer in self.layers:
            h, ss = layer(h, ss, seq)
        ttnn.deallocate(ss)
        return seq.download_video(self.post_adapter(h, seq.masks), 48)
