# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner DiT modules (SandAI-org/MAGI-2-preview @ f68a0f9, `inference/model/magi2_refiner.py`): attention
(GQA 32:8, 3D block-window attention on `sparse_ring_sdpa`, output gate), dense swiglu7 MLP, one transformer layer.
The adapters are the preview's (`transformer_magi2.PreAdapter` / `PostAdapter` with width 4096).

Rows are the device rows of `ops_magi2.RefinerWindowLayout` (each 8x4x4 window in two 64-token blocks, the text tail in
its own blocks, zero padding rows), sharded over the sequence-parallel axis; every op except attention is per row, so
the whole layer runs in that order. Heads over the tensor-parallel axis: 8 q and 2 kv heads per device.

Precision follows the reference: attention input and output bf16, q / k norm and RoPE fp32, the MLP's output rounded
to bf16 then added in fp32; the residual is fp32 from layer 0's MLP on (bf16 + fp32 in torch).
"""

from __future__ import annotations

import math
import os

import torch
from loguru import logger

import ttnn

from ....layers.module import Module, ModuleList
from .layers_magi2 import (
    MagiLinear,
    MeshLayout,
    MultiModalityRMSNorm,
    PartialRope,
    deinterleave_perm,
    fourier_rope_table,
    head_gate_expand,
    hifi4,
    merge_heads,
    modality_masks,
    sdpa_setup,
    split_heads,
    swiglu7,
    to_bf16,
    to_f32,
)
from .ops_magi2 import SPARSE_BLOCK, RefinerWindowLayout, refiner_window_attention
from .reference_magi2 import RefinerWindowGeometry

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 4096, 128, 32, 8
INTERMEDIATE = int(HIDDEN * 4 * 2 / 3) // 4 * 4  # 10920
MM_LAYERS = (0, 1, 28, 29)
NUM_LAYERS = 30
# configs/magi2_refiner.json attn_config: 8x4x4 window blocks, grid mode, radius 2 on each axis.
BLOCK_SIZES, RADIUS = (8, 4, 4), (2, 2, 2)
HEADS_PER_CALL = 4  # q heads per sparse_ring_sdpa call (RefinerAttention default); the routing is uploaded for that many
WORKER_GRID = (8, 8)  # stage 1c: heads x blocks per shard must split evenly over the SDPA worker cores


class RefinerAttention(Module):
    def __init__(self, layout: MeshLayout, *, num_modality: int, k_chunk: int, worker=None, heads_per_call: int = 4):
        """`heads_per_call`: q heads per sparse_ring_sdpa call (its routing must be uploaded for that many heads);
        stage 1b validated the op with 4."""
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.heads_per_call = heads_per_call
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
        expand = head_gate_expand(self.linear_g.local_out, HEAD_DIM, layout)
        self.gate_expand = ttnn.slice(expand, [0, 0, 0, 0], [1, 1, self.linear_g.local_out, self.hq * HEAD_DIM])
        self.program_config, self.sdpa_compute, self.ccl_offset = sdpa_setup(
            dev, q_chunk=SPARSE_BLOCK, k_chunk=k_chunk, reserve="column", worker=worker
        )
        self.compute = hifi4(dev)

    def forward(self, x, rope: PartialRope, masks, routing: dict, logical_n: int) -> ttnn.Tensor:
        """x [1, 1, R, 4096] (fp32 or bf16 residual) -> [1, 1, R, 4096] bf16."""
        m = masks if self.num_modality > 1 else None
        x = to_bf16(self.pre_norm(x, m))
        g = self.linear_g(x, m)
        qkv = self.linear_qkv(x, m)
        r = qkv.shape[2]
        wq, wk = self.hq * HEAD_DIM, self.hkv * HEAD_DIM
        q = split_heads(ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, r, wq]), self.hq, HEAD_DIM)
        k = split_heads(ttnn.slice(qkv, [0, 0, 0, wq], [1, 1, r, wq + wk]), self.hkv, HEAD_DIM)
        v = split_heads(ttnn.slice(qkv, [0, 0, 0, wq + wk], [1, 1, r, wq + 2 * wk]), self.hkv, HEAD_DIM)
        q = to_bf16(rope(self.q_norm(q, m)))
        k = to_bf16(rope(self.k_norm(k, m)))
        hc, group = self.heads_per_call, self.hq // self.hkv
        outs = []
        for a in range(0, self.hq, hc):
            qa = ttnn.slice(q, [0, a, 0, 0], [1, a + hc, r, HEAD_DIM]) if hc < self.hq else q
            ka, va = (ttnn.slice(t, [0, a // group, 0, 0], [1, (a + hc) // group, r, HEAD_DIM]) if hc < self.hq else t
                      for t in (k, v))  # fmt: skip
            outs.append(refiner_window_attention(
                qa, ka, va, routing, ccl_manager=self.layout.ccl_manager, sp_axis=self.layout.sp_axis,
                logical_n=logical_n, program_config=self.program_config, compute_kernel_config=self.sdpa_compute,
                ccl_core_grid_offset=self.ccl_offset,
            ))  # fmt: skip
        out = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)
        gate = ttnn.matmul(g, self.gate_expand, dtype=ttnn.float32, compute_kernel_config=self.compute)
        out = to_bf16(ttnn.multiply(to_f32(merge_heads(out)), ttnn.sigmoid(gate)))
        return to_bf16(self.layout.all_reduce(self.linear_proj(out, m)))


class RefinerMLP(Module):
    """swiglu7 MLP, intermediate 10920 (2730 per device, zero-padded to 2752)."""

    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=layout.mesh_device)
        self.up_gate_proj = MagiLinear(HIDDEN, 2 * INTERMEDIATE, layout=layout, mode="col", num_modality=num_modality,
                                       segments=[INTERMEDIATE] * 2, out_perm=deinterleave_perm(2 * INTERMEDIATE))  # fmt: skip
        self.down_proj = MagiLinear(INTERMEDIATE, HIDDEN, layout=layout, mode="row", num_modality=num_modality)

    def forward(self, x, masks) -> ttnn.Tensor:
        """-> [1, 1, R, 4096] fp32 holding bf16 values (the reference's down_proj(..).to(float32))."""
        m = masks if self.num_modality > 1 else None
        x = to_bf16(self.pre_norm(x, m))
        h = self.up_gate_proj(x, m)
        half = h.shape[-1] // 2
        g = ttnn.slice(h, [0, 0, 0, 0], [1, 1, h.shape[2], half])
        u = ttnn.slice(h, [0, 0, 0, half], [1, 1, h.shape[2], 2 * half])
        h = to_bf16(swiglu7(to_bf16(g), to_bf16(u)))
        return to_f32(to_bf16(self.layout.all_reduce(self.down_proj(h, m))))


class RefinerLayer(Module):
    """`TransformerLayer` (no post norms): h += attention(h); h += mlp(h)."""

    def __init__(self, layout: MeshLayout, layer_idx: int, *, k_chunk: int, worker=None):
        super().__init__()
        nm = 3 if layer_idx in MM_LAYERS else 1
        self.attention = RefinerAttention(layout, num_modality=nm, k_chunk=k_chunk, worker=worker)
        self.mlp = RefinerMLP(layout, num_modality=nm)

    def forward(self, x, rope, masks, routing, logical_n) -> ttnn.Tensor:
        """x [1, 1, R, 4096] bf16 (layer 0 input) or fp32 -> fp32."""
        attn = self.attention(x, rope, masks, routing, logical_n)
        h = ttnn.add(to_f32(x), to_f32(attn))
        if x.dtype == ttnn.bfloat16:  # bf16 + bf16 stays bf16 in torch
            h = to_f32(to_bf16(h))
        return ttnn.add(h, self.mlp(h, masks))


# ---------------------------------------------------------------- whole model


def _coords(shape, ref_shape, offset_thw=(0, 0, 0)) -> torch.Tensor:
    """`refiner_data_proxy.get_coords`: rows (t, h, w, T, H, W, ref_T, ref_H, ref_W) over a (T, H, W) grid, fp32."""
    rng = [torch.arange(n, dtype=torch.float32) + o for n, o in zip(shape, offset_thw)]
    grid = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref_shape], dtype=torch.float32).expand(grid.shape[0], -1)
    return torch.cat([grid, meta], dim=-1)


class RefinerSequence:
    """Host-side geometry of one refiner sequence as `Magi2RefinerDataProxy.process_input` packs it with the shipped
    config (patch 1, no audio tokens, no reference tokens): video tokens reordered into 8x4x4 window blocks, then the
    text tokens; device rows from `RefinerWindowLayout` (two 64-token blocks per window, text in its own blocks).
    Holds the device RoPE tables, modality masks and the attention block mask, which only depend on the shape."""

    def __init__(self, layout: MeshLayout, video_thw: tuple[int, int, int], n_text: int,
                 rope_bands: torch.Tensor | None = None):  # fmt: skip
        self.layout, self.video_thw, self.n_text = layout, tuple(video_thw), n_text
        g = RefinerWindowGeometry(self.video_thw, BLOCK_SIZES, RADIUS, n_text)
        self.geometry = g
        natural = RefinerWindowLayout(g, layout.sp).bps
        self.rows = RefinerWindowLayout(g, layout.sp, blocks_per_shard=8 * math.ceil(natural / 8))
        self.n_video, self.n = g.n_video, g.n_tokens
        self.video_order = g.video_order()  # refiner token i (< n_video) -> raster (t, h, w) video index
        tor = self.rows.token_of_row
        self.real = tor >= 0
        self.real_rows = torch.nonzero(self.real).squeeze(1)
        self.row_token = tor[self.real]
        # spatial_rope_interpolation "extra": the reference grid is the video's own; text at t = -n_text ... -1.
        coords = torch.cat([
            _coords(self.video_thw, self.video_thw)[self.video_order],
            _coords((n_text, 1, 1), (1, 1, 1), offset_thw=(-n_text, 0, 0)),
        ])  # fmt: skip
        self.rope = PartialRope(self.to_rows(fourier_rope_table(coords, HEAD_DIM, rope_bands)), HEAD_DIM, layout)
        modality = torch.tensor([0] * self.n_video + [2] * n_text)
        row_modality = torch.full((self.rows.padded_len,), -1)
        row_modality[self.real] = modality[self.row_token]
        self.masks = modality_masks(row_modality, layout, extras=False)  # the preview's fused paths not validated here
        self.routing = self.rows.upload(layout.mesh_device, HEADS_PER_CALL, layout.sp_axis)
        from ..minimax_h3.attention_minimax_h3 import vsa_k_chunk_size

        self.k_chunk = vsa_k_chunk_size(self.rows.rows_per_shard)

    def to_rows(self, x: torch.Tensor) -> torch.Tensor:
        """[n, C] in refiner token order -> [padded_len, C] in device row order (zeros at pad rows)."""
        out = torch.zeros(self.rows.padded_len, x.shape[-1], dtype=torch.float32)
        out[self.real_rows] = x[self.row_token].float()
        return out

    def to_device(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        return self.layout.rows(self.to_rows(x).view(1, 1, self.rows.padded_len, -1), dtype=dtype)

    def to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        """Device rows -> [n, C] in refiner token order."""
        flat = self.layout.rows_to_torch(x).float().view(self.rows.padded_len, -1)
        out = torch.zeros(self.n, flat.shape[-1])
        out[self.row_token] = flat[self.real_rows]
        return out


class Magi2RefinerTransformer(Module):
    """`magi2_refiner.Transformer`: PreAdapter (video / audio / text embedders to 4096; no time input), 30 dense
    layers with 3D block-window attention, PostAdapter. One call runs one sequence (CFG cond and uncond are separate
    calls). State dict keys are the checkpoint's (`pre_adapter.*`, `block.layers.N.*`, `post_adapter.*`)."""

    CACHE_MARKER = "magi2_refiner_cache_complete"

    def __init__(self, layout: MeshLayout, *, num_layers: int = NUM_LAYERS, k_chunk: int = 256):
        super().__init__()
        from .transformer_magi2 import PostAdapter, PreAdapter

        self.layout = layout
        self.pre_adapter = PreAdapter(layout, width=HIDDEN)
        self.layers = ModuleList(RefinerLayer(layout, i, k_chunk=k_chunk, worker=WORKER_GRID) for i in range(num_layers))
        self.post_adapter = PostAdapter(layout, width=HIDDEN)
        self.k_chunk = k_chunk
        self.rope_bands = None  # the checkpoint's pre_adapter.rope.bands, for RefinerSequence

    def sequence(self, video_thw: tuple[int, int, int], n_text: int) -> RefinerSequence:
        return RefinerSequence(self.layout, video_thw, n_text, rope_bands=self.rope_bands)

    def _set_k_chunk(self, k_chunk: int) -> None:
        """The SDPA K chunk follows the rows per device (`vsa_k_chunk_size`)."""
        if k_chunk == self.k_chunk:
            return
        for layer in self.layers:
            attn = layer.attention
            attn.program_config, attn.sdpa_compute, attn.ccl_offset = sdpa_setup(
                self.layout.mesh_device, q_chunk=SPARSE_BLOCK, k_chunk=k_chunk, reserve="column", worker=WORKER_GRID
            )
        self.k_chunk = k_chunk

    def _groups(self) -> list[tuple[str, Module]]:
        groups = [("pre_adapter.", self.pre_adapter), ("post_adapter.", self.post_adapter)]
        return groups + [(f"block.layers.{i}.", layer) for i, layer in enumerate(self.layers)]

    def _set_bands(self, bands: torch.Tensor) -> None:
        self.rope_bands = bands.float().clone()
        default = 1.0 / (10000.0 ** (torch.arange(HEAD_DIM // 8).float() / (HEAD_DIM // 8)))
        diff = (self.rope_bands - default).abs().max().item() if self.rope_bands.shape == default.shape else -1
        logger.info(f"refiner rope.bands {tuple(self.rope_bands.shape)}, max |diff| to default {diff:.3g}")

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """Safetensors checkpoint directory (`refiner/`, 13 GB), one submodule at a time."""
        from safetensors import safe_open

        from .transformer_magi2 import _safetensors_weight_map

        weight_map = _safetensors_weight_map(checkpoint_dir)
        used = set()
        for prefix, module in self._groups():
            keys = [k for k in weight_map if k.startswith(prefix)]
            state = {}
            for path in sorted({weight_map[k] for k in keys}):
                with safe_open(path, framework="pt") as f:
                    state.update({k[len(prefix) :]: f.get_tensor(k) for k in keys if weight_map[k] == path})
            if "rope.bands" in state:
                self._set_bands(state["rope.bands"])
            module.load_torch_state_dict(state)
            used.update(keys)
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
            self._set_bands(bands)
        self._mark_loaded()

    def prepare_text(self, seq: RefinerSequence, text_feat: torch.Tensor) -> ttnn.Tensor:
        """Text rows of the PreAdapter output (fp32 [1, 1, padded, 4096], zero on other rows), once per prompt."""
        x = torch.zeros(seq.n, self.pre_adapter.channels[2])
        x[seq.n_video :, : text_feat.shape[-1]] = text_feat.float()
        out = self.pre_adapter.text_embedder(seq.to_device(x), dtype=ttnn.float32)
        return ttnn.multiply(out, seq.masks[2])

    def forward(self, seq: RefinerSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor) -> torch.Tensor:
        """video_tokens [T*H*W, 48] host fp32 in raster (t, h, w) order -> velocity [T*H*W, 48] fp32 on host."""
        self._set_k_chunk(seq.k_chunk)
        nv = seq.n_video
        x = torch.zeros(seq.n, self.pre_adapter.channels[0])
        x[:nv, : video_tokens.shape[-1]] = video_tokens.float()[seq.video_order]
        v = self.pre_adapter.video_embedder(seq.to_device(x), dtype=ttnn.float32)
        h = to_bf16(ttnn.add(ttnn.multiply(v, seq.masks[0]), text_rows))  # x.to(params_dtype) after the adapter
        for layer in self.layers:
            h = layer(h, seq.rope, seq.masks, seq.routing, seq.rows.padded_len)
        out = seq.to_host(self.post_adapter(h, seq.masks))
        video = torch.empty(nv, 48)
        video[seq.video_order] = out[:nv, :48]
        return video
