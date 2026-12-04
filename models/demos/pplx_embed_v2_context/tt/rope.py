# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Partial, interleaved multimodal RoPE (HF `Qwen3_5TextRotaryEmbedding` + `apply_rotary_pos_emb`).

Qwen3.5 rotates only the first `rotary_dim = head_dim * partial_rotary_factor` (64 of 256) channels
of q/k, rotate-half style. Each of the rotary_dim/2 = 32 frequencies takes its position from one of
three axes (temporal, height, width); with `mrope_section = [11, 11, 10]` interleaved, frequency f
uses axis 1 (H) when f % 3 == 1 and f < 33, axis 2 (W) when f % 3 == 2 and f < 30, else axis 0 (T).
For text-only inputs all three axes carry the same position, so this reduces to 1-D RoPE.

Setup (host, once): fp32 cos/sin tables `table[p, j] = cos(p * inv_freq[j % 32])` for
p < max_positions, computed with HF's exact fp32 arithmetic, stored bfloat16 ROW_MAJOR on device;
per-axis 0/1 channel masks.

`RotaryEmbedding.forward(position_ids)`
  input : position_ids, ttnn uint32 [3, N] ROW_MAJOR on device (axis-major: T, H, W rows), or [1, N] when the three
          axes are identical (text; one gather),
          N = B * S_pad in the packed row order.
  output: (cos, sin), each ttnn [1, 1, N, rotary_dim] TILE bfloat16. Per channel the value is
          gathered from the axis that owns its frequency (device gather + mask + sum, no host op).

`apply_rotary(x, cos, sin, rotary_dim)`
  input : x [1, H, N, head_dim] TILE, cos/sin from forward.
  output: same shape/dtype as x; channels [0, rotary_dim) rotated, the rest passed through.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import TextConfig


def inv_freq(cfg: TextConfig) -> torch.Tensor:
    """HF `compute_default_rope_parameters` (fp32)."""
    dim = cfg.rotary_dim
    return 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))


def mrope_axis_of_frequency(cfg: TextConfig) -> torch.Tensor:
    """[rotary_dim/2] int: which position axis drives each frequency (HF `apply_interleaved_mrope`)."""
    n = cfg.rotary_dim // 2
    axis = torch.zeros(n, dtype=torch.long)
    for dim, offset in ((1, 1), (2, 2)):
        axis[slice(offset, cfg.mrope_section[dim] * 3, 3)] = dim
    return axis


def rope_tables(cfg: TextConfig, max_positions: int) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 [max_positions, rotary_dim] cos/sin tables, same arithmetic as HF (fp32 product, cat)."""
    pos = torch.arange(max_positions, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq(cfg)[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def reference_cos_sin(cfg: TextConfig, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference for [3, B, S] positions -> cos/sin [B, S, rotary_dim] (test helper)."""
    freqs = position_ids[..., None].float() * inv_freq(cfg)  # [3, B, S, rd/2]
    axis = mrope_axis_of_frequency(cfg)
    f = freqs[0].clone()
    for a in (1, 2):
        f[..., axis == a] = freqs[a][..., axis == a]
    emb = torch.cat((f, f), dim=-1)
    return emb.cos(), emb.sin()


@dataclass
class RotaryEmbeddingConfig:
    cos_table: LazyWeight
    sin_table: LazyWeight
    axis_masks: LazyWeight
    rotary_dim: int
    max_positions: int
    # attn: when set, forward returns head_dim-wide cos / signed sin in the permuted channel order
    # (widen_cos_sin(..., signed_sin=True)), built once per forward for all FastGatedAttention layers.
    wide_head_dim: int | None = None


class RotaryEmbedding(LightweightModule):
    def __init__(self, config: RotaryEmbeddingConfig):
        super().__init__()
        self.config = config
        self._loaded = False

    @classmethod
    def from_config(cls, cfg: TextConfig, device, max_positions: int | None = None) -> "RotaryEmbedding":
        max_positions = max_positions or cfg.max_position_embeddings
        cos, sin = rope_tables(cfg, max_positions)
        axis = mrope_axis_of_frequency(cfg)
        axis64 = torch.cat((axis, axis))
        masks = torch.stack([(axis64 == a).float() for a in range(3)]).reshape(3, 1, cfg.rotary_dim)

        def table(t):
            return LazyWeight(
                source=t.reshape(1, 1, max_positions, cfg.rotary_dim),
                dtype=ttnn.bfloat16,
                device=device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        return cls(
            RotaryEmbeddingConfig(
                cos_table=table(cos),
                sin_table=table(sin),
                axis_masks=LazyWeight(
                    source=masks,
                    dtype=ttnn.bfloat16,
                    device=device,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                rotary_dim=cfg.rotary_dim,
                max_positions=max_positions,
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.cos_table = self.config.cos_table.get_device_weight()
            self.sin_table = self.config.sin_table.get_device_weight()
            self.axis_masks = self.config.axis_masks.get_device_weight()
            self._loaded = True

    def _gather(self, position_ids: ttnn.Tensor, table: ttnn.Tensor) -> ttnn.Tensor:
        n = position_ids.shape[-1]
        if position_ids.shape[0] == 1:
            #: one axis row = all three axes identical (text_model.build_text_inputs), so every
            # channel reads the same position: one gather, no axis select / sum
            out = ttnn.embedding(position_ids, table, layout=ttnn.TILE_LAYOUT)  # [1, N, rd]
            return ttnn.reshape(out, (1, 1, n, self.config.rotary_dim))
        per_axis = ttnn.embedding(position_ids, table, layout=ttnn.TILE_LAYOUT)  # [3, N, rd]
        masked = ttnn.multiply(per_axis, self.axis_masks)  # keep each channel's own axis
        ttnn.deallocate(per_axis)
        out = ttnn.sum(masked, dim=0, keepdim=True)  # exactly one non-zero term per channel
        ttnn.deallocate(masked)
        return ttnn.reshape(out, (1, 1, n, self.config.rotary_dim))

    def forward(self, position_ids: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        self.load_device_weights()
        cos, sin = self._gather(position_ids, self.cos_table), self._gather(position_ids, self.sin_table)
        if self.config.wide_head_dim:
            wcos, wsin = widen_cos_sin(cos, sin, self.config.wide_head_dim, signed_sin=True)
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
            return wcos, wsin
        return cos, sin


def apply_rotary(x: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor, rotary_dim: int) -> ttnn.Tensor:
    """x * cos + rotate_half(x) * sin on the first rotary_dim channels; remaining channels unchanged."""
    b, h, n, d = x.shape
    half = rotary_dim // 2
    x1 = ttnn.slice(x, (0, 0, 0, 0), (b, h, n, half))
    x2 = ttnn.slice(x, (0, 0, 0, half), (b, h, n, rotary_dim))
    x_rot = ttnn.slice(x, (0, 0, 0, 0), (b, h, n, rotary_dim))
    neg_x2 = ttnn.neg(x2)
    rotated = ttnn.concat([neg_x2, x1], dim=-1)
    ttnn.deallocate(neg_x2)
    ttnn.deallocate(x1)
    ttnn.deallocate(x2)
    a = ttnn.multiply(x_rot, cos)
    ttnn.deallocate(x_rot)
    bsin = ttnn.multiply(rotated, sin)
    ttnn.deallocate(rotated)
    embedded = ttnn.add(a, bsin)
    ttnn.deallocate(a)
    ttnn.deallocate(bsin)
    if rotary_dim == d:
        return embedded
    x_pass = ttnn.slice(x, (0, 0, 0, rotary_dim), (b, h, n, d))
    out = ttnn.concat([embedded, x_pass], dim=-1)
    ttnn.deallocate(embedded)
    ttnn.deallocate(x_pass)
    return out


# ---- full-width ("wide") RoPE for the fast attention path ----------------------------------------
# The 64 rotary channels of a head are rotate-half pairs (i, i + 32), i < 32. Permuting the head's
# channels (the same permutation for q and k, applied to the q/k projection rows and the q/k norm
# weights, which leaves q.k unchanged) to put old channel 32 + i at 128 + i makes the pairs (j, j + 128),
# i.e. a full-width rotate-half over head_dim = 256. With cos = 1 and sin = 0 on the pass-through
# channels, one rotary_embedding_hf over the whole head is exactly the partial RoPE.
#   new [0, 32) = old [0, 32); new [32, 128) = old [64, 160); new [128, 160) = old [32, 64);
#   new [160, 256) = old [160, 256)


def wide_rope_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """new channel j <- old channel perm[j] (one head)."""
    half, mid = rotary_dim // 2, head_dim // 2
    if head_dim < 2 * rotary_dim or half > mid:
        raise ValueError("wide RoPE permutation needs head_dim >= 2 * rotary_dim")
    rot_lo = torch.arange(0, half)
    rot_hi = torch.arange(half, rotary_dim)
    passes = torch.arange(rotary_dim, head_dim)
    n_first = mid - half  # pass channels placed between the two rotary halves
    return torch.cat([rot_lo, passes[:n_first], rot_hi, passes[n_first:]])


def widen_cos_sin(
    cos: ttnn.Tensor, sin: ttnn.Tensor, head_dim: int, signed_sin: bool = False
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """[1, 1, N, rotary_dim] cos/sin (cat(freqs, freqs) layout) -> [1, 1, N, head_dim] in the permuted
    channel order of wide_rope_permutation (cos 1 / sin 0 on pass-through channels). signed_sin: sin is
    negated on the first half of the head (the -x2 of rotate-half), for tt/qk_norm_rope.py."""
    n, rd = cos.shape[-2], cos.shape[-1]
    half, mid = rd // 2, head_dim // 2
    gap = mid - half
    # (minimal edit,: the pass-through fill comes from ttnn.pad (device op) instead of
    # ttnn.full ones / zeros tensors: ttnn.full wrote from host for small N, which broke the metal trace capture for
    # those shapes.
    pad = [(0, 0), (0, 0), (0, 0), (0, gap)]
    out = []
    for t, fill, neg in ((cos, 1.0, False), (sin, 0.0, signed_sin)):
        lo = ttnn.slice(t, (0, 0, 0, 0), (1, 1, n, half))
        if neg:
            lo_pos = lo
            lo = ttnn.neg(lo_pos)
            ttnn.deallocate(lo_pos)
        hi = ttnn.slice(t, (0, 0, 0, half), (1, 1, n, rd))
        lo_p = ttnn.pad(lo, pad, value=fill)
        hi_p = ttnn.pad(hi, pad, value=fill)
        ttnn.deallocate(lo)
        ttnn.deallocate(hi)
        out.append(ttnn.concat([lo_p, hi_p], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(lo_p)
        ttnn.deallocate(hi_p)
    return out[0], out[1]


def narrow_cos_sin(cos: ttnn.Tensor, sin: ttnn.Tensor, rotary_dim: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """Inverse of widen_cos_sin(..., signed_sin=True): head_dim-wide permuted cos / signed sin ->
    [1, 1, N, rotary_dim] cat(freqs, freqs) cos/sin (for the unpermuted GatedAttention paths)."""
    n, d = cos.shape[-2], cos.shape[-1]
    half, mid = rotary_dim // 2, d // 2
    out = []
    for t, neg in ((cos, False), (sin, True)):
        lo = ttnn.slice(t, (0, 0, 0, 0), (1, 1, n, half))
        hi = ttnn.slice(t, (0, 0, 0, mid), (1, 1, n, mid + half))
        if neg:
            lo_neg = lo
            lo = ttnn.neg(lo_neg)
            ttnn.deallocate(lo_neg)
        out.append(ttnn.concat([lo, hi], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(lo)
        ttnn.deallocate(hi)
    return out[0], out[1]
