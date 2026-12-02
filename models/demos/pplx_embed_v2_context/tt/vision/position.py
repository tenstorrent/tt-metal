# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Vision position encodings: interpolated learned position embedding and 2D rotary embedding.

Both gather rows of fp32 tables on device. ttnn.embedding only accepts bfloat16 tables, so each
fp32 table T is stored as a pair hi = bf16(T), lo = bf16(T - hi); hi + lo summed in fp32 reproduces T
to about 2^-16 relative (`split_hi_lo`).

`InterpolatedPosEmbed` (HF `fast_pos_embed_interpolate`):
  forward(pos_idx, pos_w) -> [1, 1, N, 768] float32 = sum_k table[pos_idx[k]] * pos_w[k]
  pos_idx: 4 x uint32 [1, N] ROW_MAJOR; pos_w: 4 x float32 [1, 1, N, 1] TILE (VisionInputs).

`VisionRotaryEmbedding` (HF `Qwen3_5VisionRotaryEmbedding` + cat((f, f)).cos()/.sin()):
  channel j of the 64 (head_dim) uses frequency inv_freq[j % 16] and the patch row for j % 32 < 16,
  the column otherwise. Tables (setup, fp32 like HF): row_cos[p, j] = cos(p * inv_freq[j % 16]) on
  row channels, 0 on column channels (col_cos symmetric), same for sin.
  forward(rot_row, rot_col) -> (cos, sin), each [1, 1, N, 64] float32 = row_tab[row] + col_tab[col]
  (exactly one non-zero term per channel). rot_row / rot_col: uint32 [1, N] ROW_MAJOR.
  `apply_rotary` from tt/rope.py rotates q / k (rotate-half over the full head_dim).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionConfig
from models.demos.pplx_embed_v2_context.tt.weights import cache_name

DEFAULT_MAX_SIDE = 2048  # rotary table rows (grid side in patches); max_pixels 1.8M allows <= 1186 at ratio 200


def split_hi_lo(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = t.float()
    hi = t.to(torch.bfloat16).float()
    return hi, (t - hi)


def _table(t: torch.Tensor, device, cache_dir, name) -> LazyWeight:
    rows, cols = t.shape
    return LazyWeight(
        source=t.reshape(1, 1, rows, cols).contiguous(),
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_dir_weight_name=cache_name(cache_dir, name),
    )


def _gather_f32(idx: ttnn.Tensor, table: ttnn.Tensor, width: int) -> ttnn.Tensor:
    n = idx.shape[-1]
    g = ttnn.embedding(idx, table, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [1, N, width]
    g32 = ttnn.typecast(g, ttnn.float32)
    ttnn.deallocate(g)
    return ttnn.reshape(g32, (1, 1, n, width))


def _gather_hi_lo(idx: ttnn.Tensor, hi: ttnn.Tensor, lo: ttnn.Tensor, width: int) -> ttnn.Tensor:
    a = _gather_f32(idx, hi, width)
    b = _gather_f32(idx, lo, width)
    out = ttnn.add(a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    return out


@dataclass
class PosEmbedConfig:
    table_hi: LazyWeight
    table_lo: LazyWeight
    hidden_size: int


class InterpolatedPosEmbed(LightweightModule):
    def __init__(self, config: PosEmbedConfig):
        super().__init__()
        self.config = config
        self._loaded = False

    @classmethod
    def from_weight(cls, weight: torch.Tensor, device, cache_dir=None) -> "InterpolatedPosEmbed":
        """weight: `pos_embed.weight` [num_position_embeddings, hidden] fp32."""
        hi, lo = split_hi_lo(weight)
        return cls(
            PosEmbedConfig(
                table_hi=_table(hi, device, cache_dir, "vision.pos_embed.hi"),
                table_lo=_table(lo, device, cache_dir, "vision.pos_embed.lo"),
                hidden_size=weight.shape[1],
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.hi = self.config.table_hi.get_device_weight()
            self.lo = self.config.table_lo.get_device_weight()
            self._loaded = True

    def forward(self, pos_idx, pos_w) -> ttnn.Tensor:
        self.load_device_weights()
        dram = ttnn.DRAM_MEMORY_CONFIG
        acc = None
        for idx, w in zip(pos_idx, pos_w):
            corner = _gather_hi_lo(idx, self.hi, self.lo, self.config.hidden_size)
            term = ttnn.multiply(corner, w, memory_config=dram)
            ttnn.deallocate(corner)
            if acc is None:
                acc = term
            else:
                s = ttnn.add(acc, term, memory_config=dram)
                ttnn.deallocate(acc)
                ttnn.deallocate(term)
                acc = s
        return acc


def rotary_tables(cfg: VisionConfig, max_side: int) -> dict[str, torch.Tensor]:
    """fp32 [max_side, head_dim] row/col-masked cos/sin tables (HF arithmetic: fp32 p * inv_freq)."""
    nf = cfg.rotary_freqs
    dim = 2 * nf  # Qwen3_5VisionRotaryEmbedding(dim = head_dim // 2)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = torch.arange(max_side, dtype=torch.float32)[:, None] * inv_freq[None, :]  # [P, nf]
    zeros = torch.zeros_like(freqs)
    row_f = torch.cat((freqs, zeros, freqs, zeros), dim=-1)  # channel layout: row, col, row, col
    col_f = torch.cat((zeros, freqs, zeros, freqs), dim=-1)
    row_mask = torch.cat((torch.ones(nf), torch.zeros(nf), torch.ones(nf), torch.zeros(nf)))
    col_mask = 1.0 - row_mask
    return {
        "row_cos": row_f.cos() * row_mask,
        "row_sin": row_f.sin() * row_mask,
        "col_cos": col_f.cos() * col_mask,
        "col_sin": col_f.sin() * col_mask,
    }


@dataclass
class VisionRotaryConfig:
    tables: dict  # name -> (hi LazyWeight, lo LazyWeight)
    head_dim: int
    max_side: int


class VisionRotaryEmbedding(LightweightModule):
    def __init__(self, config: VisionRotaryConfig):
        super().__init__()
        self.config = config
        self._loaded = False

    @classmethod
    def from_config(cls, cfg: VisionConfig, device, max_side: int = DEFAULT_MAX_SIDE) -> "VisionRotaryEmbedding":
        tabs = {}
        for name, t in rotary_tables(cfg, max_side).items():
            hi, lo = split_hi_lo(t)
            tabs[name] = (_table(hi, device, None, ""), _table(lo, device, None, ""))
        return cls(VisionRotaryConfig(tables=tabs, head_dim=cfg.head_dim, max_side=max_side))

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.tabs = {k: (h.get_device_weight(), l.get_device_weight()) for k, (h, l) in self.config.tables.items()}
            self._loaded = True

    def _one(self, rot_row, rot_col, kind: str) -> ttnn.Tensor:
        d = self.config.head_dim
        r = _gather_hi_lo(rot_row, *self.tabs[f"row_{kind}"], d)
        c = _gather_hi_lo(rot_col, *self.tabs[f"col_{kind}"], d)
        out = ttnn.add(r, c, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(r)
        ttnn.deallocate(c)
        return out

    def forward(self, rot_row: ttnn.Tensor, rot_col: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        self.load_device_weights()
        return self._one(rot_row, rot_col, "cos"), self._one(rot_row, rot_col, "sin")
