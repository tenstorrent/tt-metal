# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side input preparation for the vision tower: grid-derived index tables, packing, upload.

Everything here runs before the device forward (like the text positions); the forward only reads
the uploaded tensors.

Packed patch layout (every vision module): images are stacked along rows, image i occupying rows
[offset_i, offset_i + s_pad_i) with s_pad_i = round_up(n_i, 32), n_i = t*h*w its patch count; rows
past n_i are padding (zero pixels, zero position weights, rotary position 0, masked as keys).
Patches inside an image keep the processor's order, in which every 4 consecutive patches form one
2x2 merge block, so the merger is a row reshape. Merged rows of image i are
[offset_i / 4, offset_i / 4 + s_pad_i / 4), the first n_i / 4 valid.

Index tables (same arithmetic as transformers.vision_utils, checked by tests/pcc/test_vision_inputs.py):
  pos_idx[k], pos_w[k], k = 0..3   bilinear corners of the 48x48 learned table
                                   (get_vision_bilinear_indices_and_weights)
  rot_row, rot_col                 (row, col) patch position for the 2D rotary (get_vision_position_ids)
  segments                         block-diagonal attention extents (get_vision_cu_seqlens)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import TILE, round_up
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionConfig

KEY_PAD_BIAS = -1e9


@dataclass(frozen=True)
class Segment:
    """One image's extent in the packed patch rows."""

    offset: int  # first row (multiple of 32)
    s_pad: int  # padded rows (multiple of 32)
    n: int  # valid patches


@dataclass
class VisionInputs:
    grid_thw: tuple[tuple[int, int, int], ...]
    segments: tuple[Segment, ...]
    n_pad: int  # total packed rows
    pixel_values: ttnn.Tensor  # [1, 1, n_pad, patch_dim] TILE
    pos_idx: tuple[ttnn.Tensor, ...]  # 4 x uint32 [1, n_pad] ROW_MAJOR
    pos_w: tuple[ttnn.Tensor, ...]  # 4 x float32 [1, 1, n_pad, 1] TILE
    rot_row: ttnn.Tensor  # uint32 [1, n_pad] ROW_MAJOR
    rot_col: ttnn.Tensor  # uint32 [1, n_pad] ROW_MAJOR
    key_bias: tuple[ttnn.Tensor | None, ...]  # per segment: float32 [1, 1, 1, s_pad] TILE (None if unpadded)

    @property
    def num_images(self) -> int:
        return len(self.segments)

    def deallocate(self) -> None:
        for t in (self.pixel_values, *self.pos_idx, *self.pos_w, self.rot_row, self.rot_col, *self.key_bias):
            if t is not None:
                ttnn.deallocate(t)


def bilinear_indices_and_weights(cfg: VisionConfig, t: int, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[4, t*h*w] corner indices into the learned table and fp32 weights, in merge-block patch order."""
    side, m = cfg.grid_per_side, cfg.spatial_merge_size
    h_grid = torch.linspace(0, side - 1, h)
    w_grid = torch.linspace(0, side - 1, w)
    h_floor, w_floor = h_grid.int(), w_grid.int()
    h_ceil = (h_floor + 1).clamp(max=side - 1)
    w_ceil = (w_floor + 1).clamp(max=side - 1)
    h_frac, w_frac = h_grid - h_floor, w_grid - w_floor
    hf, hc = h_floor * side, h_ceil * side
    idx = [
        (hf[:, None] + w_floor[None, :]).flatten(),
        (hf[:, None] + w_ceil[None, :]).flatten(),
        (hc[:, None] + w_floor[None, :]).flatten(),
        (hc[:, None] + w_ceil[None, :]).flatten(),
    ]
    wts = [
        ((1 - h_frac)[:, None] * (1 - w_frac)[None, :]).flatten(),
        ((1 - h_frac)[:, None] * w_frac[None, :]).flatten(),
        (h_frac[:, None] * (1 - w_frac)[None, :]).flatten(),
        (h_frac[:, None] * w_frac[None, :]).flatten(),
    ]
    h_idx = torch.arange(h).view(h // m, m)
    w_idx = torch.arange(w).view(w // m, m)
    reorder = (h_idx[:, :, None, None] * w + w_idx[None, None, :, :]).transpose(1, 2).flatten().repeat(t)
    return torch.stack([i[reorder] for i in idx]), torch.stack([x[reorder] for x in wts])


def rotary_positions(cfg: VisionConfig, t: int, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(row, col) patch coordinates [t*h*w] each, in merge-block patch order."""
    m = cfg.spatial_merge_size
    hpos = torch.arange(h).unsqueeze(1).expand(-1, w).reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
    wpos = torch.arange(w).unsqueeze(0).expand(h, -1).reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
    return hpos.repeat(t), wpos.repeat(t)


def plan_segments(grid_thw: torch.Tensor, cfg: VisionConfig, max_patches: int) -> tuple[Segment, ...]:
    segs, off = [], 0
    for t, h, w in grid_thw.tolist():
        if t != 1:
            raise ValueError("only still images (t == 1) are implemented; the model's image path asserts frames == 1")
        if h % cfg.spatial_merge_size or w % cfg.spatial_merge_size:
            raise ValueError(f"grid {h}x{w} is not divisible by the merge size")
        n = t * h * w
        s_pad = round_up(n, TILE)
        if s_pad > max_patches:
            raise ValueError(f"image with {n} patches exceeds the configured max_patches_per_image {max_patches}")
        segs.append(Segment(offset=off, s_pad=s_pad, n=n))
        off += s_pad
    return tuple(segs)


def build_vision_inputs(
    device,
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    cfg: VisionConfig,
    max_patches: int,
    max_side: int,
    pixel_dtype=ttnn.float32,
    always_bias: bool = False,
) -> VisionInputs:
    """pixel_values [sum n_i, patch_dim] (processor output), grid_thw [n_images, 3] -> device inputs.
    always_bias: a (zero) key bias for unpadded images too, so that every per-image field holds tensors."""
    grid_thw = grid_thw.long()
    segs = plan_segments(grid_thw, cfg, max_patches)
    total = sum(s.n for s in segs)
    if pixel_values.shape != (total, cfg.patch_dim):
        raise ValueError(f"pixel_values must be [{total}, {cfg.patch_dim}], got {tuple(pixel_values.shape)}")
    if int(grid_thw[:, 1:].max()) > max_side:
        raise ValueError(f"grid side {int(grid_thw[:, 1:].max())} exceeds the rotary table ({max_side})")
    n_pad = sum(s.s_pad for s in segs)
    pix = torch.zeros(n_pad, cfg.patch_dim, dtype=torch.float32)
    idx = torch.zeros(4, n_pad, dtype=torch.int32)
    wts = torch.zeros(4, n_pad, dtype=torch.float32)
    row = torch.zeros(n_pad, dtype=torch.int32)
    col = torch.zeros(n_pad, dtype=torch.int32)
    src = 0
    for s, (t, h, w) in zip(segs, grid_thw.tolist()):
        sl = slice(s.offset, s.offset + s.n)
        pix[sl] = pixel_values[src : src + s.n].float()
        src += s.n
        i4, w4 = bilinear_indices_and_weights(cfg, t, h, w)
        idx[:, sl], wts[:, sl] = i4.to(torch.int32), w4
        r, c = rotary_positions(cfg, t, h, w)
        row[sl], col[sl] = r.to(torch.int32), c.to(torch.int32)

    def up_idx(x):
        return ttnn.from_torch(x.reshape(1, n_pad), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    def up_tile(x, dtype=ttnn.float32):
        return ttnn.from_torch(
            x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    key_bias = []
    for s in segs:
        if s.n < s.s_pad or always_bias:
            b = torch.zeros(1, 1, 1, s.s_pad)
            b[..., s.n :] = KEY_PAD_BIAS
            key_bias.append(up_tile(b))
        else:
            key_bias.append(None)

    return VisionInputs(
        grid_thw=tuple(tuple(int(v) for v in g) for g in grid_thw.tolist()),
        segments=segs,
        n_pad=n_pad,
        pixel_values=up_tile(pix.reshape(1, 1, n_pad, cfg.patch_dim), pixel_dtype),
        pos_idx=tuple(up_idx(idx[k]) for k in range(4)),
        pos_w=tuple(up_tile(wts[k].reshape(1, 1, n_pad, 1)) for k in range(4)),
        rot_row=up_idx(row),
        rot_col=up_idx(col),
        key_bias=tuple(key_bias),
    )


def unpack_merged(x: torch.Tensor, segments: tuple[Segment, ...], merge_unit: int = 4) -> list[torch.Tensor]:
    """Host [1, 1, n_pad / 4, D] (or [n_pad / 4, D]) -> per-image valid merged tokens [n_i / 4, D]."""
    x = x.reshape(-1, x.shape[-1])
    return [x[s.offset // merge_unit : s.offset // merge_unit + s.n // merge_unit] for s in segments]


def unpack_patches(x: torch.Tensor, segments: tuple[Segment, ...]) -> torch.Tensor:
    """Host [1, 1, n_pad, D] -> concatenated valid patch rows [sum n_i, D] (HF's packed order)."""
    x = x.reshape(-1, x.shape[-1])
    return torch.cat([x[s.offset : s.offset + s.n] for s in segments])


def pack_patches(x: torch.Tensor, segments: tuple[Segment, ...]) -> torch.Tensor:
    """Host [sum n_i, D] (HF packed order) -> [1, 1, n_pad, D] with zero padding rows."""
    n_pad = sum(s.s_pad for s in segments)
    out = torch.zeros(n_pad, x.shape[-1], dtype=x.dtype)
    src = 0
    for s in segments:
        out[s.offset : s.offset + s.n] = x[src : src + s.n]
        src += s.n
    return out.reshape(1, 1, n_pad, x.shape[-1])
