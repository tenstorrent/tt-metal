# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The readable form of the host-side input preparation for the TT encoder, written as plain functions, for the tests.
The model builds the same values with `tt/host_fill.py`.

Each function reproduces one piece of `modeling_kimi_k3.py` in the form the device consumes, and
`test_host_prep.py` checks it against the reference module, then `tt/host_fill.py` against it. Nothing here imports the
reference or `transformers`.

  * `patches_to_rows`: the Conv2d patch embed as a matmul over flattened patches; `patch_rows` pads
    them with zero columns to `config.padded_patch_dim`.
  * `grid_pos_embeds`: the learned 64x64 table interpolated to the image grid (`host_fill.pos_embeds`) and the fixed
    sin-cos table over a chunk's frames (`host_fill.time_embeds`), as the reference adds them to a grid.
  * `rope_cos_sin` + `rotate_pairs`: the complex-multiply 2D RoPE as `x * cos + rotate(x) * sin`,
    the form `ttnn.experimental.rotary_embedding_llama` computes with a pair-swapping `trans_mat`.
  * `to_window_order` / `from_window_order`: the row order the device runs in. Each 2x2 merge window's
    patches are consecutive, windows in raster order; in a video chunk of t frames, a window's 4t rows
    are its four patches in frame 0, then frame 1, and so on. So the patch merger folds consecutive
    rows on each device, and averages the frames there, with no collective. Attention is non-causal and
    every other op works on each row alone, so the order changes nothing else as long as patches,
    position embeddings and RoPE tables share it.
  * `pad_rows`: padding to the device sequence length, the padded length of the grid's bucket.
  * `rope_tables`: `rope_cos_sin` repeated per frame, in window order and padded, as the device tables
    hold it.

`prepare_host_inputs` combines them for one image or one video chunk.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.experimental.kimi_k3_moonvit_v2.tt.host_fill import pos_embeds, time_embeds
from models.experimental.kimi_k3_moonvit_v2.tt.image_prep import check_pixel_values
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import MoonViTConfig


def patches_to_rows(pixel_values: torch.Tensor) -> torch.Tensor:
    """(L, C, p, p) -> (L, C*p*p), matching `proj.weight.reshape(hidden, C*p*p)`."""
    return pixel_values.reshape(pixel_values.shape[0], -1)


def patch_rows(config: MoonViTConfig, pixel_values: torch.Tensor) -> torch.Tensor:
    """(L, C, p, p) -> (L, padded_patch_dim): `patches_to_rows` with zero columns up to a whole tile."""
    rows = patches_to_rows(pixel_values)
    return F.pad(rows, (0, config.padded_patch_dim - rows.shape[-1]))


def grid_pos_embeds(config: MoonViTConfig, weight: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    """(t*h*w, hidden), frames in order, each in raster order: what the reference adds to a grid of t
    frames (`Learnable2DInterpPosEmbDivided_fixed`). One frame gets `pos_embeds` alone; t > 1 frames
    each get it plus their row of `time_embeds`, in float32 (the reference's bf16 + float32)."""
    pos = pos_embeds(weight, h, w, config.pos_emb_interpolation_mode)
    if t == 1:
        return pos
    time = time_embeds(pos.shape[-1], config.pos_emb_time)[:t]
    return (pos.float().unsqueeze(0) + time.unsqueeze(1)).flatten(end_dim=1)


def rope_cos_sin(config: MoonViTConfig, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(h*w, head_dim) fp32 cos and sin, each value repeated for the two lanes of its pair.

    `Rope2DPosEmbRepeated.get_freqs_cis` for one image: pair i of the head_dim/2 pairs rotates by
    x * freq[i // 2] for even i and y * freq[i // 2] for odd i, with x the column and y the row.
    """
    dim = config.head_dim
    freqs = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 4)[: dim // 4].float() / dim))  # (head_dim/4,)
    y, x = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    angles = torch.stack((torch.outer(x.flatten(), freqs), torch.outer(y.flatten(), freqs)), dim=-1)
    angles = angles.flatten(1)  # (h*w, head_dim/2)
    return angles.cos().repeat_interleave(2, dim=-1), angles.sin().repeat_interleave(2, dim=-1)


def rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    """(x0, x1) -> (-x1, x0) on adjacent pairs; on device this is `x @ trans_mat`."""
    pairs = x.unflatten(-1, (-1, 2))
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (..., L, head_dim) with cos/sin broadcast over the leading dims."""
    return x * cos + rotate_pairs(x) * sin


def window_order(t: int, h: int, w: int, merge_kernel_size: tuple[int, int]) -> torch.Tensor:
    """Patch indices of t frames (frame by frame, each in raster order, as the reference lays them out)
    in window order: window (i, j) holds, for frame f = 0..t-1, patches (f, kh*i + a, kw*j + b) for
    a < kh, b < kw, in the order `tpool_patch_merger` concatenates them."""
    kh, kw = merge_kernel_size
    return torch.arange(t * h * w).reshape(t, h // kh, kh, w // kw, kw).permute(1, 3, 0, 2, 4).flatten()


def to_window_order(x: torch.Tensor, t: int, h: int, w: int, merge_kernel_size: tuple[int, int]) -> torch.Tensor:
    """Reorder dim 0 (t*h*w patches, frame by frame, each in raster order) into window order."""
    return x[window_order(t, h, w, merge_kernel_size)]


def from_window_order(x: torch.Tensor, t: int, h: int, w: int, merge_kernel_size: tuple[int, int]) -> torch.Tensor:
    """The inverse of `to_window_order`."""
    return x[window_order(t, h, w, merge_kernel_size).argsort()]


def pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    """Zero-pad dim 0 to `rows`."""
    if x.shape[0] > rows:
        raise ValueError(f"{x.shape[0]} rows exceed the padded length {rows}")
    return F.pad(x, (0, 0) * (x.ndim - 1) + (0, rows - x.shape[0]))


def rope_tables(config: MoonViTConfig, t: int, h: int, w: int, padded_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(padded_length, head_dim) cos and sin for the device: `rope_cos_sin` repeated for each of t frames (the
    reference's RoPE has no time axis), in window order, zero-padded."""
    return tuple(
        pad_rows(to_window_order(table.repeat(t, 1), t, h, w, config.merge_kernel_size), padded_length)
        for table in rope_cos_sin(config, h, w)
    )


def prepare_host_inputs(
    config: MoonViTConfig,
    pos_emb_weight: torch.Tensor,
    pixel_values: torch.Tensor,
    grid_thws: torch.Tensor,
    padded_length: int,
) -> dict:
    """Everything the device needs for one image or one video chunk, in window order and padded to
    `padded_length` rows, the length of the bucket it runs in.

    `pixel_values` and `grid_thws` are the processor's output (`image_prep.image_to_patches` for an
    image; a chunk's t frames one after another), which already holds the first layer of padding: black
    pixels (-1.0 after normalization) to a multiple of 28 px. Those patches are real tokens, inside
    `logical_n` and attended to. This function adds the second layer: zero rows after the last patch up
    to `padded_length`, which attention masks.

    With S = `padded_length`, returns `patches` (S, padded_patch_dim), `pos_emb` (S, hidden), `cos` and `sin`
    (S, head_dim), `logical_n` = t*h*w, the number of real rows, and `frames` = t.
    """
    t, h, w = check_pixel_values(pixel_values, grid_thws, config)
    cos, sin = rope_tables(config, t, h, w, padded_length)
    pos_emb = grid_pos_embeds(config, pos_emb_weight, t, h, w)

    def prepare(x: torch.Tensor) -> torch.Tensor:
        return pad_rows(to_window_order(x, t, h, w, config.merge_kernel_size), padded_length)

    return {
        "patches": prepare(patch_rows(config, pixel_values)),
        "pos_emb": prepare(pos_emb),
        "cos": cos,
        "sin": sin,
        "logical_n": t * h * w,
        "frames": t,
    }
