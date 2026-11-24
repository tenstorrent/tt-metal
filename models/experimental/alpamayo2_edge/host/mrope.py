# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Multimodal rotary positions (M-RoPE) of the language model, shared by the PyTorch reference and the TTNN model.

Every token has a temporal, height and width position; text tokens carry the same value in
all three, image tokens their frame's grid position. The rotary frequency pairs interleave
the three axes.
"""

import itertools

import torch

from models.experimental.alpamayo2_edge.config import TextConfig


def mrope_position_ids(
    image_mask: torch.Tensor, image_grid_thw: torch.Tensor, spatial_merge_size: int
) -> tuple[torch.Tensor, int]:
    """Positions ``[3, seq_len]`` of one prompt and its rope delta.

    Every run of image tokens (``image_mask`` [seq_len] bool) is the next frame of ``image_grid_thw``
    after the spatial merge. Text advances all three positions by one per token. An image spans a
    height by width grid from the current position and advances it by the larger side.
    """
    frames = iter(image_grid_thw.tolist())
    chunks, position = [], 0
    for is_image, run in itertools.groupby(image_mask.tolist()):
        length = len(list(run))
        if not is_image:
            chunks.append(torch.arange(position, position + length).expand(3, -1))
            position += length
            continue
        t, h, w = next(frames)
        h, w = h // spatial_merge_size, w // spatial_merge_size
        assert t == 1 and length == h * w, f"image run of {length} tokens does not match grid {(t, h, w)}"
        rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        chunks.append(torch.stack([torch.zeros(h * w, dtype=torch.long), rows.flatten(), cols.flatten()]) + position)
        position += max(h, w)
    positions = torch.cat(chunks, dim=1)
    return positions, int(positions.max()) + 1 - positions.shape[1]


def decode_position(cache_index: int, rope_delta: int) -> int:
    """M-RoPE position, the same on all three axes, of the generated token at ``cache_index``."""
    return cache_index + rope_delta


def mrope_cos_sin(config: TextConfig, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``cos``, ``sin`` ``[seq_len, head_dim]`` in float32 for positions ``[3, seq_len]``.

    Frequency pair ``i`` takes the height position when ``i % 3 == 1`` and the width
    position when ``i % 3 == 2``, within the first ``3 * section`` pairs; every other
    pair takes the temporal position.
    """
    dim = config.head_dim
    inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = position_ids[..., None].float() * inv_freq
    mixed = freqs[0].clone()
    for axis in (1, 2):
        pairs = slice(axis, 3 * config.mrope_section[axis], 3)
        mixed[..., pairs] = freqs[axis, ..., pairs]
    emb = torch.cat((mixed, mixed), dim=-1)
    return emb.cos(), emb.sin()
