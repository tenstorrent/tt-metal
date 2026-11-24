# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Learned position embeddings resized to each frame's patch grid.

Host-side input preparation shared by the PyTorch reference and the TTNN model.
"""

import math

import torch
import torch.nn.functional as F


def resize_position_embeddings(table: torch.Tensor, grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Resize the learned square position grid to every frame and pack it block-major.

    ``table`` is ``[side * side, hidden]``. Returns ``[sum(t * h * w), hidden]``.
    """
    side = math.isqrt(table.shape[0])
    assert side * side == table.shape[0], f"{table.shape[0]} positions do not form a square grid"
    source_dtype = table.dtype
    # antialias is not implemented for bf16 on CPU.
    grid = table.reshape(side, side, -1).permute(2, 0, 1).unsqueeze(0).float()
    m = spatial_merge_size
    chunks = []
    for t, h, w in grid_thw.tolist():
        resized = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        resized = resized.squeeze(0).permute(1, 2, 0).to(source_dtype)
        resized = resized.reshape(h // m, m, w // m, m, -1).transpose(1, 2).reshape(h * w, -1)
        chunks.append(resized.repeat(t, 1))
    return torch.cat(chunks, dim=0)
