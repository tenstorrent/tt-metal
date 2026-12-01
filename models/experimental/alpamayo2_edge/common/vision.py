# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-side layout of the vision tower's packed sequence, as the official SigLIP2 encoder builds it: the image
boundaries and the learned position grid resized to each image."""

import torch
import torch.nn.functional as F


def vision_cu_seqlens(grid_thw: torch.Tensor) -> list[int]:
    """Cumulative patch counts delimiting each image or video frame in the packed sequence."""
    cu = [0]
    for t, h, w in grid_thw.tolist():
        for _ in range(t):
            cu.append(cu[-1] + h * w)
    return cu


def vision_position_embeddings(pos_weight: torch.Tensor, grid_thw: torch.Tensor, merge: int) -> torch.Tensor:
    """Resize the learned square position grid to each image and pack it in block-major `merge x merge` order, in
    fp32."""
    side = int(round(pos_weight.shape[0] ** 0.5))
    # Antialiased bilinear is only implemented for fp32 on CPU.
    grid = pos_weight.reshape(side, side, -1).permute(2, 0, 1).unsqueeze(0).float()

    chunks = []
    for t, h, w in grid_thw.tolist():
        resized = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        resized = resized.squeeze(0).permute(1, 2, 0)
        resized = resized.reshape(h // merge, merge, w // merge, merge, -1)
        resized = resized.transpose(1, 2).reshape(h * w, -1)
        chunks.append(resized.repeat(t, 1))
    return torch.cat(chunks, dim=0)
