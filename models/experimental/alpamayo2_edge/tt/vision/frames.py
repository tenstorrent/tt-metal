# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Packed frames padded frame by frame to whole tiles, so every frame starts on a tile row."""

import torch
import torch.nn.functional as F

from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile


def frame_patches(grid_thw: torch.Tensor) -> list[int]:
    return grid_thw.prod(-1).tolist()


def pad_frames(x: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
    """Packed ``[sum(patches), d]`` -> ``[sum(padded patches), d]``, each frame zero-padded to whole tiles."""
    frames = x.split(frame_patches(grid_thw))
    return torch.cat([F.pad(f, (0, 0, 0, round_up_to_tile(f.shape[0]) - f.shape[0])) for f in frames])


def unpad_frames(x: torch.Tensor, grid_thw: torch.Tensor, merge: int = 1) -> torch.Tensor:
    """Inverse of ``pad_frames`` for rows that ``merge`` patches each; rows past the frames are dropped."""
    out, row = [], 0
    for patches in frame_patches(grid_thw):
        out.append(x[row : row + patches // merge])
        row += round_up_to_tile(patches) // merge
    return torch.cat(out)
