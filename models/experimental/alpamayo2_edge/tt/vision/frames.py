# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""How camera frames are packed into the tower's groups.

Each frame is padded to whole tiles, so every frame starts on a tile row and a run of
equally sized frames reshapes into a batch for dense attention. Frames are packed, in
order, into groups of at most ``GROUP_SEQ_LEN`` rows; each group is padded at the end
to exactly that length.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile
from models.experimental.alpamayo2_edge.tt.vision.model_config import GROUP_SEQ_LEN


def frame_patches(grid_thw: torch.Tensor) -> list[int]:
    # Each temporal slice is its own attention window upstream; only single-slice
    # frames are packed as one window here.
    assert (grid_thw[:, 0] == 1).all(), "frames with more than one temporal slice are not supported"
    return grid_thw.prod(-1).tolist()


def frame_tokens(grid_thw: torch.Tensor, patches_per_token: int) -> list[int]:
    """Tokens of each frame once its patches are merged ``patches_per_token`` at a time."""
    return [patches // patches_per_token for patches in frame_patches(grid_thw)]


def select_frames(x: torch.Tensor, grid_thw: torch.Tensor, frames: Sequence[int]) -> torch.Tensor:
    """The rows of packed ``[sum(patches), d]`` that belong to ``frames``, in that order."""
    per_frame = x.split(frame_patches(grid_thw))
    return torch.cat([per_frame[i] for i in frames]) if len(frames) else x[:0]


def pad_frames(x: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
    """Packed ``[sum(patches), d]`` -> ``[sum(padded patches), d]``, each frame zero-padded to whole tiles."""
    frames = x.split(frame_patches(grid_thw))
    return torch.cat([F.pad(f, (0, 0, 0, round_up_to_tile(f.shape[0]) - f.shape[0])) for f in frames])


def pack_group(x: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
    """A group's packed ``[sum(patches), d]`` -> ``[1, 1, GROUP_SEQ_LEN, d]`` as the tower lays it out."""
    x = pad_frames(x, grid_thw)
    assert x.shape[0] <= GROUP_SEQ_LEN, f"{x.shape[0]} rows do not fit a {GROUP_SEQ_LEN}-row group"
    return F.pad(x, (0, 0, 0, GROUP_SEQ_LEN - x.shape[0])).reshape(1, 1, GROUP_SEQ_LEN, -1)


@dataclass(frozen=True)
class FrameGroup:
    """Frames ``[frame_start, frame_end)``, whose patches are rows ``[row_start, row_end)`` of the packed input."""

    frame_start: int
    frame_end: int
    row_start: int
    row_end: int


def plan_groups(grid_thw: torch.Tensor) -> list[FrameGroup]:
    """Split the frames, in order, into groups of at most ``GROUP_SEQ_LEN`` tile-padded rows; no frames make
    no groups."""
    patches = frame_patches(grid_thw)
    if not patches:
        return []
    assert round_up_to_tile(max(patches)) <= GROUP_SEQ_LEN, "a frame is larger than a group"
    groups, frame_start, row_start, real, padded = [], 0, 0, 0, 0
    for frame, n in enumerate(patches):
        if padded + round_up_to_tile(n) > GROUP_SEQ_LEN:
            groups.append(FrameGroup(frame_start, frame, row_start, row_start + real))
            frame_start, row_start, real, padded = frame, row_start + real, 0, 0
        real += n
        padded += round_up_to_tile(n)
    groups.append(FrameGroup(frame_start, len(patches), row_start, row_start + real))
    return groups


def token_rows(grid_thw: torch.Tensor, patches_per_token: int) -> torch.Tensor:
    """Row of every image token, in frame order, in the groups' token tensors stacked group after group.

    A group's tokens are its packed rows merged ``patches_per_token`` at a time, so each frame's
    tokens start at its padded row offset divided by ``patches_per_token``.
    """
    rows, group_start = [], 0
    for group in plan_groups(grid_thw):
        row = group_start
        for patches in frame_patches(grid_thw[group.frame_start : group.frame_end]):
            rows.append(torch.arange(row, row + patches // patches_per_token))
            row += round_up_to_tile(patches) // patches_per_token
        group_start += GROUP_SEQ_LEN // patches_per_token
    return torch.cat(rows) if rows else torch.zeros(0, dtype=torch.int64)
