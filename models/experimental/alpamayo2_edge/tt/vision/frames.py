# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""How camera frames are packed into the tower's groups.

Each frame is padded to whole tiles, so every frame starts on a tile row and a run of
equally sized frames reshapes into a batch for dense attention. Frames are packed, in
order, into groups of at most ``GROUP_SEQ_LEN`` rows; each group is padded at the end
to exactly that length.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    GROUP_SEQ_LEN,
    SDPA_CONFIGS,
    SdpaConfig,
    sdpa_config,
)


def frame_patches(grid_thw: torch.Tensor) -> list[int]:
    # Each temporal slice is its own attention window in the reference; only single-slice
    # frames are packed as one window here.
    assert (grid_thw[:, 0] == 1).all(), "frames with more than one temporal slice are not supported"
    return grid_thw.prod(-1).tolist()


def pad_frames(x: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
    """Packed ``[sum(patches), d]`` -> ``[sum(padded patches), d]``, each frame zero-padded to whole tiles."""
    frames = x.split(frame_patches(grid_thw))
    return torch.cat([F.pad(f, (0, 0, 0, round_up_to_tile(f.shape[0]) - f.shape[0])) for f in frames])


def unpad_frames(x: torch.Tensor, grid_thw: torch.Tensor, patches_per_row: int = 1) -> torch.Tensor:
    """Inverse of ``pad_frames`` when each row holds ``patches_per_row`` patches; rows past the frames are dropped."""
    out, row = [], 0
    for patches in frame_patches(grid_thw):
        out.append(x[row : row + patches // patches_per_row])
        row += round_up_to_tile(patches) // patches_per_row
    return torch.cat(out)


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
    """Split the frames, in order, into groups of at most ``GROUP_SEQ_LEN`` tile-padded rows."""
    patches = frame_patches(grid_thw)
    assert patches, "no frames"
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
    return torch.cat(rows)


@dataclass
class AttentionSegment:
    """``num_frames`` consecutive frames of ``patches`` patches each, padded to ``frame_rows`` rows,
    starting at row ``row_start``. ``mask`` is the additive key mask, ``[1, 1, frame_rows, frame_rows]``,
    broadcast over the frames; ``sdpa`` is the config the segment's batch is sized for."""

    row_start: int
    num_frames: int
    frame_rows: int
    patches: int
    mask: ttnn.Tensor
    sdpa: SdpaConfig

    @property
    def rows(self) -> int:
        return self.num_frames * self.frame_rows


@dataclass
class FrameLayout:
    """Where a group's frames sit in its packed rows, for attention.

    ``tail`` is zero attention output for the rows past the last frame, or None.
    """

    segments: list[AttentionSegment]
    tail: ttnn.Tensor | None


class FrameLayoutCache:
    """Builds groups' frame layouts, sharing their device tensors across groups.

    Masks depend only on a frame's size and tails only on their length, so one copy of
    each lives in DRAM however many groups use it.
    """

    def __init__(self, device, width: int):
        """``width`` is the attention output's, which the tail is concatenated with."""
        self.device = device
        self.width = width
        self._masks = {}
        self._tails = {}

    def _upload(self, tensor: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            tensor,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def key_mask(self, frame_rows: int, patches: int) -> ttnn.Tensor:
        """``-inf`` on a frame's padded keys; SDPA reads its mask from DRAM."""
        if (frame_rows, patches) not in self._masks:
            mask = torch.zeros(1, 1, frame_rows, frame_rows)
            mask[..., patches:] = float("-inf")
            self._masks[(frame_rows, patches)] = self._upload(mask)
        return self._masks[(frame_rows, patches)]

    def tail(self, rows: int) -> ttnn.Tensor:
        if rows not in self._tails:
            self._tails[rows] = self._upload(torch.zeros(1, 1, rows, self.width))
        return self._tails[rows]

    def layout(self, grid_thw: torch.Tensor) -> FrameLayout:
        """Runs of identical frames, each capped at that frame size's SDPA batch."""
        segments, row = [], 0
        for patches in frame_patches(grid_thw):
            frame_rows = round_up_to_tile(patches)
            if frame_rows not in SDPA_CONFIGS:
                logger.warning(f"no SDPA config measured for {frame_rows}-row frames; using the default")
            last = segments[-1] if segments else None
            if last and last.patches == patches and last.num_frames < last.sdpa.frames:
                last.num_frames += 1
            else:
                mask = self.key_mask(frame_rows, patches)
                segments.append(AttentionSegment(row, 1, frame_rows, patches, mask, sdpa_config(frame_rows)))
            row += frame_rows
        assert row <= GROUP_SEQ_LEN, f"{row} rows do not fit a {GROUP_SEQ_LEN}-row group; split with plan_groups"
        return FrameLayout(segments, self.tail(GROUP_SEQ_LEN - row) if row < GROUP_SEQ_LEN else None)
