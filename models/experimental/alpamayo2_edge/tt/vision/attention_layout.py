# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Where a group's frames sit in its packed rows, for attention: runs of equally sized frames,
each frame's key mask, and the zero rows past the last frame."""

from dataclasses import dataclass

import torch
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile
from models.experimental.alpamayo2_edge.tt.vision.frames import frame_patches
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    GROUP_SEQ_LEN,
    SDPA_CONFIGS,
    SdpaConfig,
    sdpa_config,
)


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
    """A group's attention segments, and ``tail``, zero attention output for the rows past the
    last frame, or None."""

    segments: list[AttentionSegment]
    tail: ttnn.Tensor | None


class FrameLayoutCache:
    """Builds groups' frame layouts, sharing their device tensors across groups.

    Masks depend only on a frame's size and tails only on their length, so one copy of
    each lives in DRAM however many groups use it.
    """

    def __init__(self, device, width: int, dtype: ttnn.DataType):
        """``width`` and ``dtype`` are the attention output's, which the tail is concatenated with."""
        self.device = device
        self.width = width
        self.dtype = dtype
        self._masks = {}
        self._tails = {}

    def _upload(self, tensor: torch.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        return ttnn.from_torch(
            tensor,
            dtype=dtype,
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
            # concat requires every part in one dtype.
            self._tails[rows] = self._upload(torch.zeros(1, 1, rows, self.width), self.dtype)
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
