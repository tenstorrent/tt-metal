# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Vision tower: packed camera patches in, image tokens for the language model out.

Attention never crosses a frame, so every frame passes through the tower on its own.
Frames run in groups of consecutive frames, each group as one packed sequence whose
activations stay in L1 from the patch embedding to the projector. Each frame is
padded to whole tiles, so frames start on tile rows and a run of equally sized frames
reshapes into a batch for dense attention; the group is padded at the end to
``GROUP_SEQ_LEN``. Padded rows never reach a real row: attention masks the padded
keys, and every other op is row-wise.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import (
    DEFAULT_SDPA_FRAMES,
    SDPA_FRAMES,
    GROUP_MAX_PATCHES,
    padded_seq_len,
    round_up_to_tile,
)
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder
from models.experimental.alpamayo2_edge.tt.vision.frames import frame_patches, pad_frames
from models.experimental.alpamayo2_edge.tt.vision.patch_embed import TtPatchEmbed
from models.experimental.alpamayo2_edge.tt.vision.projector import TtProjector


@dataclass(frozen=True)
class FrameGroup:
    """Frames ``[frame_start, frame_end)``, whose patches are rows ``[row_start, row_end)`` of the packed input."""

    frame_start: int
    frame_end: int
    row_start: int
    row_end: int


def plan_groups(grid_thw: torch.Tensor, max_rows: int = GROUP_MAX_PATCHES) -> list[FrameGroup]:
    """Split the frames, in order, into groups of at most ``max_rows`` tile-padded rows."""
    patches = frame_patches(grid_thw)
    assert round_up_to_tile(max(patches)) <= max_rows, "a frame is larger than a group"
    groups, frame_start, row_start, real, padded = [], 0, 0, 0, 0
    for frame, n in enumerate(patches):
        if padded + round_up_to_tile(n) > max_rows:
            groups.append(FrameGroup(frame_start, frame, row_start, row_start + real))
            frame_start, row_start, real, padded = frame, row_start + real, 0, 0
        real += n
        padded += round_up_to_tile(n)
    groups.append(FrameGroup(frame_start, len(patches), row_start, row_start + real))
    return groups


@dataclass
class AttentionSegment:
    """``num_frames`` consecutive frames of ``frame_rows`` padded rows each, starting at ``row_start``.

    ``mask`` is the additive key mask, ``[num_frames, 1, frame_rows, frame_rows]``.
    """

    row_start: int
    num_frames: int
    frame_rows: int
    mask: ttnn.Tensor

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


def key_mask(device, num_frames: int, frame_rows: int, patches: int) -> ttnn.Tensor:
    """``-inf`` on the padded keys of each of ``num_frames`` frames; SDPA reads its mask from DRAM."""
    mask = torch.zeros(num_frames, 1, frame_rows, frame_rows)
    mask[..., patches:] = float("-inf")
    return ttnn.from_torch(
        mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def frame_layout(device, config, grid_thw: torch.Tensor, seq_len: int, masks: dict) -> FrameLayout:
    """Runs of equally sized frames, each split into segments of at most ``SDPA_FRAMES`` frames.

    ``masks`` caches one key mask per frame size across groups.
    """
    runs, row = [], 0
    for patches in frame_patches(grid_thw):
        frame_rows = round_up_to_tile(patches)
        last = runs[-1] if runs else None
        if (
            last
            and last[2] == frame_rows
            and last[0] + last[1] * frame_rows == row
            and last[1] < SDPA_FRAMES.get(frame_rows, DEFAULT_SDPA_FRAMES)[0]
        ):
            last[1] += 1
        else:
            runs.append([row, 1, frame_rows, patches])
        row += frame_rows
    segments = []
    for row_start, num_frames, frame_rows, patches in runs:
        key = (num_frames, frame_rows, patches)
        if key not in masks:
            masks[key] = key_mask(device, num_frames, frame_rows, patches)
        segments.append(AttentionSegment(row_start, num_frames, frame_rows, masks[key]))
    tail = None
    if seq_len > row:
        tail = ttnn.from_torch(
            torch.zeros(1, 1, seq_len - row, config.num_attention_heads * round_up_to_tile(config.head_dim)),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return FrameLayout(segments, tail)


@dataclass
class GroupInputs:
    patches: ttnn.Tensor
    position_embeddings: ttnn.Tensor
    layout: FrameLayout
    grid_thw: torch.Tensor


class TtVisionTower(LightweightModule):
    def __init__(self, device, config, visual_state_dict, projector_state_dict):
        super().__init__()
        self.device = device
        self.config = config
        self.patch_embed = TtPatchEmbed(device, config, visual_state_dict)
        self.encoder = TtVisionEncoder(device, config, visual_state_dict)
        self.projector = TtProjector(device, config, projector_state_dict)
        self._masks = {}

    def prepare_inputs(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> list[GroupInputs]:
        """Group, pad and upload packed patches ``[n, patch_dim]`` and their frame layout."""
        return [
            self.prepare_group(pixel_values[g.row_start : g.row_end], grid_thw[g.frame_start : g.frame_end])
            for g in plan_groups(grid_thw)
        ]

    def prepare_group(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> GroupInputs:
        seq_len = padded_seq_len(sum(round_up_to_tile(n) for n in frame_patches(grid_thw)))
        patches = pad_frames(pixel_values, grid_thw)
        patches = F.pad(patches, (0, 0, 0, seq_len - patches.shape[0])).reshape(1, 1, seq_len, -1)
        return GroupInputs(
            patches=ttnn.from_torch(
                patches,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            position_embeddings=self.patch_embed.position_embeddings(grid_thw, seq_len),
            layout=frame_layout(self.device, self.config, grid_thw, seq_len, self._masks),
            grid_thw=grid_thw,
        )

    def forward_group(self, inputs: GroupInputs):
        """Image tokens ``[1, 1, S / 4, text_hidden]`` in DRAM, frame by frame with each frame's padding.

        The tokens outlive the group, so they leave L1 for the next group's activations.
        """
        x = self.patch_embed(inputs.patches, inputs.position_embeddings)
        x = self.encoder(x, inputs.layout)
        tokens = self.projector(x)
        ttnn.deallocate(x)
        out = ttnn.to_memory_config(tokens, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tokens)
        return out

    def forward(self, groups: list[GroupInputs]) -> list[ttnn.Tensor]:
        """One token tensor per group, in frame order; ``unpad_frames(..., merge=4)`` drops the padding."""
        return [self.forward_group(inputs) for inputs in groups]
