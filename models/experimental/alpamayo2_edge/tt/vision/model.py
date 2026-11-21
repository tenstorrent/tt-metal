# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Vision tower: packed camera patches in, image tokens for the language model out.

Attention never crosses a frame, so every frame passes through the tower on its own.
Frames run in groups of consecutive frames, each group as one packed sequence whose
activations stay in L1 from the patch embedding to the projector. Within a group,
``cu_window_seqlens`` keeps attention inside each frame; the group is padded at the
end to ``GROUP_SEQ_LEN``, and the padding forms its own window so it never mixes with
real patches. A group's tokens come out in frame order, followed by its padding.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.reference.vision import cu_seqlens_from_grid
from models.experimental.alpamayo2_edge.tt.model_config import GROUP_MAX_PATCHES, padded_seq_len
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder
from models.experimental.alpamayo2_edge.tt.vision.patch_embed import TtPatchEmbed
from models.experimental.alpamayo2_edge.tt.vision.projector import TtProjector


@dataclass(frozen=True)
class FrameGroup:
    """Frames ``[frame_start, frame_end)``, whose patches are rows ``[row_start, row_end)`` of the packed input."""

    frame_start: int
    frame_end: int
    row_start: int
    row_end: int

    @property
    def num_patches(self) -> int:
        return self.row_end - self.row_start

    @property
    def seq_len(self) -> int:
        return padded_seq_len(self.num_patches)


def plan_groups(grid_thw: torch.Tensor, max_patches: int = GROUP_MAX_PATCHES) -> list[FrameGroup]:
    """Split the frames, in order, into groups of at most ``max_patches`` patches."""
    lengths = (grid_thw.prod(-1)).tolist()
    assert max(lengths) <= max_patches, f"a frame has {max(lengths)} patches, more than a group holds"
    groups, frame_start, row_start, rows = [], 0, 0, 0
    for frame, length in enumerate(lengths):
        if rows + length > max_patches:
            groups.append(FrameGroup(frame_start, frame, row_start, row_start + rows))
            frame_start, row_start, rows = frame, row_start + rows, 0
        rows += length
    groups.append(FrameGroup(frame_start, len(lengths), row_start, row_start + rows))
    return groups


def cu_window_seqlens(grid_thw: torch.Tensor, seq_len: int) -> torch.Tensor:
    """One window per frame, plus the padded tail up to ``seq_len``."""
    cu = cu_seqlens_from_grid(grid_thw)
    return torch.cat([cu, torch.tensor([seq_len], dtype=cu.dtype)])


@dataclass
class GroupInputs:
    patches: ttnn.Tensor
    position_embeddings: ttnn.Tensor
    cu_window_seqlens: ttnn.Tensor
    num_tokens: int


class TtVisionTower(LightweightModule):
    def __init__(self, device, config, visual_state_dict, projector_state_dict):
        super().__init__()
        self.device = device
        self.config = config
        self.patch_embed = TtPatchEmbed(device, config, visual_state_dict)
        self.encoder = TtVisionEncoder(device, config, visual_state_dict)
        self.projector = TtProjector(device, config, projector_state_dict)

    def prepare_inputs(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> list[GroupInputs]:
        """Group, pad and upload packed patches ``[n, patch_dim]`` and their frame layout."""
        return [
            self.prepare_group(pixel_values[g.row_start : g.row_end], grid_thw[g.frame_start : g.frame_end])
            for g in plan_groups(grid_thw)
        ]

    def prepare_group(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> GroupInputs:
        num_patches = pixel_values.shape[0]
        seq_len = padded_seq_len(num_patches)
        patches = F.pad(pixel_values, (0, 0, 0, seq_len - num_patches)).reshape(1, 1, seq_len, -1)
        return GroupInputs(
            patches=ttnn.from_torch(
                patches,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            position_embeddings=self.patch_embed.position_embeddings(grid_thw, seq_len),
            cu_window_seqlens=ttnn.from_torch(
                cu_window_seqlens(grid_thw, seq_len),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
            ),
            num_tokens=num_patches // self.config.spatial_merge_size**2,
        )

    def forward_group(self, inputs: GroupInputs):
        """Image tokens ``[1, 1, S / 4, text_hidden]`` in DRAM; rows past ``inputs.num_tokens`` are padding.

        The tokens outlive the group, so they leave L1 for the next group's activations.
        """
        x = self.patch_embed(inputs.patches, inputs.position_embeddings)
        x = self.encoder(x, inputs.cu_window_seqlens)
        tokens = self.projector(x)
        ttnn.deallocate(x)
        out = ttnn.to_memory_config(tokens, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tokens)
        return out

    def forward(self, groups: list[GroupInputs]) -> list[ttnn.Tensor]:
        """One token tensor per group, in frame order."""
        return [self.forward_group(inputs) for inputs in groups]
