# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Vision tower: packed camera patches in, image tokens for the language model out.

Attention never crosses a frame, so frames are independent and can be grouped freely.
Frames run in groups of consecutive frames (``frames.py``), each group as one packed
sequence whose activations stay in L1 from the patch embedding to the projector.
Padded rows never reach a real row: attention masks the padded keys, the projector's
2x2 merge stays inside a frame (patch counts and tile padding are both multiples of
four), and every other op is row-wise.
"""

from dataclasses import dataclass

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.vision.attention import heads_width
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder
from models.experimental.alpamayo2_edge.tt.vision.frames import (
    FrameLayout,
    FrameLayoutCache,
    pack_group,
    plan_groups,
    unpad_frames,
)
from models.experimental.alpamayo2_edge.tt.vision.embeddings import TtVisionEmbeddings
from models.experimental.alpamayo2_edge.tt.vision.patch_merger import TtPatchMerger


@dataclass
class GroupInputs:
    patches: ttnn.Tensor
    position_embeddings: ttnn.Tensor
    layout: FrameLayout


class TtVisionTower(LightweightModule):
    """``prepare_inputs`` groups and uploads the frames; their position embeddings and frame
    layouts are built once per set of frame grids. ``forward`` runs the groups and does not
    consume their inputs, so it can run again on the same ``GroupInputs``. A captured trace
    reads the patch tensors it was captured on: new frames are copied into those tensors, not
    passed through a new ``prepare_inputs``. ``tokens_to_torch`` drops the padding.
    """

    def __init__(self, device, config, visual_state_dict, projector_state_dict):
        super().__init__()
        self.device = device
        self.config = config
        self.embeddings = TtVisionEmbeddings(device, config, visual_state_dict)
        self.encoder = TtVisionEncoder(device, config, visual_state_dict)
        self.projector = TtPatchMerger(device, config, projector_state_dict)
        self.layouts = FrameLayoutCache(device, heads_width(config))

    def prepare_inputs(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> list[GroupInputs]:
        """Group, pad and upload packed patches ``[n, patch_dim]`` and their frame layout."""
        return [
            self.prepare_group(pixel_values[g.row_start : g.row_end], grid_thw[g.frame_start : g.frame_end])
            for g in plan_groups(grid_thw)
        ]

    def prepare_group(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> GroupInputs:
        patches = pack_group(pixel_values, grid_thw)
        return GroupInputs(
            patches=ttnn.from_torch(
                patches,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            position_embeddings=self.embeddings.position_embeddings(grid_thw),
            layout=self.layouts.layout(grid_thw),
        )

    def forward_group(self, inputs: GroupInputs):
        """Image tokens ``[1, 1, GROUP_SEQ_LEN / 4, text_hidden]`` in DRAM, frame by frame with each
        frame's padding. The tokens outlive the group, so they leave L1 for the next group's activations.
        """
        x = self.embeddings(inputs.patches, inputs.position_embeddings)
        x = self.encoder(x, inputs.layout)
        tokens = self.projector(x)
        out = ttnn.to_memory_config(tokens, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tokens)
        return out

    def forward(self, groups: list[GroupInputs]) -> list[ttnn.Tensor]:
        """One padded token tensor per group, in frame order; ``tokens_to_torch`` gathers the real tokens."""
        return [self.forward_group(inputs) for inputs in groups]

    def tokens_to_torch(self, outputs: list[ttnn.Tensor], grid_thw: torch.Tensor) -> torch.Tensor:
        """The image tokens ``[num_tokens, text_hidden]`` of frames ``grid_thw`` on host, in frame order,
        padding dropped."""
        return torch.cat(
            [
                unpad_frames(
                    ttnn.to_torch(out).reshape(-1, out.shape[-1]),
                    grid_thw[group.frame_start : group.frame_end],
                    self.config.patches_per_token,
                )
                for out, group in zip(outputs, plan_groups(grid_thw))
            ]
        )
