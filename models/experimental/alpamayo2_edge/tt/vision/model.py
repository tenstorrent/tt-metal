# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Vision tower: packed camera patches in, image tokens for the language model out.

Attention never crosses a frame, so frames are independent and can be grouped freely.
Frames run in groups of consecutive frames (``frames.py``), each group as one packed
sequence whose activations stay in L1 from the patch embedding to the patch merger.
Padded rows never reach a real row: attention masks the padded keys, the patch merger's
merge stays inside a frame (patch counts and tile padding are both multiples of the patches
per token), and every other op is row-wise.
"""

from dataclasses import dataclass

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig, ProjectorConfig, VisionConfig
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tt.vision.attention import heads_width
from models.experimental.alpamayo2_edge.tt.vision.attention_layout import FrameLayout, FrameLayoutCache
from models.experimental.alpamayo2_edge.tt.vision.embeddings import TtVisionEmbeddings
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder
from models.experimental.alpamayo2_edge.tt.vision.frames import pack_group, plan_groups, token_rows, unpad_frames
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtVisionLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    PATCHES_PER_TOKEN,
    residual_grid,
    sharded_memory_config,
)
from models.experimental.alpamayo2_edge.tt.vision.patch_merger import TtPatchMerger


@dataclass
class GroupInputs:
    """One frame group's inputs. ``patches`` belongs to whoever prepared the group; the position
    embeddings and the layout belong to the tower's caches and are shared by every group of the
    same frame grids, so they are never freed with the group."""

    patches: ttnn.Tensor
    position_embeddings: ttnn.Tensor
    layout: FrameLayout


class TtVisionModel(LightweightModule):
    """Patch and position embedding, the encoder layers and the post-LayerNorm."""

    def __init__(self, device, config, state_dict):
        super().__init__()
        self.residual = residual_grid(device, config.hidden)
        self.embeddings = TtVisionEmbeddings(device, config, state_dict, "embeddings.")
        self.encoder = TtVisionEncoder(device, config, state_dict, "encoder.")
        self.post_layernorm = TtVisionLayerNorm(device, config, state_dict, "post_layernorm.")

    def forward(self, inputs: GroupInputs):
        """A group's ``[1, 1, S, hidden]`` features, interleaved in L1 for the patch merger."""
        x = self.embeddings(inputs.patches, inputs.position_embeddings)
        # The encoder runs on the residual stream sharded over the residual grid.
        sharded = ttnn.interleaved_to_sharded(x, sharded_memory_config(x.shape[-2], x.shape[-1], self.residual))
        ttnn.deallocate(x)
        x = self.encoder(sharded, inputs.layout)
        normed = self.post_layernorm(x)
        ttnn.deallocate(x)
        out = ttnn.sharded_to_interleaved(normed, ACTIVATION_MEMORY_CONFIG)
        ttnn.deallocate(normed)
        return out


class TtVisionTower(LightweightModule):
    """The vision model followed by the patch merger.

    ``prepare_inputs`` groups and uploads the frames for one run. An owner that keeps the patch
    buffers, to overwrite them per prompt under a trace, builds the host tiles with ``host_patches``
    and wraps its device copies with ``group_inputs``. Position embeddings and frame layouts are
    built once per set of frame grids. ``forward`` runs the groups and does not consume their
    inputs, so it can run again on the same ``GroupInputs``. ``tokens_to_torch`` drops the padding.
    """

    def __init__(
        self,
        device,
        config: VisionConfig,
        projector_config: ProjectorConfig,
        visual_state_dict: dict,
        projector_state_dict: dict,
    ):
        super().__init__()
        assert config.merge**2 == PATCHES_PER_TOKEN, "the measured configs merge 2x2 patches"
        self.device = device
        self.visual = TtVisionModel(device, config, visual_state_dict)
        self.projector = TtPatchMerger(device, config, projector_config, projector_state_dict)
        self.layouts = FrameLayoutCache(device, heads_width(config))

    @classmethod
    def from_checkpoint(cls, device, cfg: Alpamayo2EdgeConfig) -> "TtVisionTower":
        """The tower on ``cfg.model_dir``'s weights, down to ``cfg.vision.layers`` layers."""
        return cls(
            device,
            cfg.vision,
            cfg.projector,
            load_weights(cfg.model_dir, "vlm.model.visual.", num_layers=cfg.vision.layers),
            load_weights(cfg.model_dir, "vlm.model.projector."),
        )

    def host_patches(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> list[ttnn.Tensor]:
        """Each group's packed, padded patches of ``pixel_values`` ``[n, patch_dim]``, as host tiles."""
        return [
            ttnn.from_torch(
                pack_group(pixel_values[g.row_start : g.row_end], grid_thw[g.frame_start : g.frame_end]),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
            for g in plan_groups(grid_thw)
        ]

    def prepare_inputs(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> list[GroupInputs]:
        """Group, pad and upload packed patches ``[n, patch_dim]`` and their frame layout."""
        patches = [
            ttnn.to_device(p, self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for p in self.host_patches(pixel_values, grid_thw)
        ]
        return self.group_inputs(patches, grid_thw)

    def group_inputs(self, patches: list[ttnn.Tensor], grid_thw: torch.Tensor) -> list[GroupInputs]:
        """The groups of frames ``grid_thw`` whose packed ``patches`` are on device, one tensor per group."""
        grids = [grid_thw[g.frame_start : g.frame_end] for g in plan_groups(grid_thw)]
        return [
            GroupInputs(p, self.visual.embeddings.position_embeddings(grid), self.layouts.layout(grid))
            for p, grid in zip(patches, grids, strict=True)
        ]

    def forward_group(self, inputs: GroupInputs):
        """Image tokens ``[1, 1, MERGED_GROUP_ROWS, text_hidden]`` in DRAM, frame by frame with each
        frame's padding. The tokens outlive the group, so they leave L1 for the next group's activations.
        """
        tokens = self.projector(self.visual(inputs))
        out = ttnn.to_memory_config(tokens, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tokens)
        return out

    def forward(self, groups: list[GroupInputs]) -> list[ttnn.Tensor]:
        """One padded token tensor per group, in frame order; ``token_rows`` locates the real tokens."""
        return [self.forward_group(inputs) for inputs in groups]

    def untraced_tokens(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """``tokens_to_torch`` of one op-by-op run on packed patches ``[n, patch_dim]``; frees what it uploads."""
        groups = self.prepare_inputs(pixel_values, grid_thw)
        outputs = self(groups)
        tokens = self.tokens_to_torch(outputs, grid_thw)
        for t in [*outputs, *(group.patches for group in groups)]:
            ttnn.deallocate(t)
        return tokens

    def token_rows(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """Row of every image token of frames ``grid_thw`` in ``forward``'s outputs stacked along rows."""
        return token_rows(grid_thw, PATCHES_PER_TOKEN)

    def tokens_to_torch(self, outputs: list[ttnn.Tensor], grid_thw: torch.Tensor) -> torch.Tensor:
        """The image tokens ``[num_tokens, text_hidden]`` of frames ``grid_thw`` on host, in frame order,
        padding dropped."""
        return torch.cat(
            [
                unpad_frames(
                    ttnn.to_torch(out).reshape(-1, out.shape[-1]),
                    grid_thw[group.frame_start : group.frame_end],
                    PATCHES_PER_TOKEN,
                )
                for out, group in zip(outputs, plan_groups(grid_thw))
            ]
        )
