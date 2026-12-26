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
from models.experimental.alpamayo2_edge.tt.model_config import Precision
from models.experimental.alpamayo2_edge.tt.vision.attention import heads_width
from models.experimental.alpamayo2_edge.tt.vision.attention_layout import FrameLayout, FrameLayoutCache
from models.experimental.alpamayo2_edge.tt.vision.embeddings import TtVisionEmbeddings
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder
from models.experimental.alpamayo2_edge.tt.vision.frames import frame_tokens, pack_group, plan_groups, token_rows
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtVisionLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    MERGED_GROUP_ROWS,
    PATCHES_PER_TOKEN,
    check_group_configs,
    residual_grid,
    sharded_memory_config,
    vision_matmuls,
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

    def __init__(self, device, config, precision: Precision, state_dict):
        super().__init__()
        self.residual = residual_grid(device, config.hidden)
        check_group_configs(device.compute_with_storage_grid_size(), self.residual, vision_matmuls(precision))
        self.embeddings = TtVisionEmbeddings(device, config, precision, state_dict, "embeddings.")
        self.encoder = TtVisionEncoder(device, config, precision, state_dict, "encoder.")
        self.post_layernorm = TtVisionLayerNorm(device, config, precision, state_dict, "post_layernorm.")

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

    Its owner keeps the patch buffers, to overwrite them per prompt under a trace: it builds the host
    tiles with ``host_patches`` and wraps its device copies with ``group_inputs``. Position embeddings
    and frame layouts are built once per set of frame grids. ``forward`` runs the groups and does not
    consume their inputs, so it can run again on the same ``GroupInputs``.
    """

    def __init__(
        self,
        device,
        config: VisionConfig,
        projector_config: ProjectorConfig,
        precision: Precision,
        visual_state_dict: dict,
        projector_state_dict: dict,
    ):
        super().__init__()
        assert config.merge**2 == PATCHES_PER_TOKEN, "the measured configs merge 2x2 patches"
        self.device = device
        self.visual = TtVisionModel(device, config, precision, visual_state_dict)
        self.projector = TtPatchMerger(device, config, projector_config, precision, projector_state_dict)
        self.layouts = FrameLayoutCache(device, heads_width(config), precision.vision_activations)

    @classmethod
    def from_checkpoint(cls, device, cfg: Alpamayo2EdgeConfig, precision: Precision) -> "TtVisionTower":
        """The tower on ``cfg.model_dir``'s weights, down to ``cfg.vision.layers`` layers."""
        return cls(
            device,
            cfg.vision,
            cfg.projector,
            precision,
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
        # The language model takes bf16 inputs, whatever the tower computes in.
        if tokens.dtype == ttnn.bfloat16:
            out = ttnn.to_memory_config(tokens, ttnn.DRAM_MEMORY_CONFIG)
        else:
            out = ttnn.typecast(tokens, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tokens)
        return out

    def forward(self, groups: list[GroupInputs]) -> list[ttnn.Tensor]:
        """One padded token tensor per group, in frame order; ``token_rows`` locates the real tokens."""
        return [self.forward_group(inputs) for inputs in groups]

    def token_rows(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """Row of every image token of frames ``grid_thw`` in ``forward``'s outputs stacked along rows."""
        return token_rows(grid_thw, PATCHES_PER_TOKEN)

    def output_rows(self, grid_thw: torch.Tensor) -> int:
        """Rows of ``forward``'s outputs for frames ``grid_thw`` stacked, each group's padding included."""
        return len(plan_groups(grid_thw)) * MERGED_GROUP_ROWS

    def frame_tokens(self, grid_thw: torch.Tensor) -> list[int]:
        """Image tokens of each of frames ``grid_thw``."""
        return frame_tokens(grid_thw, PATCHES_PER_TOKEN)
