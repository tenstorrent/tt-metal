# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Inputs, reference activations and layouts for the vision tower tests.

Each module test feeds the TTNN module the reference tower's own input to that module, so a
failure points at that module alone. Module tests run once per frame group the tower forms;
the helpers take that group explicitly.
"""

from functools import lru_cache

import torch

import ttnn
from models.experimental.alpamayo2_edge.host.preprocessing import patch_grid, preprocess_frames
from models.experimental.alpamayo2_edge.reference.vision import VisionTower, cu_seqlens_from_grid
from models.experimental.alpamayo2_edge.tests.common import (
    CAMERAS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    driving_observation,
    vision_config,
)
from models.experimental.alpamayo2_edge.tt.vision.attention import heads_width
from models.experimental.alpamayo2_edge.tt.vision.attention_layout import FrameLayoutCache
from models.experimental.alpamayo2_edge.tt.vision.frames import FrameGroup, pack_group, plan_groups, unpad_frames
from models.experimental.alpamayo2_edge.tt.vision.model_config import residual_grid, sharded_memory_config
from models.experimental.alpamayo2_edge.weights import vision_state_dicts

# Gates below the full-depth measurements: the encoder layers' output 0.9908 to 0.9927, after the
# post-LayerNorm 0.9978 to 0.9984; the patch merger, fed the reference's features, 0.9982 to 0.9985.
ENCODER_PCC = 0.98
PATCH_MERGER_PCC = 0.99


def visual_state_dict() -> dict:
    return vision_state_dicts(vision_config())[0]


def projector_state_dict() -> dict:
    return vision_state_dicts(vision_config())[1]


# The vision tests build only the tower: ``common.reference_model()`` also builds the 2B-parameter
# language model in float32, about 8 GB of host memory they do not use.
@lru_cache
def reference_tower() -> VisionTower:
    tower = VisionTower(vision_config())
    tower.visual.load_state_dict(visual_state_dict())
    tower.projector.load_state_dict(projector_state_dict())
    return tower.float().eval()


@lru_cache
def vision_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """``pixel_values`` ``[num_patches, patch_dim]`` and ``grid_thw`` of the shared observation."""
    observation = driving_observation()
    return preprocess_frames(observation.frames, observation.cameras, vision_config())


@lru_cache
def groups() -> tuple[FrameGroup, ...]:
    """The tower's frame groups for one observation; needs only the frame grids, not the frames."""
    grids = torch.tensor([[1, *patch_grid(FRAME_HEIGHT, FRAME_WIDTH, camera, vision_config())] for camera in CAMERAS])
    return tuple(plan_groups(grids))


GROUP_IDS = [f"group{i}" for i in range(len(groups()))]


@lru_cache
@torch.no_grad()
def reference_patch_embeddings() -> torch.Tensor:
    return reference_tower().visual.embeddings(*vision_inputs())


@lru_cache
@torch.no_grad()
def reference_encoder_output() -> torch.Tensor:
    """The encoder layers' output, before the post-LayerNorm."""
    _, grid_thw = vision_inputs()
    return reference_tower().visual.encoder(reference_patch_embeddings(), cu_seqlens_from_grid(grid_thw))


@lru_cache
@torch.no_grad()
def reference_visual_output() -> torch.Tensor:
    return reference_tower().visual(*vision_inputs())


def group_rows(x: torch.Tensor, group: FrameGroup) -> torch.Tensor:
    """The rows of packed ``x`` that belong to ``group``."""
    return x[group.row_start : group.row_end]


def group_grid(group: FrameGroup) -> torch.Tensor:
    return vision_inputs()[1][group.frame_start : group.frame_end]


def reference_cu_seqlens(group: FrameGroup) -> torch.Tensor:
    return cu_seqlens_from_grid(group_grid(group))


def group_to_device(x: torch.Tensor, group: FrameGroup, device) -> ttnn.Tensor:
    """``group``'s packed ``[n, d]`` -> ``[1, 1, S, d]`` bf16 tiles in DRAM, laid out as the tower runs it."""
    return ttnn.from_torch(
        pack_group(x, group_grid(group)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def group_to_residual(x: torch.Tensor, group: FrameGroup, device) -> ttnn.Tensor:
    """Like ``group_to_device``, sharded like the residual stream."""
    tt = group_to_device(x, group, device)
    return ttnn.to_memory_config(
        tt, sharded_memory_config(tt.shape[-2], tt.shape[-1], residual_grid(device, vision_config().hidden_size))
    )


def group_layout(group: FrameGroup, device):
    """``group``'s ``FrameLayout``."""
    return FrameLayoutCache(device, heads_width(vision_config())).layout(group_grid(group))


def group_to_host(x: ttnn.Tensor, group: FrameGroup, patches_per_row: int = 1) -> torch.Tensor:
    """A ``[1, 1, S, d]`` device tensor back to ``group``'s packed float32 ``[n, d]``, frame padding dropped.

    The patch merger's tokens hold ``vision_config().patches_per_token`` patches per row.
    """
    host = ttnn.to_torch(x).reshape(-1, x.shape[-1]).float()
    return unpad_frames(host, group_grid(group), patches_per_row)
