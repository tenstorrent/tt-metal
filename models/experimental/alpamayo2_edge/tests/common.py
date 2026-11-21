# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared inputs, reference activations and checks for the vision tower tests.

Inputs are one driving observation of synthetic frames: every camera of the driving
profile, at its frame count, at the camera resolution. The reference runs in float32 on
the checkpoint's bf16 weights; each module test feeds the TTNN module the reference's
own input to that module, so a failure points at that module alone. Module tests run
once per frame group the tower forms; the helpers take that group explicitly.

``ALPAMAYO_VISION_NUM_LAYERS`` shortens the encoder for quick runs.
"""

import os
from functools import lru_cache

import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.experimental.alpamayo2_edge.config import VisionConfig
from models.experimental.alpamayo2_edge.reference.preprocessing import (
    CAMERA_FRAME_COUNTS,
    patch_grid,
    preprocess_frames,
)
from models.experimental.alpamayo2_edge.reference.vision import VisionTower, cu_seqlens_from_grid
from models.experimental.alpamayo2_edge.tt.model_config import residual_grid, sharded_memory_config
from models.experimental.alpamayo2_edge.tt.vision.attention import heads_width
from models.experimental.alpamayo2_edge.tt.vision.frames import (
    FrameGroup,
    FrameLayoutCache,
    pack_group,
    plan_groups,
    unpad_frames,
)
from models.experimental.alpamayo2_edge.weights import (
    PROJECTOR_PREFIX,
    VISION_PREFIX,
    checkpoint_state_dict,
    load_hf_config,
)

FRAME_HEIGHT, FRAME_WIDTH = 1080, 1920
CAMERAS = [camera for camera, count in CAMERA_FRAME_COUNTS.items() for _ in range(count)]
MODULE_PCC = 0.999
# The encoder and the tower compound every encoder layer; the projector takes the encoder's output.
ENCODER_PCC = 0.99
PROJECTOR_PCC = 0.99
MODEL_PCC = 0.99


@lru_cache
def vision_config() -> VisionConfig:
    num_layers = os.environ.get("ALPAMAYO_VISION_NUM_LAYERS")
    return VisionConfig.from_hf_config(load_hf_config(), num_hidden_layers=int(num_layers) if num_layers else None)


@lru_cache
def visual_state_dict() -> dict:
    num_layers = vision_config().num_hidden_layers
    return {
        k: v
        for k, v in checkpoint_state_dict(VISION_PREFIX).items()
        if not k.startswith("encoder.layers.") or int(k.split(".")[2]) < num_layers
    }


@lru_cache
def projector_state_dict() -> dict:
    return checkpoint_state_dict(PROJECTOR_PREFIX)


@lru_cache
def reference_tower() -> VisionTower:
    tower = VisionTower(vision_config())
    tower.visual.load_state_dict(visual_state_dict())
    tower.projector.load_state_dict(projector_state_dict())
    return tower.float().eval()


@lru_cache
def observation() -> tuple[torch.Tensor, torch.Tensor]:
    """``pixel_values`` ``[num_patches, patch_dim]`` and ``grid_thw`` for one observation."""
    generator = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (len(CAMERAS), 3, FRAME_HEIGHT, FRAME_WIDTH), dtype=torch.uint8, generator=generator)
    return preprocess_frames(frames, torch.tensor(CAMERAS))


@lru_cache
def groups() -> tuple[FrameGroup, ...]:
    """The tower's frame groups for one observation; needs only the frame grids, not the frames."""
    grids = torch.tensor([[1, *patch_grid(FRAME_HEIGHT, FRAME_WIDTH, camera)] for camera in CAMERAS])
    return tuple(plan_groups(grids))


GROUP_IDS = [f"group{i}" for i in range(len(groups()))]


@lru_cache
@torch.no_grad()
def reference_embeddings() -> torch.Tensor:
    return reference_tower().visual.embeddings(*observation())


@lru_cache
@torch.no_grad()
def reference_visual_output() -> torch.Tensor:
    return reference_tower().visual(*observation())


def group_rows(x: torch.Tensor, group: FrameGroup) -> torch.Tensor:
    """The rows of packed ``x`` that belong to ``group``."""
    return x[group.row_start : group.row_end]


def group_grid(group: FrameGroup) -> torch.Tensor:
    return observation()[1][group.frame_start : group.frame_end]


def reference_cu_seqlens(group: FrameGroup) -> torch.Tensor:
    return cu_seqlens_from_grid(group_grid(group))


def to_device(x: torch.Tensor, group: FrameGroup, device) -> ttnn.Tensor:
    """``group``'s packed ``[n, d]`` -> ``[1, 1, S, d]`` bf16 tiles in DRAM, laid out as the tower runs it."""
    return ttnn.from_torch(
        pack_group(x, group_grid(group)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def to_residual(x: torch.Tensor, group: FrameGroup, device) -> ttnn.Tensor:
    """Like ``to_device``, sharded like the residual stream."""
    tt = to_device(x, group, device)
    return ttnn.to_memory_config(
        tt, sharded_memory_config(tt.shape[-2], tt.shape[-1], residual_grid(device, vision_config().hidden_size))
    )


def group_layout(group: FrameGroup, device):
    """``group``'s ``FrameLayout``."""
    return FrameLayoutCache(device, heads_width(vision_config())).layout(group_grid(group))


def to_host(x: ttnn.Tensor, group: FrameGroup, merge: int = 1) -> torch.Tensor:
    """A ``[1, 1, S, d]`` device tensor back to ``group``'s packed float32 ``[n, d]``, frame padding dropped.

    ``merge`` is the number of patches per row: 4 for the projector's tokens.
    """
    host = ttnn.to_torch(x).reshape(-1, x.shape[-1]).float()
    return unpad_frames(host, group_grid(group), merge)


def assert_pcc(expected: torch.Tensor, actual: torch.Tensor, pcc: float):
    passed, message = comp_pcc(expected, actual, pcc)
    logger.info(f"PCC {message} (required {pcc})")
    assert passed, f"PCC {message} below {pcc}"
