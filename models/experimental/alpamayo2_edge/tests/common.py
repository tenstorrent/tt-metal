# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared inputs, reference activations and checks for the vision tower tests.

Inputs are one driving observation of synthetic frames: every camera of the driving
profile, at its frame count, at the camera resolution. The reference runs in float32
on the checkpoint's bf16 weights; each module test feeds the TTNN module the
reference's own input to that module, so a failure points at that module alone.
Module tests run on the largest frame group the tower forms, the one that sets the
L1 high-water mark.

``ALPAMAYO_VISION_NUM_LAYERS`` shortens the encoder for quick runs.
"""

import os
from functools import lru_cache

import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.experimental.alpamayo2_edge.reference.preprocessing import CAMERA_FRAME_COUNTS, preprocess_frames
from models.experimental.alpamayo2_edge.reference.vision import VisionConfig, VisionTower, cu_seqlens_from_grid
from models.experimental.alpamayo2_edge.tt.model_config import residual_memory_config
from models.experimental.alpamayo2_edge.tt.vision.model import FrameGroup, cu_window_seqlens, plan_groups
from models.experimental.alpamayo2_edge.weights import (
    PROJECTOR_PREFIX,
    VISION_PREFIX,
    load_hf_config,
    load_state_dict,
)

FRAME_HEIGHT, FRAME_WIDTH = 1080, 1920


@lru_cache
def vision_config() -> VisionConfig:
    num_layers = os.environ.get("ALPAMAYO_VISION_NUM_LAYERS")
    return VisionConfig.from_hf_config(load_hf_config(), num_hidden_layers=int(num_layers) if num_layers else None)


@lru_cache
def visual_state_dict() -> dict:
    num_layers = vision_config().num_hidden_layers
    return {
        k: v
        for k, v in load_state_dict(VISION_PREFIX).items()
        if not k.startswith("encoder.layers.") or int(k.split(".")[2]) < num_layers
    }


@lru_cache
def projector_state_dict() -> dict:
    return load_state_dict(PROJECTOR_PREFIX)


@lru_cache
def reference_tower() -> VisionTower:
    tower = VisionTower(vision_config())
    tower.visual.load_state_dict(visual_state_dict())
    tower.projector.load_state_dict(projector_state_dict())
    return tower.float().eval()


@lru_cache
def observation() -> tuple[torch.Tensor, torch.Tensor]:
    """``pixel_values`` ``[num_patches, patch_dim]`` and ``grid_thw`` for one observation."""
    cameras = torch.tensor([camera for camera, count in CAMERA_FRAME_COUNTS.items() for _ in range(count)])
    generator = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (len(cameras), 3, FRAME_HEIGHT, FRAME_WIDTH), dtype=torch.uint8, generator=generator)
    return preprocess_frames(frames, cameras)


@lru_cache
@torch.no_grad()
def reference_embeddings() -> torch.Tensor:
    return reference_tower().visual.embeddings(*observation())


@lru_cache
@torch.no_grad()
def reference_visual_output() -> torch.Tensor:
    return reference_tower().visual(*observation())


@lru_cache
def largest_group() -> FrameGroup:
    return max(plan_groups(observation()[1]), key=lambda g: g.num_patches)


def group_rows(x: torch.Tensor) -> torch.Tensor:
    """The rows of packed ``x`` that belong to the largest group."""
    group = largest_group()
    return x[group.row_start : group.row_end]


def group_grid() -> torch.Tensor:
    group = largest_group()
    return observation()[1][group.frame_start : group.frame_end]


def reference_cu_seqlens() -> torch.Tensor:
    return cu_seqlens_from_grid(group_grid())


def to_device(x: torch.Tensor, device) -> ttnn.Tensor:
    """``[n, d]`` -> ``[1, 1, S, d]`` bf16 tiles, zero-padded to the largest group's sequence length."""
    rows = largest_group().seq_len
    x = torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))
    return ttnn.from_torch(
        x.reshape(1, 1, rows, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def to_residual(x: torch.Tensor, device) -> ttnn.Tensor:
    """Like ``to_device``, sharded like the residual stream."""
    tt = to_device(x, device)
    return ttnn.to_memory_config(tt, residual_memory_config(tt.shape[-2], tt.shape[-1]))


def window_bounds(device) -> ttnn.Tensor:
    return ttnn.from_torch(
        cu_window_seqlens(group_grid(), largest_group().seq_len),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )


def to_host(x: ttnn.Tensor, rows: int) -> torch.Tensor:
    """First ``rows`` rows of a ``[1, 1, S, d]`` device tensor, as float32 ``[rows, d]``."""
    return ttnn.to_torch(x).reshape(-1, x.shape[-1])[:rows].float()


def assert_pcc(expected: torch.Tensor, actual: torch.Tensor, pcc: float = 0.99):
    passed, message = comp_pcc(expected, actual, pcc)
    logger.info(f"PCC {message} (required {pcc})")
    assert passed, f"PCC {message} below {pcc}"


def tokens_to_host(outputs: list[ttnn.Tensor], groups) -> torch.Tensor:
    """The tower's per-group token tensors, padding dropped, concatenated in frame order."""
    return torch.cat([to_host(out, group.num_tokens) for out, group in zip(outputs, groups)])
