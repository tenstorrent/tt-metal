# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The prepared inputs of one driving sample, as the TT model takes them.

The official package prepares them (prompt, image patches, history tokens, M-RoPE positions) in the reference
environment: `validation/prepare_inputs.py` for camera frames, `validation/capture_official.py` for the tests'
samples. This module holds only the format, its file form, and the seeded synthetic sample both scripts start from.
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch

# Frames per camera id of the driving profile: 5 from the front and telephoto cameras, 3 from the other four.
CAMERA_FRAME_COUNTS = {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}
HISTORY_STEPS = 20


@dataclass
class ModelInputs:
    input_ids: torch.Tensor  # [B, S] int64, history tokens fused
    attention_mask: torch.Tensor  # [B, S] int64
    mm_token_type_ids: torch.Tensor  # [B, S] int64: 1 on image tokens
    patches: torch.Tensor  # [N, 768] float32 normalized, block-major rows, (y, x, channel) within a patch
    image_grid_thw: torch.Tensor  # [I, 3] int64
    position_ids: torch.Tensor  # [3, B, S] int64
    rope_deltas: torch.Tensor  # [B, 1] int64
    ego_history_xyz: torch.Tensor  # [B, 20, 3] float32
    ego_history_rot: torch.Tensor  # [B, 20, 3, 3] float32


def save_inputs(inputs: ModelInputs, path: Path) -> None:
    torch.save(asdict(inputs), path)


def inputs_from(data: dict) -> ModelInputs:
    """`ModelInputs` from its fields, as `save_inputs` writes them and the capture stores them."""
    names = {field.name for field in fields(ModelInputs)}
    if set(data) != names:
        raise ValueError(f"prepared inputs need exactly the fields {sorted(names)}, got {sorted(data)}")
    return ModelInputs(**data)


def load_inputs(path: Path) -> ModelInputs:
    return inputs_from(torch.load(path, weights_only=True))


def straight_history(speed_mps: float, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """[20, 3] xyz and [20, 3, 3] rotations, `dt` seconds apart, of a car driving straight along +x at `speed_mps` and
    ending at the origin."""
    xyz = torch.zeros(HISTORY_STEPS, 3)
    xyz[:, 0] = torch.arange(-(HISTORY_STEPS - 1), 1, dtype=torch.float32) * (speed_mps * dt)
    return xyz, torch.eye(3).expand(HISTORY_STEPS, 3, 3).contiguous()


def synthetic_sample(seed: int, src_hw: tuple[int, int] = (1080, 1920)) -> dict:
    """A driving sample in the official format with seeded uniform-noise images.

    22 camera-major frames (cameras 1 and 6 at -2, -1, -0.5, -0.1, 0 s; cameras 0, 2, 3, 5 at -1, -0.1, 0 s) and a
    straight 10 m/s ego history of 20 poses at 0.1 s steps, expressed in the ego frame at t0.
    """
    t0_us = 5_100_000
    cameras, timestamps = [], []
    for camera, count in CAMERA_FRAME_COUNTS.items():
        offsets = [-2_000_000, -1_000_000, -500_000, -100_000, 0] if count == 5 else [-1_000_000, -100_000, 0]
        cameras += [camera] * count
        timestamps += [t0_us + offset for offset in offsets]
    generator = torch.Generator().manual_seed(seed)
    images = torch.randint(0, 256, (len(cameras), 1, 3, *src_hw), dtype=torch.uint8, generator=generator)
    xyz, rot = straight_history(10.0, 0.1)
    return {
        "image_frames": images,
        "camera_indices": torch.tensor(cameras, dtype=torch.int64),
        "absolute_timestamps": torch.tensor(timestamps, dtype=torch.int64),
        "ego_history_xyz": xyz[None],
        "ego_history_rot": rot[None],
        "nav_text": ["Continue straight."],
    }
