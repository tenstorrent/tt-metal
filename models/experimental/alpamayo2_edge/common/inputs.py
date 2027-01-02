# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The prepared inputs of one driving sample, as the TT model takes them, and their file form.

The official package prepares them (prompt, image patches, history tokens, M-RoPE positions) in the capture
environment: `validation/prepare_inputs.py` for camera frames, `validation/capture_official.py` for the tests'
samples.
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch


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
