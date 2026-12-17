# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Location of the real Mistral Large 4 checkpoint for the real-weight tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import INDEX_FILE, ML4Checkpoint

CHECKPOINT_ENV = "ML4_CHECKPOINT_DIR"
DEFAULT_CHECKPOINT_DIR = "/mnt/models/mistralai/Mistral-Large-4-1T-A52B"

# The layer kinds real-weight checks cover: dense FFN (0), MoE (1), NoPE (3), reused top-k (17),
# the NoPE layer whose latent KV later layers read (35), and the first layer that reads it (39).
REAL_LAYERS = (0, 1, 3, 17, 35, 39)


def checkpoint_dir() -> Path:
    """The checkpoint directory; skips the calling test when the host has no checkpoint."""
    directory = Path(os.environ.get(CHECKPOINT_ENV, DEFAULT_CHECKPOINT_DIR))
    if not (directory / INDEX_FILE).is_file():
        pytest.skip(f"no Mistral Large 4 checkpoint at {directory} (set {CHECKPOINT_ENV})")
    return directory


def open_checkpoint() -> ML4Checkpoint:
    """The real checkpoint with float32 tensors."""
    return ML4Checkpoint(checkpoint_dir(), dtype=torch.float32)
