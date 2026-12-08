# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Location of the real Mistral Large 4 checkpoint for the real-weight tests, and their shared inputs."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.attention import KVLatent, ml4_attention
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
    """The real checkpoint with float32 tensors, which the oracle computes in without a second copy."""
    return ML4Checkpoint(checkpoint_dir(), dtype=torch.float32)


def seeded_hidden(hidden_size: int, tokens: int, seed: int) -> torch.Tensor:
    """A unit-RMS stand-in for a normalized layer input, ``[1, tokens, hidden_size]``."""
    return torch.randn(1, tokens, hidden_size, generator=torch.Generator().manual_seed(seed))


def causal_selection(tokens: int, index_topk: int, seed: int) -> torch.Tensor:
    """A valid top-k for a layer that reuses one: every causal key while few exist, then a random subset."""
    generator = torch.Generator().manual_seed(seed)
    topk = torch.full((1, tokens, index_topk), -1, dtype=torch.int64)
    for position in range(tokens):
        available = position + 1
        if available <= index_topk:
            topk[0, position, :available] = torch.arange(available)
        else:
            topk[0, position] = torch.randperm(available, generator=generator)[:index_topk]
    return topk


def source_latent(checkpoint: ML4Checkpoint, layer: int, lerope_alpha: torch.Tensor, tokens: int) -> KVLatent | None:
    """The latent KV a KV-sharing layer reads, from its source layer on a seeded input; None for other layers."""
    dims = checkpoint.dims
    if not dims.shares_kv(layer):
        return None
    source = dims.kv_source_layers[layer]
    weights = checkpoint.attention(source)
    return ml4_attention(
        dims,
        source,
        weights,
        seeded_hidden(dims.hidden_size, tokens, seed=source),
        lerope_alpha=lerope_alpha,
        prev_topk=None if dims.runs_indexer[source] else causal_selection(tokens, dims.index_topk, seed=source),
    ).state.kv
