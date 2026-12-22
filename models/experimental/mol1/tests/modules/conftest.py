# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures and helpers for Mol-1 Stage 2c module unit tests."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

import ttnn
from models.experimental.mol1.tests.utils import ensure_mol1_src_on_path


@pytest.fixture(scope="module")
def mesh_1x1():
    """Module-scoped 1x1 MeshDevice for fast Stage 2c single-chip module unit tests."""
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)


def randomize_module_params(module: nn.Module, seed: int) -> None:
    """Replace zero-initialized weights/biases in upstream Mol-1 modules with well-conditioned random values.

    Upstream Mol-1 initializes gating, output projections, and biases to zero (e.g. AdaLN-Zero,
    recycling projections, linear_o, LayerNorm biases). Randomizing all trainable parameters ensures
    every sub-layer, gate, bias, and residual path is strictly exercised in unit tests.
    Preserves non-trainable frozen buffers/parameters (like FourierEmbedding w/b, ConfidenceHead bins)
    when ``requires_grad=False``.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2:
                fan_in = param.shape[-1]
                std = min(0.08, 0.8 / math.sqrt(max(1, fan_in)))
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * std)
            elif "norm" in name and name.endswith("weight"):
                param.copy_(1.0 + 0.1 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
            else:
                param.copy_(0.1 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
    module.eval()


def to_ttnn(
    t: torch.Tensor,
    mesh_device: ttnn.MeshDevice,
    dtype: ttnn.DataType,
    layout: ttnn.Layout = ttnn.TILE_LAYOUT,
) -> ttnn.Tensor:
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    return ttnn.from_torch(
        t.detach().to(dtype=torch_dtype).contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh_device,
    )


def from_ttnn(t: ttnn.Tensor) -> torch.Tensor:
    return ttnn.to_torch(t).float()


__all__ = [
    "ensure_mol1_src_on_path",
    "from_ttnn",
    "mesh_1x1",
    "randomize_module_params",
    "to_ttnn",
]
