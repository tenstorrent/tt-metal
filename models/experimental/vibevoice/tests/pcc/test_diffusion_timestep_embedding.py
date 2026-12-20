# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace

import pytest
import torch

from models.experimental.vibevoice.tt import ttnn_diffusion_head


# This test runs on the CPU, so it must not wait for the downloads in conftest.py.
@pytest.fixture(scope="session", autouse=True)
def vibevoice_demo_resources():
    pass


@pytest.fixture(scope="session", autouse=True)
def vibevoice_model_weights():
    pass


def test_diffusion_timestep_embedding_precision(monkeypatch):
    class FrequencyTableCache:
        @staticmethod
        def as_tensor(name, build, *, dtype, **kwargs):
            if name == "freq_table":
                return build().to(dtype)

    cpu_ttnn = SimpleNamespace(
        Tensor=torch.Tensor,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        TILE_LAYOUT=object(),
        DRAM_MEMORY_CONFIG=object(),
        typecast=lambda tensor, dtype, **kwargs: tensor.to(dtype),
        mul=lambda lhs, rhs, **kwargs: torch.mul(lhs, rhs),
        cos=lambda tensor, **kwargs: torch.cos(tensor),
        sin=lambda tensor, **kwargs: torch.sin(tensor),
        concat=lambda tensors, dim, **kwargs: torch.cat(tensors, dim=dim),
    )
    monkeypatch.setattr(ttnn_diffusion_head, "ttnn", cpu_ttnn)
    weights = ttnn_diffusion_head.preprocess_diffusion_head_weights(
        {}, device=None, num_layers=0, weight_cache=FrequencyTableCache()
    )
    timesteps = torch.tensor([999, 599], dtype=torch.bfloat16).view(2, 1, 1, 1)
    actual = ttnn_diffusion_head.TTDiffusionHead(weights)._timestep_embedding(timesteps)

    frequencies = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
    phase = timesteps.float() * frequencies
    expected = torch.cat([phase.cos(), phase.sin()], dim=-1).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
