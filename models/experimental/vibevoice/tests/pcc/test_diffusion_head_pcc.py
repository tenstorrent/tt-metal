# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Phase 1b — DiffusionHead PCC test.

Loads real prediction_head weights, runs reference PyTorch forward and TT forward,
asserts numeric metrics (PCC / allclose / Frobenius).
"""

import math

import pytest
import torch
import ttnn

from models.experimental.vibevoice.common.config import MODEL_PATH
from tt_py_test_utils_common.utils_for_testing import assert_numeric_metrics
from models.experimental.vibevoice.tt.load_weights import (
    load_vibevoice_state_dict,
    split_submodule_weights,
)
from models.experimental.vibevoice.tt.ttnn_diffusion_head import (
    preprocess_diffusion_head_weights,
    TTDiffusionHead,
)
from models.experimental.vibevoice.tt.vibevoice_config import load_vibevoice_model_config


@pytest.fixture(scope="module")
def loaded_weights():
    state_dict = load_vibevoice_state_dict(MODEL_PATH)
    return split_submodule_weights(state_dict)


@pytest.fixture(scope="module")
def vv_config():
    return load_vibevoice_model_config(MODEL_PATH)


def _reference_diffusion_head_forward(
    state: dict,
    x: torch.Tensor,
    t: torch.Tensor,
    condition: torch.Tensor,
    hidden_size: int = 1536,
    latent_size: int = 64,
    head_ffn_ratio: float = 3.0,
    frequency_embedding_size: int = 256,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    """Run reference VibeVoiceDiffusionHead forward using loaded weights."""
    from models.experimental.vibevoice.reference.modular.configuration_vibevoice import VibeVoiceDiffusionHeadConfig
    from models.experimental.vibevoice.reference.modular.modular_vibevoice_diffusion_head import VibeVoiceDiffusionHead

    cfg = VibeVoiceDiffusionHeadConfig(
        hidden_size=hidden_size,
        head_layers=len([k for k in state if k.startswith("layers.") and k.endswith(".norm.weight")]),
        head_ffn_ratio=head_ffn_ratio,
        rms_norm_eps=norm_eps,
        latent_size=latent_size,
    )
    model = VibeVoiceDiffusionHead(cfg)
    model.load_state_dict(state, strict=False)
    model.eval()
    with torch.no_grad():
        out = model(x, t, condition)
    return out


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [1], indirect=True)
def test_diffusion_head_pcc(mesh_device, loaded_weights, vv_config):
    torch.manual_seed(0)

    state = loaded_weights["diffusion_head"]
    cfg = vv_config.diffusion_head

    B = 2  # CFG batch layout
    latent_size = cfg.latent_size
    hidden_size = cfg.hidden_size

    # Fixed inputs
    x_torch = torch.randn(B, latent_size, dtype=torch.bfloat16)
    t_torch = torch.tensor([500.0, 500.0], dtype=torch.bfloat16)
    cond_torch = torch.randn(B, hidden_size, dtype=torch.bfloat16)

    # 1) Reference PyTorch forward
    ref_out = _reference_diffusion_head_forward(
        state,
        x_torch.to(torch.float32),
        t_torch.to(torch.float32),
        cond_torch.to(torch.float32),
        hidden_size=hidden_size,
        latent_size=latent_size,
        head_ffn_ratio=cfg.head_ffn_ratio,
        norm_eps=cfg.rms_norm_eps,
    )  # [B, latent_size]

    # 2) TT forward
    from models.experimental.vibevoice.tests.pcc.pcc_helpers import tt_weight_cache

    weights = preprocess_diffusion_head_weights(
        state,
        mesh_device,
        hidden_size=hidden_size,
        latent_size=latent_size,
        head_ffn_ratio=cfg.head_ffn_ratio,
        norm_eps=cfg.rms_norm_eps,
        num_layers=cfg.head_layers,
        weight_cache=tt_weight_cache("diffusion_head"),
    )
    head_tt = TTDiffusionHead(weights)

    # Reshape to [B, 1, 1, dim] for TTNN
    x_4d = x_torch.view(B, 1, 1, latent_size)
    t_4d = t_torch.view(B, 1, 1, 1)
    cond_4d = cond_torch.view(B, 1, 1, hidden_size)

    def to_tt(t: torch.Tensor) -> ttnn.Tensor:
        return ttnn.as_tensor(
            t,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    x_tt = to_tt(x_4d)
    t_tt = to_tt(t_4d)
    cond_tt = to_tt(cond_4d)

    out_tt = head_tt(x_tt, t_tt, cond_tt)
    out_torch = ttnn.to_torch(out_tt).to(torch.float32).view(B, latent_size)

    # Measured on BH (seed 0): PCC≈0.9958, rel-Frob≈0.090, max|Δ|≈0.104.
    assert_numeric_metrics(
        ref_out.to(torch.float32),
        out_torch,
        pcc_threshold=0.995,
        rtol=0.09,
        atol=0.12,
        frobenius_threshold=0.10,
    )


class _FrequencyTableOnly:
    """Weight cache that builds the frequency table and skips the checkpoint weights."""

    def as_tensor(self, name, build, **kwargs):
        return ttnn.from_torch(build(), **kwargs) if name == "freq_table" else None


@pytest.mark.parametrize("mesh_device", [1], indirect=True)
def test_timestep_embedding_at_large_timesteps(mesh_device):
    weights = preprocess_diffusion_head_weights({}, mesh_device, num_layers=0, weight_cache=_FrequencyTableOnly())
    head = TTDiffusionHead(weights)
    freqs = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float64) / 128)

    # Each of these values is exact in bfloat16, so all the error comes from the embedding.
    for timestep in (1000, 900, 752, 600, 500, 400, 250, 99):
        t_tt = ttnn.from_torch(
            torch.full((2, 1, 1, 1), timestep, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=mesh_device
        )
        actual = ttnn.to_torch(head._timestep_embedding(t_tt)).to(torch.float64)
        phase = timestep * freqs
        expected = torch.cat((phase.cos(), phase.sin())).expand_as(actual)
        error = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
        assert error < 0.01, f"timestep {timestep}: relative error {error:.4f}"
