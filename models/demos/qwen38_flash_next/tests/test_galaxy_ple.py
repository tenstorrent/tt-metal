# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Galaxy TTNN PLE prefill integration test against a PyTorch reference.

Run on a 32-chip Blackhole Galaxy. The existing galaxy fixture skips otherwise.
This validates the implementation's mathematical operations, not independent
Hugging Face weight loading or model-level parity.
"""
import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, per_device
from models.demos.qwen38_flash_next.tt.ple import PLEConfig, Qwen38PLE


def _weights(cfg, seed=17):
    g = torch.Generator().manual_seed(seed)
    c = cfg.channels

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.04

    return {
        "key_proj.weight": rand(c, cfg.embed_dim),
        "value_proj.weight": rand(cfg.hidden, cfg.embed_dim),
        "norm_key.weight": rand(c),
        "norm_query.weight": rand(c),
        "norm_conv.weight": rand(c),
        "conv1d.weight": rand(c, 1, cfg.conv_kernel_size),
    }


def _group_rms(x, scale, cfg):
    b, t, c = x.shape
    grouped = x.reshape(b, t, cfg.hc_count, cfg.hidden).float()
    normalized = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + cfg.eps)
    return (normalized.reshape(b, t, c) * (1 + scale).reshape(1, 1, c)).to(x.dtype)


def _reference(hyper_input, embedding, sd, cfg):
    """Reference for the intended PLE formula, using BF16 inputs/weights."""
    key = F.linear(embedding.float(), sd["key_proj.weight"].float()).to(torch.bfloat16)
    value = F.linear(embedding.float(), sd["value_proj.weight"].float()).to(torch.bfloat16)
    key = _group_rms(key, sd["norm_key.weight"], cfg)
    query = _group_rms(hyper_input, sd["norm_query.weight"], cfg)
    k = key.reshape(1, -1, cfg.hc_count, cfg.hidden).float()
    q = query.reshape(1, -1, cfg.hc_count, cfg.hidden).float()
    dot = (k * q).sum(dim=-1, keepdim=True) / (cfg.hidden**0.5)
    signed_sqrt = dot.sign() * dot.abs().clamp_min(1e-6).sqrt()
    gate = signed_sqrt.sigmoid()
    gated = (value.float().unsqueeze(2) * gate).reshape(1, -1, cfg.channels).to(torch.bfloat16)
    normed = _group_rms(gated, sd["norm_conv.weight"], cfg)
    # Left padding provides zero history for prefill.
    x = normed.transpose(1, 2).float()
    conv = F.conv1d(
        F.pad(x, (cfg.history_len, 0)),
        sd["conv1d.weight"].float(),
        groups=cfg.channels,
        dilation=cfg.conv_dilation,
    ).transpose(1, 2)
    injection = gated.float() + F.silu(conv)
    next_history = F.pad(normed, (0, 0, cfg.history_len, 0))[:, -cfg.history_len :, :]
    return injection.to(torch.bfloat16), next_history.to(torch.bfloat16)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", [32, 64], ids=["prefill32", "prefill64"])
def test_ple_prefill_galaxy_matches_reference(mesh_device, tokens):
    """Each chip's PLE output and history must match the shared CPU reference."""
    cfg = PLEConfig(hidden=32, hc_count=4, embed_dim=64)
    sd = _weights(cfg)
    ple = Qwen38PLE(mesh_device, cfg, sd)
    g = torch.Generator().manual_seed(29 + tokens)
    # Qwen38PLE.forward currently requires a single [1,1,N,C] input replicated
    # across the whole mesh, rather than distinct data per mesh row.
    hyper = torch.randn(1, tokens, cfg.channels, generator=g).to(torch.bfloat16)
    embed = torch.randn(1, tokens, cfg.embed_dim, generator=g).to(torch.bfloat16)
    hyper_tt = ttnn.from_torch(
        hyper.unsqueeze(1),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    embed_tt = ttnn.from_torch(
        embed.unsqueeze(1),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    injection_tt, history_tt = ple.forward(hyper_tt, embed_tt)
    injection = per_device(mesh_device, injection_tt)
    history = per_device(mesh_device, history_tt)
    expected_injection, expected_history = _reference(hyper, embed, sd, cfg)
    rows = mesh_device.shape[0]
    # per_device() expects one leading row and column dimension per device.
    assert_rows_match(injection, expected_injection.unsqueeze(0).expand(rows, -1, -1, -1), 0.99, "PLE injection")
    assert_rows_match(history, expected_history.unsqueeze(0).expand(rows, -1, -1, -1), 0.99, "PLE conv history")


@pytest.mark.parametrize("seed", [17])
def test_hf_ple_reference_initialization(seed):
    """Verify that the shared official HF PLE reference can be constructed."""
    cfg = ref.text_config(
        hidden_size=32,
        ple_embed_dim=64,
        hc_count=4,
        hc_lowrank=16,
    )
    hf_ple = ref.ple(cfg, seed=seed, layer_idx=1, ple_layer_index=0)

    assert isinstance(hf_ple, torch.nn.Module)
    assert not hf_ple.training
