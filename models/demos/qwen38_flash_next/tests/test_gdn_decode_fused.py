# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused GDN decode op (ttnn.transformer.gdn_decode) against a float64 torch reference on Galaxy (8, 4).

The state starts random and is carried through several decode steps on the device, updated in place;
output and state must match the reference at every step.
q and k go in raw, with a different length per (user, head) and one all-zero head, so the op's l2 norm
and q scaling are checked too.
"""
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc

H, K, V = 12, 128, 128
SCALE = K**-0.5  # q scale, as in the model (TPGatedDeltaNet.scale)
EPS = 1e-6  # l2 norm epsilon, as in l2_norm_ttnn
STEPS = 8
PCC = 0.9999


def _upload(mesh_device, x, memory_config):
    return ttnn.from_torch(
        x,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _device0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()


def _reference_step(q, k, v, beta, g, h):
    # The op gets raw q and k: l2-normalize both and scale q, as l2_norm_ttnn and the model did before the op.
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + EPS) * SCALE
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + EPS)
    q, k, v, beta, decay = q[:, 0], k[:, 0], v[:, 0], beta[:, 0], g[:, 0].exp()
    delta = v - decay[..., None] * torch.einsum("bhk,bhkv->bhv", k, h)
    qk = (q * k).sum(-1)
    o = decay[..., None] * torch.einsum("bhk,bhkv->bhv", q, h) + (beta * qk)[..., None] * delta
    h = decay[..., None, None] * h + torch.einsum("bhk,bhv->bhkv", k, beta[..., None] * delta)
    return o[:, None], h


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("state_memory", ["dram", "l1"])
@pytest.mark.parametrize("batch", [32, 1])
def test_gdn_decode_fused_matches_reference(mesh_device, batch, state_memory):
    state_mc = ttnn.DRAM_MEMORY_CONFIG if state_memory == "dram" else ttnn.L1_MEMORY_CONFIG
    gen = torch.Generator().manual_seed(0)
    h_ref = (torch.randn(batch, H, K, V, generator=gen) * 0.1).double()
    h_dev = _upload(mesh_device, h_ref.float(), state_mc)
    h_addr = h_dev.buffer_address()

    for step in range(STEPS):
        # Raw q and k, each (user, head) vector with its own length, so the op's l2 norm has real work to do.
        # Head 0 is all zeros: only eps keeps its norm finite.
        q = torch.randn(batch, 1, H, K, generator=gen) * (0.5 + 3 * torch.rand(batch, 1, H, 1, generator=gen))
        k = torch.randn(batch, 1, H, K, generator=gen) * (0.5 + 3 * torch.rand(batch, 1, H, 1, generator=gen))
        q[:, :, 0] = 0
        k[:, :, 0] = 0
        v = torch.randn(batch, 1, H, V, generator=gen)
        beta = torch.rand(batch, 1, H, generator=gen)
        g = -torch.rand(batch, 1, H, generator=gen) * 2

        dev = [_upload(mesh_device, x, ttnn.L1_MEMORY_CONFIG) for x in (q, k, v, beta, g)]
        o_dev = ttnn.transformer.gdn_decode(*dev, h_dev, scale=SCALE)
        for t in dev:
            ttnn.deallocate(t)
        o_ref, h_ref = _reference_step(q.double(), k.double(), v.double(), beta.double(), g.double(), h_ref)

        o, h = _device0(o_dev), _device0(h_dev)
        ttnn.deallocate(o_dev)
        assert h_dev.buffer_address() == h_addr, "state must be updated in place"
        assert o.shape == (batch, 1, H, V)
        o_pcc, h_pcc = pcc(o, o_ref), pcc(h, h_ref)
        print(
            f"step {step}: o pcc {o_pcc:.7f} max|diff| {(o - o_ref).abs().max():.2e}, "
            f"h pcc {h_pcc:.7f} max|diff| {(h - h_ref).abs().max():.2e}"
        )
        assert o_pcc >= PCC, f"step {step}: output PCC {o_pcc:.7f} < {PCC}"
        assert h_pcc >= PCC, f"step {step}: state PCC {h_pcc:.7f} < {PCC}"
