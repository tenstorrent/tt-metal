# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reordered GDN decode recurrence against the current one on Galaxy (8, 4), per-device Flash-Next shapes.

Both recurrences start from the same random state and run the same inputs for several consecutive decode
steps, each carrying its own state; output and state must match at every step. Between steps the states wait
in DRAM: at 32 users per row two L1-resident states plus the current recurrence's temporaries overflow L1.
"""
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import (
    recurrent_gated_delta_rule_decode_reordered_ttnn,
    recurrent_gated_delta_rule_decode_ttnn,
)

H, K, V = 12, 128, 128
STEPS = 8
PCC = 0.9999


def _upload(mesh_device, x, dtype, memory_config=ttnn.L1_MEMORY_CONFIG):
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _device0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("batch", [32, 1])
def test_gdn_decode_reorder_matches_current(mesh_device, batch):
    g = torch.Generator().manual_seed(0)
    state = torch.randn(batch, H, K, V, generator=g) * 0.1
    h_current = _upload(mesh_device, state, ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)
    h_reordered = _upload(mesh_device, state, ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)

    for step in range(STEPS):
        inputs = {
            "q": torch.randn(batch, 1, H, K, generator=g),
            "k": torch.randn(batch, 1, H, K, generator=g),
            "v": torch.randn(batch, 1, H, V, generator=g),
            "beta": torch.rand(batch, 1, H, generator=g),
            "g": -torch.rand(batch, 1, H, generator=g) * 2,
        }
        outs = {}
        for name, fn, h in [
            ("current", recurrent_gated_delta_rule_decode_ttnn, h_current),
            ("reordered", recurrent_gated_delta_rule_decode_reordered_ttnn, h_reordered),
        ]:
            dev = {key: _upload(mesh_device, x, ttnn.bfloat16) for key, x in inputs.items()}
            o, h_l1 = fn(**dev, scale=K**-0.5, initial_state=h, device=mesh_device, high_precision=True)
            ttnn.deallocate(h)
            h = ttnn.to_memory_config(h_l1, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(h_l1)
            outs[name] = (o, h)
        o_current, h_current = outs["current"]
        o_reordered, h_reordered = outs["reordered"]

        o_a, o_b = _device0(o_current), _device0(o_reordered)
        h_a, h_b = _device0(h_current), _device0(h_reordered)
        assert o_a.shape == o_b.shape == (batch, 1, H, V)
        o_pcc, h_pcc = pcc(o_a, o_b), pcc(h_a, h_b)
        print(
            f"step {step}: o pcc {o_pcc:.7f} max|diff| {(o_a - o_b).abs().max():.2e}, "
            f"h pcc {h_pcc:.7f} max|diff| {(h_a - h_b).abs().max():.2e}"
        )
        assert o_pcc >= PCC, f"step {step}: output PCC {o_pcc:.7f} < {PCC}"
        assert h_pcc >= PCC, f"step {step}: state PCC {h_pcc:.7f} < {PCC}"
