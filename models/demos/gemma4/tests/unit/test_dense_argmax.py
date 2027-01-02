# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The speculative decoder's dense token pick (SpeculativeDecoder._argmax_last), which does not pad to 32 rows.

Single chip, no checkpoint."""

import pytest
import torch

import ttnn
from models.demos.gemma4.tt.spec_decode import SpeculativeDecoder

SINGLE_CHIP = [pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip")]
VOCAB = 262144


@pytest.mark.parametrize("rows", [1, 4], ids=["drafter", "verify"])
@pytest.mark.parametrize("mesh_device, device_params", SINGLE_CHIP, indirect=True)
def test_token_pick_matches_host_argmax(mesh_device, device_params, rows, monkeypatch):
    """One planted maximum per row (first, last, middle, scattered position) at the real vocab width."""
    monkeypatch.delenv("GEMMA4_ARGMAX_PAD32", raising=False)
    winners = [VOCAB // 2 + 13] if rows == 1 else [0, VOCAB - 1, VOCAB // 2, 104742]
    t = -torch.rand(1, 1, rows, VOCAB, generator=torch.Generator().manual_seed(rows)) * 0.5 - 0.5
    t[0, 0, torch.arange(rows), torch.tensor(winners)] = 1.0
    logits = ttnn.from_torch(t, device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    out = SpeculativeDecoder.__new__(SpeculativeDecoder)._argmax_last(logits, rows)
    assert tuple(out.shape) == (1, 1, rows)
    assert ttnn.to_torch(out).reshape(-1).tolist() == winners
