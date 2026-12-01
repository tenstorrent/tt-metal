# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM53MLP's decode step (gate_up / down against DRAM WIDTH_SHARDED weights, ``DecodeLinear``) on one 1 x 4 TP
stage, graded against torch on random weights."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.experimental.glm53.tests.helpers import pcc
from models.experimental.glm53.tt.common import TPContext, WeightLoader
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.mlp import GLM53MLP

CFG = Glm53Config()
HIDDEN = CFG.hidden_size


@pytest.mark.parametrize(
    "intermediate", [CFG.moe_intermediate_size, CFG.intermediate_size], ids=["shared_expert", "dense"]
)
def test_decode_mlp_matches_reference(stage, intermediate):
    torch.manual_seed(0)
    ctx = TPContext(stage)
    prefix = "mlp"
    w_gate = torch.randn(intermediate, HIDDEN) * 0.02
    w_up = torch.randn(intermediate, HIDDEN) * 0.02
    w_down = torch.randn(HIDDEN, intermediate) * 0.02
    src = {
        f"{prefix}.gate_proj.weight": w_gate,
        f"{prefix}.up_proj.weight": w_up,
        f"{prefix}.down_proj.weight": w_down,
    }
    mlp = GLM53MLP(ctx, src, prefix, WeightLoader(ctx, None, "test"), CFG.swiglu_limit, "mlp")
    for mm in (mlp.gate_up_mm, mlp.down_mm):
        assert mm.w_ds is not None
        assert mm.w_ds.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED

    x = torch.randn(1, 1, 32, HIDDEN)
    out = mlp.decode_forward(ctx.upload(x))
    got = ctx.download(out).float().reshape(32, HIDDEN)

    xf = x.reshape(32, HIDDEN)
    ref = (F.silu(xf @ w_gate.t()) * (xf @ w_up.t())) @ w_down.t()
    assert pcc(got, ref) > 0.99, f"PCC {pcc(got, ref):.5f}"
