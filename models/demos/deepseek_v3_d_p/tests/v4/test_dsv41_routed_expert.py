# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal, measure_accuracy
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_expert import TtV41RoutedExpert


def _run(device, x, routes, w1, w2, w3, limit):
    expert = TtV41RoutedExpert(device, w1=w1, w2=w2, w3=w3, swiglu_limit=limit)
    inputs = [ttnn.from_torch(t, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16) for t in (x, routes)]
    actual = ttnn.to_torch(expert(*inputs))
    assert actual.shape == x.shape and actual.dtype == torch.bfloat16
    assert_equal(actual, ttnn.to_torch(expert(*inputs)), name="repeat")
    return actual.float()


def test_routed_clamps_and_weighting(device) -> None:
    x = torch.eye(32)[:3]
    w1 = torch.zeros(32, 32)
    w1[:5, :3] = torch.tensor([16, 16, -16, 10, 10])[:, None]
    w3 = torch.zeros_like(w1)
    w3[:5, :3] = torch.tensor([16, -16, 10, 1, 3])[:, None]
    w2 = torch.eye(32)
    w2[3, 3:5] = torch.tensor([3, -1])
    routes = torch.tensor([[1.0], [0.333984375], [0.0]])
    actual = _run(device, x, routes, w1, w2, w3, 10.0)
    # The positive gate saturates, the negative gate stays below -10.
    saturated = (routes * torch.tensor([100.0, -100.0])).bfloat16().float()
    torch.testing.assert_close(actual[:, :2], saturated, atol=0, rtol=0)
    # A symmetric gate clamp would produce SiLU(-10) * 10 = -0.00454 instead of -0.000018.
    print("negative gate", actual[:, 2])
    assert actual[:, 2].abs().max() < 0.001
    # BF16 rounds the two weighted channels to 3.34375 and 10. Weighting after
    # w2 would give zero because the unweighted channels cancel exactly.
    torch.testing.assert_close(actual[:, 3], torch.tensor([0.0, 0.03125, 0.0]), atol=0, rtol=0)


def test_routed_checkpoint(device) -> None:
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    limit = json.loads((root / "config.json").read_text())["text_config"]["swiglu_limit"]
    with safe_open(chunk / "layer_02.safetensors", framework="pt") as taps:
        weights = taps.get_slice("router")[:, 7]
        rows = weights.nonzero().flatten()[:33]
        routes = weights[rows, None]
        x = taps.get_slice("ffn_norm")[: int(rows[-1]) + 1][rows]
    names = [f"layers.2.ffn.experts.7.w{i}.weight" for i in (1, 2, 3)]
    params = PrefillCheckpoint(root).load(*names)
    w1, w2, w3 = (params[name] for name in names)
    # Frozen native _swiglu on the supplied rows, before any expert sum.
    h = F.silu(F.linear(x, w1).clamp_max(limit)) * F.linear(x, w3).clamp(-limit, limit)
    expected = F.linear(routes * h, w2)
    actual = _run(device, x, routes, w1, w2, w3, limit)
    # Blackhole c8d025e895c device.j2UB9A, s56320_c5120 chunk_10, 33 selected rows.
    # Worst per-row PCC 0.999986, NRMSE 0.005863 and relative Linf 0.02816.
    result = measure_accuracy(
        expected, actual, name="routed", pcc_threshold=0.99995, nrmse_threshold=0.01, linf_threshold=0.05, slice_dim=0
    )
    print(result)
    assert result.ok, result.failures
