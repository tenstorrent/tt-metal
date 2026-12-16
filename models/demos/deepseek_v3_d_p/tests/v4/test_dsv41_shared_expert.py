# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal, measure_accuracy
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_expert import TtV41SharedExpert


def test_shared_clamps_and_projection(device) -> None:
    x = torch.eye(32)[:2]
    w1 = torch.zeros(64, 32)
    w1[:2, :2] = 16
    w3 = torch.zeros_like(w1)
    w3[:2, :2] = torch.tensor([[16, 0], [-16, 2]])
    w2 = torch.zeros(32, 64)
    w2[0, :2] = torch.tensor([2, -1])
    expert = TtV41SharedExpert(device, w1=w1, w2=w2, w3=w3, swiglu_limit=10.0)
    actual = expert(ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16))
    # BF16 SiLU(10) rounds to 10. Down projects [100, -100] and [0, 20].
    expected = torch.zeros_like(x, dtype=torch.bfloat16)
    expected[:, 0] = torch.tensor([300, -20])
    assert_equal(expected, ttnn.to_torch(actual), name="shared")


def test_shared_checkpoint(device) -> None:
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    limit = json.loads((root / "config.json").read_text())["text_config"]["swiglu_limit"]
    with safe_open(chunk / "layer_02.safetensors", framework="pt") as taps:
        x = taps.get_slice("ffn_norm")[:33]
        expected = taps.get_slice("shared_out")[:33]
    names = [f"layers.2.ffn.shared_experts.w{i}.weight" for i in (1, 2, 3)]
    params = PrefillCheckpoint(root).load(*names)
    w1, w2, w3 = (params[name] for name in names)
    expert = TtV41SharedExpert(device, w1=w1, w2=w2, w3=w3, swiglu_limit=limit)
    inputs = ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    actual = ttnn.to_torch(expert(inputs))
    assert actual.shape == x.shape and actual.dtype == torch.bfloat16
    assert_equal(actual, ttnn.to_torch(expert(inputs)), name="repeat")
    # BF16 device intermediates vs Frozen native FP32 shared_out (no TP reduction).
    # Blackhole f75fb885d2e device.8d5If0, s56320_c5120 chunk_10, 33 rows.
    # Worst row PCC 0.999989, NRMSE 0.004945 and relative Linf 0.04484.
    result = measure_accuracy(
        expected,
        actual.float(),
        name="shared",
        pcc_threshold=0.99995,
        nrmse_threshold=0.01,
        linf_threshold=0.05,
        slice_dim=0,
    )
    print(result)
    assert result.ok, result.failures
