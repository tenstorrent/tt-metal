# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.validation_helpers import score_activation
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_router import TtLocalRouter
from models.demos.deepseek_v3_d_p.tt.v4.weights import load_checkpoint_tensors


def _check(device, x, weight, bias, golden=None):
    router = TtLocalRouter(device, weight=weight, bias=bias)
    inputs = ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT)
    weights, ids = router(inputs)
    assert weights.dtype == ttnn.bfloat16 and ids.dtype == ttnn.uint16
    weights, ids = ttnn.to_torch(weights).float(), ttnn.to_torch(ids).long()
    assert weights.shape == ids.shape == (len(x), 6)
    assert ((ids >= 0) & (ids < 384)).all()
    assert (ids.sort().values.diff() > 0).all()
    assert (weights > 0).all()
    repeat_weights, repeat_ids = router(inputs)
    assert torch.equal(ids, ttnn.to_torch(repeat_ids).long())
    assert torch.equal(weights, ttnn.to_torch(repeat_weights).float())

    scores = score_activation(x.float() @ weight.float().T, "sqrtsoftplus")
    ranked = scores + bias
    # Condition on the actual winners so a close sixth/seventh swap cannot mask a weighting error.
    chosen = scores.gather(1, ids)
    expected = chosen / (chosen.sum(1, keepdim=True) + 1e-20) * 1.5
    weight_error = (weights - expected).abs().max().item()
    sum_error = (weights.sum(1) - 1.5).abs().max().item()
    print(f"{len(x)} rows: {weight_error=:.7g} {sum_error=:.7g}")
    if golden is None:
        assert torch.equal(ids, torch.tensor([383, 3, 73, 139, 201, 5]).expand_as(ids))
    else:
        hits = golden.gather(1, ids).count_nonzero().item()
        regret = (ranked.topk(6).values[:, -1] - ranked.gather(1, ids).amin(1)).max().item()
        print(f"Frozen hits={hits}/{ids.numel()} {regret=:.7g}")
        # Proposed Blackhole bars, f5aa8d8b4b0, s56320_c5120 chunk_10, 512 rows per layer.
        # L0/L14 hit 3067/3072 and 3071/3072, matching the BF16-input Torch replay.
        # No lost score on replay (smallest cut gap 3.24e-5). BF16 bias loses up to 0.053.
        assert hits >= 0.997 * ids.numel()
        assert regret <= 2e-5
    # Same run including 32 tie rows, worst absolute weight/sum errors 0.003139/0.004883.
    # Including bias in the weights gives >0.5 maximum error on both checkpoint layers.
    assert weight_error <= 0.005
    assert sum_error <= 0.008


def test_router_ties(device):
    # Promote a negative logit above the four leaders. Experts 5 and 320 tie for sixth.
    x = torch.zeros(32, 5120, dtype=torch.bfloat16)
    x[:, 0] = 1
    weight = torch.full((384, 5120), -4, dtype=torch.bfloat16)
    weight[[3, 73, 139, 201, 5, 320, 383], 0] = torch.tensor([5, 4, 3, 2, 1, 1, -1], dtype=weight.dtype)
    bias = torch.zeros(384)
    bias[383] = 3
    _check(device, x, weight, bias)


@pytest.mark.parametrize("layer", [0, 14])
def test_router_checkpoint(device, layer):
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK and DSV41_HF for native router taps")
    prefix = f"layers.{layer}.ffn.gate."
    params = load_checkpoint_tensors(Path(os.environ["DSV41_HF"]), [prefix + "weight", prefix + "bias"])
    with safe_open(Path(os.environ["DSV41_GOLDEN_CHUNK"]) / f"layer_{layer:02d}.safetensors", framework="pt") as taps:
        x = taps.get_slice("ffn_norm")[:512].bfloat16()
        golden = taps.get_slice("router")[:512]
    _check(device, x, params[prefix + "weight"], params[prefix + "bias"], golden)
