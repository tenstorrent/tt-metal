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
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_combine import TtV41Combine, routing_counts


def _tap():
    return safe_open(Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_02.safetensors", framework="pt")


def test_routing_skew(expect_error) -> None:
    with _tap() as taps:
        routes = taps.get_tensor("router")
    counts = routing_counts(routes.topk(6).indices)
    assert torch.equal(counts, routes.count_nonzero(dim=0))
    print("L2 min, peak, peak/mean", counts.min(), counts.max(), counts.max() / counts.float().mean())
    hot = routing_counts(torch.arange(6).repeat(33, 1))
    assert hot.tolist() == [33] * 6 + [0] * 378
    for invalid in (-1, 0, 384):
        with expect_error(ValueError, "distinct"):
            routing_counts(torch.tensor([[0, 1, 2, 3, 4, invalid]]))


def _run(device, ids, routed, shared):
    def upload(t):
        return ttnn.from_torch(t, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

    combine = TtV41Combine(device, ids)
    args = {e: upload(t) for e, t in routed.items()}, upload(shared)
    actual = ttnn.to_torch(combine(*args))
    assert actual.dtype == torch.bfloat16 and actual.shape == shared.shape
    assert_equal(actual, ttnn.to_torch(combine(*args)), name="repeat")
    return actual.float()


def test_combine_order(device) -> None:
    ids = torch.tensor([[383, 5, 3, 2, 0, 1], [3, 2, 4, 0, 5, 383], [6, 5, 4, 3, 2, 1]])
    # 1 between opposite large terms vanishes in FP32. Adding shared first
    # would also lose its first row. Expert 3 exposes premature BF16 rounding.
    values = {
        383: [1, 1],
        6: [2],
        5: [1, 1, 2],
        4: [1, 2],
        3: [256, 1, 2],
        2: [-(2**27), 1, 2],
        1: [1, 2],
        0: [2**27, 1],
    }

    def expand(v):
        return torch.tensor(v).float()[:, None].repeat(1, 32)

    result = _run(device, ids, {e: expand(v) for e, v in values.items()}, expand([1, 3, 4]))
    assert_equal(expand([260, 9, 16]), result, name="ordered sum")


def test_combine_checkpoint(device) -> None:
    root = Path(os.environ["DSV41_HF"])
    limit = json.loads((root / "config.json").read_text())["text_config"]["swiglu_limit"]
    ck = PrefillCheckpoint(root)
    with _tap() as taps:
        routes, x, shared, expected = (
            taps.get_slice(name)[:1] for name in ("router", "ffn_norm", "shared_out", "mlp_out")
        )
    ids = routes.topk(6).indices
    routed = {}
    for e in ids[0].tolist():
        names = [f"layers.2.ffn.experts.{e}.w{i}.weight" for i in (1, 2, 3)]
        params = ck.load(*names)
        w1, w2, w3 = (params[name] for name in names)
        h = F.silu(F.linear(x, w1).clamp_max(limit)) * F.linear(x, w3).clamp(-limit, limit)
        routed[e] = F.linear(routes[:, e, None] * h, w2)
    actual = _run(device, ids, routed, shared)
    result = measure_accuracy(
        expected, actual, name="mlp", pcc_threshold=0.99995, nrmse_threshold=0.01, linf_threshold=0.05, slice_dim=0
    )
    print(result)
    assert result.ok, result.failures
