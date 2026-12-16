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
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_bfp4 import reference_bfp4
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_rope import rotated_tail
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_index_query import TtV41IndexQuery
from models.demos.deepseek_v3_d_p.tt.v4.rope import TtV41RoPE


def _check(device, latent, x, wq_b, weights_proj, positions, theta, scaling) -> None:
    # Frozen 554541d6bae ds41_ref.py _indexer, native projections with device index_q rounding.
    q = F.linear(latent.float(), wq_b.float()).view(len(x), 32, 128).transpose(0, 1)[None]
    q[..., -64:] = rotated_tail(q, positions, compressed=scaling is not None, inverse=False)
    expected = reference_bfp4(q)
    weights = F.linear(x.float(), weights_proj.float())[None, None] / 64

    op = TtV41IndexQuery(device, wq_b=wq_b, weights_proj=weights_proj)
    rope = TtV41RoPE(device, positions, theta=theta, scaling=scaling)
    inputs = [
        ttnn.from_torch(t[None, None], device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for t in (latent, x)
    ]
    actual, gates = (ttnn.to_torch(t) for t in op(*inputs, rope))
    for first, repeated in zip((actual, gates), op(*inputs, rope), strict=True):
        assert_equal(first, ttnn.to_torch(repeated), name="repeat")
    assert actual.shape == expected.shape and gates.shape == weights.shape
    assert actual.dtype == gates.dtype == torch.bfloat16
    assert_equal(reference_bfp4(actual), actual, name="BFP4 lattice")
    # Blackhole 23fd065f436 device.BFzSmP, worst NRMSE over 32 tokens each, 32 heads.
    # Plain / rotated per head and weights per token, synthetic 0.1186 / 0.1290 / 0.00385,
    # Frozen L2 chunk 10 0.1198 / 0.1813 / 0.00209. Missing 1/64 scaling gives 63.
    for name, ref, result, limit in (
        ("plain", expected[..., :64], actual[..., :64], 0.15),
        ("rotated", expected[..., 64:], actual[..., 64:], 0.21),
        ("weights", weights, gates, 0.005),
    ):
        metrics = measure_accuracy(
            ref.float().flatten(0, -2),
            result.float().flatten(0, -2),
            name=name,
            pcc_threshold=None,
            nrmse_threshold=limit,
            slice_dim=0,
        )
        print(name, metrics)
        assert metrics.ok, metrics.failures


def test_index_query(device) -> None:
    gen = torch.Generator().manual_seed(41)
    latent = torch.randn(32, 64, generator=gen)
    x = torch.randn(32, 128, generator=gen)
    wq_b = torch.randn(4096, 64, generator=gen)
    weights_proj = torch.randn(32, 128, generator=gen)
    _check(device, latent, x, wq_b, weights_proj, torch.arange(32) + 127, 10000, None)


def test_index_query_frozen(device) -> None:
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    start = int(chunk.name.removeprefix("chunk_")) * json.loads((chunk.parent / "manifest.json").read_text())["chunk"]
    with safe_open(chunk / "layer_02.safetensors", framework="pt") as taps:
        x = taps.get_slice("attn_norm")[:32]
        latent = taps.get_slice("q_resid")[:32]
    names = [f"layers.2.attn.indexer.{name}.weight" for name in ("wq_b", "weights_proj")]
    weights = PrefillCheckpoint(root).load(*names)
    _check(
        device,
        latent,
        x,
        *(weights[name] for name in names),
        start + torch.arange(len(x)),
        cfg["compress_rope_theta"],
        cfg["rope_scaling"],
    )
