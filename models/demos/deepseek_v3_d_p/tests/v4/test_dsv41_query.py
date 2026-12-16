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
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_rope import rotated_tail
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_query import TtV41Query
from models.demos.deepseek_v3_d_p.tt.v4.rope import TtV41RoPE


def _check(device, x, latent, wq_a, norm, wq_b, eps, positions, theta, scaling) -> None:
    op = TtV41Query(device, wq_a=wq_a, q_norm=norm, wq_b=wq_b, norm_eps=eps)
    rope = TtV41RoPE(device, positions, theta=theta, scaling=scaling)
    inputs = ttnn.from_torch(x[None, None], device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    first = tuple(ttnn.to_torch(t) for t in op(inputs, rope))
    for actual, repeated in zip(first, op(inputs, rope), strict=True):
        assert_equal(actual, ttnn.to_torch(repeated), name="repeat")
    # Frozen native FP32 dumps stop at q_resid. Project that tap independently.
    q = F.linear(latent, wq_b).view(len(x), -1, 512).transpose(0, 1)[None]
    tail = rotated_tail(q, positions, compressed=scaling is not None, inverse=False)
    for name, expected, actual in (
        ("latent", latent[None, None], first[0]),
        ("plain", q[..., :-64], first[1][..., :-64]),
        ("rotated", tail, first[1][..., -64:]),
    ):
        assert expected.shape == actual.shape
        # Blackhole e1d1cffe099 device.OfzZvH, worst PCC / NRMSE / relative Linf over 32 rows each.
        # Synthetic (2 heads) 0.999975 / 0.00798 / 0.0301, Frozen L2 chunk 10 (64 heads)
        # 0.999980 / 0.00863 / 0.0881. Grade each token, head and rotation region separately.
        result = measure_accuracy(
            expected.flatten(0, -2),
            actual.float().flatten(0, -2),
            name=name,
            pcc_threshold=0.9999,
            nrmse_threshold=0.015,
            linf_threshold=0.15,
            slice_dim=0,
        )
        print(name, result)
        assert result.ok, result.failures


def test_query(device) -> None:
    gen = torch.Generator().manual_seed(41)
    x = torch.randn(32, 128, generator=gen)
    wq_a = torch.randn(64, 128, generator=gen)
    norm = torch.randn(64, generator=gen)
    wq_b = torch.randn(1024, 64, generator=gen)
    eps = 1e-5
    latent = F.rms_norm(F.linear(x, wq_a), (64,), norm, eps)
    _check(device, x, latent, wq_a, norm, wq_b, eps, torch.arange(32) + 127, 10000, None)


def test_query_frozen(device) -> None:
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    start = int(chunk.name.removeprefix("chunk_")) * json.loads((chunk.parent / "manifest.json").read_text())["chunk"]
    with safe_open(chunk / "layer_02.safetensors", framework="pt") as taps:
        x = taps.get_slice("attn_norm")[:32]
        latent = taps.get_slice("q_resid")[:32]
    names = [f"layers.2.attn.{name}.weight" for name in ("wq_a", "q_norm", "wq_b")]
    weights = PrefillCheckpoint(root).load(*names)
    _check(
        device,
        x,
        latent,
        *(weights[name] for name in names),
        cfg["rms_norm_eps"],
        start + torch.arange(len(x)),
        cfg["compress_rope_theta"],
        cfg["rope_scaling"],
    )
