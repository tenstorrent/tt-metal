# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal, measure_accuracy
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_window_kv import TtV41WindowKV
from models.demos.deepseek_v3_d_p.tt.v4.rope import TtV41RoPE


def _check(device, x, wkv, norm, eps, rope, expected, *, cancellation=False) -> None:
    op = TtV41WindowKV(device, wkv=wkv, kv_norm=norm, norm_eps=eps)
    inputs = ttnn.from_torch(x[None, None], device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    actual = ttnn.to_torch(op(inputs, rope))
    assert actual.shape == (1, 1, len(x), 512) and actual.dtype == torch.bfloat16
    assert_equal(actual, ttnn.to_torch(op(inputs, rope)), name="repeat")
    # Blackhole ca12e0e9e06, logs/window-kv/anchored.F3KtSl, synthetic and Frozen chunk 10 L0/L2.
    # Across both slices and 289 tokens: minimum PCC 0.9999805, peak NRMSE 0.00899, relative Linf 0.07028.
    for name, part in (("plain", slice(None, -64)), ("rotated", slice(-64, None))):
        # BF16-matched cancellation control (93b69dc39e, matched run, row 25):
        # PCC 0.999257, NRMSE 0.04214, relative Linf 0.31911 on the near-zero pair.
        near_zero = cancellation and name == "rotated"
        result = measure_accuracy(
            expected[:, part].float(),
            actual[0, 0, :, part].float(),
            name=name,
            pcc_threshold=0.999 if near_zero else 0.99995,
            nrmse_threshold=0.05 if near_zero else 0.012,
            linf_threshold=0.35 if near_zero else 0.1,
            slice_dim=0,
        )
        print(name, result)
        assert result.ok, result.failures


def test_window_kv(device) -> None:
    gen = torch.Generator().manual_seed(41)
    x = torch.randn(33, 128, generator=gen)
    wkv = torch.randn(512, 128, generator=gen)
    norm = torch.randn(512, generator=gen)
    # Isolate the fastest pair. Its phase equals the position in radians.
    norm[-62:] = 0
    eps = 1e-5
    positions = torch.arange(len(x)) + 127
    rope = TtV41RoPE(device, positions, theta=10000)

    def check_pair(x: torch.Tensor, wkv: torch.Tensor, norm: torch.Tensor, *, cancellation=False) -> None:
        expected = F.rms_norm(F.linear(x, wkv), (512,), norm, eps)
        pair = torch.view_as_complex(expected[:, -64:-62])
        expected[:, -64:-62] = torch.view_as_real(pair * torch.exp(1j * positions.float()))
        _check(device, x, wkv, norm, eps, rope, expected, cancellation=cancellation)

    # Row 25 nearly cancels. Match BF16 operands to isolate accumulation and rotation error.
    check_pair(x.bfloat16().float(), wkv.bfloat16().float(), norm.bfloat16().float(), cancellation=True)
    # Anchor the active pair to avoid near-zero denominators in per-token errors.
    x[:, 0] = 1
    wkv[-64:-62] = 0
    wkv[-64:-62, 0] = torch.tensor([8.0, -4.0])
    norm[-64:-62] = 1
    check_pair(x, wkv, norm)


@pytest.mark.parametrize("layer", [0, 2])
def test_window_kv_frozen(device, layer: int) -> None:
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK and DSV41_HF for Frozen window taps")
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    start = int(chunk.name.removeprefix("chunk_")) * json.loads((chunk.parent / "manifest.json").read_text())["chunk"]
    with safe_open(chunk / f"layer_{layer:02}.safetensors", framework="pt") as taps:
        x = taps.get_slice("attn_norm")[:128]
        expected = taps.get_slice("kv")[:128]
    wkv, norm = (f"layers.{layer}.attn.{name}.weight" for name in ("wkv", "kv_norm"))
    weights = PrefillCheckpoint(root).load(wkv, norm)
    compressed = bool(cfg["compress_ratios"][layer])
    rope = TtV41RoPE(
        device,
        start + torch.arange(len(x)),
        theta=cfg["compress_rope_theta" if compressed else "rope_theta"],
        scaling=cfg["rope_scaling"] if compressed else None,
    )
    _check(device, x, weights[wkv], weights[norm], cfg["rms_norm_eps"], rope, expected)
