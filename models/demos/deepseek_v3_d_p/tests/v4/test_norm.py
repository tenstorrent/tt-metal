# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from models.demos.deepseek_v3_d_p.tt.v4.norm import TtLocalRmsNorm
from models.demos.deepseek_v3_d_p.tt.v4.weights import load_checkpoint_tensors


def _check(device, x, weight, eps, expected):
    norm = TtLocalRmsNorm(device, weight=weight, norm_eps=eps)
    inputs = ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT)
    actual = ttnn.to_torch(norm(inputs))
    assert actual.dtype == x.dtype
    assert_equal(actual, ttnn.to_torch(norm(inputs)), name="repeat")
    # Blackhole 6725d922445, 320 synthetic rows and 64 layer-0 rows (s56320_c5120 chunk_10).
    # Worst per-row PCC 0.999997, NRMSE 2.746e-3, relative Linf 8.866e-2.
    # Using 1e-5 instead of 1e-20 on the tiny index-key rows gives NRMSE ~1.
    assert_accurate(
        expected.flatten(0, -2),
        actual.float().flatten(0, -2),
        name="RMSNorm",
        pcc_threshold=0.99999,
        nrmse_threshold=0.006,
        linf_threshold=0.18,
        slice_dim=0,
    )


@pytest.mark.parametrize(
    "width,eps",
    [(128, 1e-20), (512, 1e-20), (1280, 1e-20), (5120, 1e-20), (128, 1e-5)],
    ids=["index-key", "kv", "query-latent", "residual", "alternate-epsilon"],
)
def test_local_norm(device, width, eps):
    generator = torch.Generator().manual_seed(41)
    x = torch.randn(1, 2, 32, width, generator=generator).bfloat16()
    # One group at the epsilon scale distinguishes both the reduction axis and epsilon.
    x[:, 0] *= eps**0.5
    x[:, 1, 0] = 0
    weight = torch.randn(width, generator=generator).bfloat16()
    expected = F.rms_norm(x.float(), (width,), weight.float(), eps)
    _check(device, x, weight, eps, expected)


def test_local_norm_checkpoint(device):
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK and DSV41_HF for native RMSNorm taps")
    hf = Path(os.environ["DSV41_HF"])
    cfg = json.loads((hf / "config.json").read_text())["text_config"]
    names = {site: f"layers.0.{site}_norm.weight" for site in ("attn", "ffn")}
    weights = load_checkpoint_tensors(hf, list(names.values()))
    with safe_open(Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_00.safetensors", framework="pt") as taps:
        for site, name in names.items():
            x = taps.get_slice(f"{site}_in")[:32]
            expected = taps.get_slice(f"{site}_norm")[:32]
            _check(device, x[None, None].bfloat16(), weights[name], cfg["rms_norm_eps"], expected)
