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
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram_block import TtEngram


def _check(device, block, rows, x, pre, kv, expected):
    def upload(t):
        return ttnn.from_torch(t.contiguous(), device=device, layout=ttnn.TILE_LAYOUT)

    def compare(name, ref, actual):
        # Bound each stream independently, including the shared value in the projection.
        # Blackhole, one 32-token synthetic and one 160-token layer-1 run
        # (s56320_c5120 chunk_10). Worst PCC 1.000000 rounded, NRMSE 3.771e-4,
        # relative Linf 5.661e-3. A fixed gate of 0.5 gives native update NRMSE 10.49.
        assert_accurate(
            ref.unflatten(-1, (-1, block.dim)),
            actual.unflatten(-1, (-1, block.dim)),
            name=name,
            pcc_threshold=0.99999,
            nrmse_threshold=0.002,
            linf_threshold=0.02,
            slice_dim=1,
        )

    assert pre.any()
    inputs = upload(rows.bfloat16()), upload(x[None, None]), upload(pre[None, None])
    compare("kv", kv, ttnn.to_torch(block.project(inputs[0]))[0, 0])
    got, carry = block(*inputs)
    assert carry is inputs[2]
    assert torch.equal(ttnn.to_torch(carry)[0, 0], pre)
    output = ttnn.to_torch(got)[0, 0]
    compare("streams", expected, output)
    compare("update", expected - x, output - x)
    again, _ = block(*inputs)
    assert torch.equal(output, ttnn.to_torch(again)[0, 0])


def test_engram_gate(device):
    torch.manual_seed(41)
    tokens, n, dim, width = 32, 4, 128, 64
    eps = 1e-6
    rows = torch.randn(tokens, width).bfloat16()
    w = (torch.randn((n + 1) * dim, width) / width**0.5).bfloat16()
    q, k = torch.randn(2, n, dim)
    x = torch.randn(tokens, n, dim)
    x[0] = 0
    x[1] *= 1e-3
    pre = torch.rand(tokens, n)
    kv = F.linear(rows.float(), w.float())
    keys, value = kv.unflatten(-1, (n + 1, dim)).split((n, 1), dim=1)
    query = F.rms_norm(x, (dim,), eps=eps) * q
    key = F.rms_norm(keys, (dim,), eps=eps) * k
    scores = torch.einsum("tnd,tnd->tn", query, key) / dim**0.5
    gates = torch.sigmoid(torch.copysign(scores.abs().clamp_min(1e-6).sqrt(), scores))
    expected = x + gates.unsqueeze(-1) * value
    block = TtEngram(device, wkv=w, q_weight=q, k_weight=k, norm_eps=eps)
    _check(device, block, rows, x.flatten(1), pre, kv, expected.flatten(1))


def test_engram_checkpoint(device):
    """Five local tiles from a resumed layer-1 prefill, against native FP32 Frozen taps."""
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK to a native chunk directory and DSV41_HF to the checkpoint")
    hf = Path(os.environ["DSV41_HF"])
    cfg = json.loads((hf / "config.json").read_text())["text_config"]
    keys = [f"layers.1.engram.{name}" for name in ("wkv.weight", "q_weight", "k_weight")]
    weights = PrefillCheckpoint(hf).load(*keys)
    params = dict(
        wkv=weights[keys[0]], q_weight=weights[keys[1]], k_weight=weights[keys[2]], norm_eps=cfg["rms_norm_eps"]
    )
    block = TtEngram(device, **params)
    with safe_open(Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_01.safetensors", framework="pt") as taps:
        rows, x, kv, expected = (taps.get_slice(key)[32:192] for key in ("engram_rows", "in", "engram_kv", "x"))
        x, pre = x.split((block.n * block.dim, block.n), -1)
        assert torch.equal(expected[:, -block.n :], pre)
        _check(device, block, rows, x, pre, kv, expected[:, : -block.n])
        packed = TtEngram(device, **params, packed=True)
        _check_packed_projection(device, packed, rows, x, params, kv)


def _check_packed_projection(device, block, rows, x, params, kv):
    """Compare the packed route both to matching transposed BFP8_B quantization and to frozen FP32."""

    def pack(t):
        return ttnn.from_torch(t.float().contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)

    packed = pack(rows)
    inputs = ttnn.to_device(packed, device)
    assert block.wkv.dtype == ttnn.bfloat8_b
    streams = ttnn.from_torch(x[None, None].float().contiguous(), device=device, layout=ttnn.TILE_LAYOUT)
    projection, gates = block.project_and_gate(inputs, streams)
    assert projection.dtype == ttnn.bfloat16
    actual = ttnn.to_torch(projection)[0, 0]
    assert torch.equal(actual, ttnn.to_torch(block.project(inputs))[0, 0])
    # Quantization groups run over output columns, before any bank reordering.
    rounded = ttnn.to_torch(packed).float() @ ttnn.to_torch(pack(params["wkv"].mT)).float()
    for name, expected in (("packed", rounded), ("frozen", kv)):
        assert_accurate(
            expected.unflatten(-1, (5, block.dim)),
            actual.float().unflatten(-1, (5, block.dim)),
            name=f"Engram projection vs {name}",
            pcc_threshold=0.99995,
            nrmse_threshold=0.007,
            linf_threshold=0.04,
            slice_dim=1,
        )

    # Isolate the four gates from quantization by using the measured key projection.
    keys = actual[:, : 4 * block.dim].reshape(160, 4, block.dim).double()
    q = F.rms_norm(x.reshape_as(keys).double(), (block.dim,), eps=block.eps) * params["q_weight"].double()
    k = F.rms_norm(keys, (block.dim,), eps=block.eps) * params["k_weight"].double()
    score = (q * k).sum(-1) / block.dim**0.5
    root = score.abs().clamp_min(1e-6).sqrt()
    ref = torch.sigmoid(torch.where(score < 0, -root, root))
    assert gates.dtype == ttnn.float32
    torch.testing.assert_close(ttnn.to_torch(gates)[0, 0], ref.float(), atol=3e-4, rtol=0)
