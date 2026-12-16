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
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_output import TtV41Output
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_sdpa import TtV41SDPA
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_window import AttentionWindow
from models.demos.deepseek_v3_d_p.tt.v4.rope import TtV41RoPE


def _check(device, x, wo_a, wo_b, groups, positions, golden=None):
    op = TtV41Output(device, wo_a=wo_a, wo_b=wo_b, o_groups=groups)
    rope = TtV41RoPE(device, positions, theta=10000)
    actual = ttnn.to_torch(op(x, rope))
    assert actual.shape == (1, 1, len(positions), wo_b.shape[0]) and actual.dtype == torch.bfloat16
    assert_equal(actual, ttnn.to_torch(op(x, rope)), name="repeat")

    # Grade projections separately from any error accumulated in sparse attention.
    heads = ttnn.to_torch(x).float()
    heads[..., -64:] = rotated_tail(heads, positions, compressed=False, inverse=True)
    parts = [
        F.linear(h.transpose(0, 1).flatten(1), w)
        for h, w in zip(heads[0].chunk(groups), wo_a.chunk(groups), strict=True)
    ]
    expected = F.linear(torch.cat(parts, dim=1), wo_b)
    # Worst per-token PCC / NRMSE / relative Linf on Blackhole e5fa9f9db3a (device.xcfKpn).
    # Synthetic: 0.999993 / 0.00365 / 0.0117. Frozen L0 chunk 10: 0.999992 / 0.00397 / 0.0389.
    # Allow about 2x the observed error, including rounding in the rotary tail and both GEMMs.
    result = measure_accuracy(
        expected,
        actual[0, 0].float(),
        name="output",
        pcc_threshold=0.99995,
        nrmse_threshold=0.008,
        linf_threshold=0.08,
        slice_dim=0,
    )
    print(result)
    assert result.ok, result.failures
    if golden is not None:
        # Including sparse attention, Frozen L0 measured 0.999923 / 0.01281 / 0.0599.
        result = measure_accuracy(
            golden,
            actual[0, 0].float(),
            name="attn_out",
            pcc_threshold=0.9997,
            nrmse_threshold=0.026,
            linf_threshold=0.12,
            slice_dim=0,
        )
        print(result)
        assert result.ok, result.failures


def test_output(device) -> None:
    gen = torch.Generator().manual_seed(41)
    x = torch.randn(1, 4, 9, 512, generator=gen)
    wo_a = torch.randn(128, 1024, generator=gen)
    wo_b = torch.randn(256, 128, generator=gen)
    inputs = ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    _check(device, inputs, wo_a, wo_b, 2, torch.arange(9) + 127)


def test_output_frozen(device) -> None:
    # Frozen does not dump pre-projection heads. Rebuild L0 sliding attention
    # from its q_resid and KV taps, including a full window for every tested row.
    root = Path(os.environ["DSV41_HF"])
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    length = json.loads((chunk.parent / "manifest.json").read_text())["chunk"]
    end = (int(chunk.name.removeprefix("chunk_")) + 1) * length
    positions = torch.arange(end - 32, end)
    with safe_open(chunk / "layer_00.safetensors", framework="pt") as taps:
        latent = taps.get_slice("q_resid")[-32:]
        kv = taps.get_slice("kv")[-159:]
        golden = taps.get_slice("attn_out")[-32:]
    names = [f"layers.0.attn.{name}" for name in ("wq_b.weight", "attn_sink", "wo_a.weight", "wo_b.weight")]
    weights = PrefillCheckpoint(root).load(*names)
    wq_b, sink, wo_a, wo_b = (weights[name] for name in names)
    q = F.linear(latent, wq_b).view(32, 64, 512).transpose(0, 1)[None]
    q[..., -64:] = rotated_tail(q, positions, compressed=False, inverse=False)
    window = AttentionWindow(kv, torch.arange(159).unfold(0, 128, 1), torch.ones(32, 128, dtype=torch.bool))
    inputs = ttnn.from_torch(q, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    x = TtV41SDPA(device, sink)(inputs, window=window)
    _check(device, x, wo_a, wo_b, cfg["o_groups"], positions, golden)
