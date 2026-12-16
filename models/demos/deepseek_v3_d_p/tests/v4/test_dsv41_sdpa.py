# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal, measure_accuracy
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_rope import rotated_tail
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_sdpa import TtV41SDPA
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_window import AttentionWindow


def _check(device, q, sink, window=None, compressed=None, selected=None):
    op = TtV41SDPA(device, sink)

    def upload(x):
        return ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT)

    def run():
        return ttnn.to_torch(
            op(
                upload(q.bfloat16()),
                window=window,
                compressed=None if compressed is None else upload(compressed.bfloat16()),
                selected=None if selected is None else upload(selected),
            )
        )

    actual = run()
    assert actual.shape == q.shape and actual.dtype == torch.bfloat16
    assert_equal(actual, run(), name="repeat")

    # A zero-valued extra key with its own logit. No joint indices or sentinel
    # arithmetic in the oracle. Grade the local core from its BF16 inputs.
    expected = torch.empty_like(q, dtype=torch.float32)
    for i in range(q.shape[2]):
        keys = []
        if window is not None:
            keys.append(window.kv[window.indices[i, window.valid[i]]])
        if selected is not None:
            keys.append(compressed[selected[i, selected[i] >= 0]])
        kv = torch.cat(keys).bfloat16().float()
        logits = q[0, :, i].bfloat16().float() @ kv.T / 512**0.5
        probs = torch.cat((logits, sink[:, None]), dim=1).softmax(dim=1)
        expected[0, :, i] = probs[:, :-1] @ kv
    # Blackhole 04bffef3685 + HiFi4/FP32 (device.i4mAoV), worst token/head PCC, NRMSE, relative Linf.
    # Synthetic across all three paths: 0.999600 / 0.03018 / 0.1152. Frozen L2 chunk 10
    # last eight rows, 64 heads: 0.999498 / 0.03170 / 0.1701.
    result = measure_accuracy(
        expected.flatten(0, 2),
        actual.float().flatten(0, 2),
        name="sdpa",
        pcc_threshold=0.999,
        nrmse_threshold=0.045,
        linf_threshold=0.24,
        slice_dim=0,
    )
    print(result)
    assert result.ok, result.failures


@pytest.mark.parametrize("path", ["window", "selected", "combined"])
def test_sdpa(device, path) -> None:
    gen = torch.Generator().manual_seed(41)
    q = torch.randn(1, 32, 9, 512, generator=gen)
    sink = torch.linspace(-2, 4, 32)
    # Replay with leading holes in the window, and compressed history
    # beginning with an empty selection (sink alone returns exact zero).
    pos = torch.arange(9)[:, None]
    offsets = pos - 127 + torch.arange(128)
    window = AttentionWindow(torch.randn(9, 512, generator=gen), offsets.clamp_min(0), offsets >= 0)
    compressed = torch.randn(19, 512, generator=gen)
    ids = torch.arange(512)
    selected = torch.where(ids < pos, 2 * ids + 1, -1).int()
    _check(
        device,
        q,
        sink,
        window if path != "selected" else None,
        compressed if path != "window" else None,
        selected if path != "window" else None,
    )


def test_sdpa_frozen(device) -> None:
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    length = json.loads((chunk.parent / "manifest.json").read_text())["chunk"]
    end = (int(chunk.name.removeprefix("chunk_")) + 1) * length
    with safe_open(chunk / "layer_02.safetensors", framework="pt") as taps:
        latent = taps.get_slice("q_resid")[-8:]
        kv = taps.get_slice("kv")[-135:]
        selected = taps.get_slice("topk")[-8:]
    with safe_open(chunk.parent / "kv_cache/layer_2.safetensors", framework="pt") as cache:
        compressed = cache.get_tensor("compress_kv_cache_layer_2")
    window = AttentionWindow(kv, torch.arange(135).unfold(0, 128, 1), torch.ones(8, 128, dtype=torch.bool))
    weights = PrefillCheckpoint(Path(os.environ["DSV41_HF"])).load(
        "layers.2.attn.wq_b.weight", "layers.2.attn.attn_sink"
    )
    q = torch.nn.functional.linear(latent, weights["layers.2.attn.wq_b.weight"]).view(8, 64, 512).transpose(0, 1)[None]
    q[..., -64:] = rotated_tail(q, torch.arange(end - 8, end), compressed=True, inverse=False)
    _check(device, q, weights["layers.2.attn.attn_sink"], window, compressed, selected)
