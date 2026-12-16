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
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_bfp4 import reference_bfp4
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_compressed_kv import TtCompressedKV
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_index_key import TtIndexKey
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_index_query import TtV41IndexQuery
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_index_score import score_index_keys
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_index_select import select_index_keys
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_roles import prefill_roles
from models.demos.deepseek_v3_d_p.tt.v4.rope import TtV41RoPE


def _upload(device, x):
    return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def test_signed_scores(device) -> None:
    q = torch.zeros(1, 32, 3, 128)
    q[0, 0, :, 0] = 1
    q[0, 31, :, 1] = 2
    w = torch.zeros(1, 1, 3, 32)
    w[..., 0] = torch.tensor([1, 2, 3])
    w[..., 31] = -1
    k = torch.zeros(515, 128)
    k[0, :2] = torch.tensor([-1, 1])
    k[1, :2] = torch.tensor([1, -1])
    k[512:, 0] = 8
    scores = score_index_keys(*(_upload(device, x) for x in (q, w, k)))
    assert scores.dtype == ttnn.bfloat16
    expected = torch.zeros(3, 515, dtype=torch.bfloat16)
    expected[:, 0] = -2
    expected[:, 1] = torch.arange(1, 4)
    expected[:, 512:] = expected[:, 1:2] * 8
    assert_equal(expected, ttnn.to_torch(scores), name="signed scores")
    # At token 1025 the first high-scoring key displaces key zero.
    ids = torch.arange(512, dtype=torch.int32).repeat(3, 1)
    ids[1:] += 1
    assert_equal(ids, ttnn.to_torch(select_index_keys(scores, start=1024)), name="causal selection")


def test_long_scores(device) -> None:
    gen = torch.Generator().manual_seed(41)
    q = reference_bfp4(torch.randn(1, 32, 4, 128, generator=gen).bfloat16())
    w = torch.randn(1, 1, 4, 32, generator=gen).bfloat16()
    k = torch.randn(65568, 128, generator=gen).bfloat16()
    dots = torch.einsum("hsd,kd->shk", q[0].float(), reference_bfp4(k).float())
    expected = (dots.relu() * w[0, 0, :, :, None].float()).sum(1)
    args = tuple(_upload(device, x) for x in (q, w, k))
    actual = ttnn.to_torch(score_index_keys(*args))
    assert_equal(actual, ttnn.to_torch(score_index_keys(*args)), name="repeat")
    # Blackhole c004ec5ead8 device.gOtx43, worst PCC .999998, NRMSE .00167, relative Linf .01387.
    metrics = measure_accuracy(
        expected,
        actual.float(),
        name="long",
        slice_dim=0,
        pcc_threshold=0.99999,
        nrmse_threshold=0.002,
        linf_threshold=0.02,
    )
    print(metrics)
    assert metrics.ok, metrics.failures


def test_frozen_scores(device) -> None:
    """Use the same native L2 score replay as test_frozen_selection."""
    if not os.getenv("DSV41_INDEX_SCORES"):
        pytest.skip("Set DSV41_INDEX_SCORES, DSV41_GOLDEN_CHUNK and DSV41_HF for native score comparison")
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    start = 51200
    with safe_open(os.environ["DSV41_INDEX_SCORES"], framework="pt") as taps:
        expected = taps.get_tensor("scores")
    with safe_open(chunk / "layer_02.safetensors", framework="pt") as taps:
        x, latent, ids = [taps.get_slice(name)[:64] for name in ("attn_norm", "q_resid", "topk")]
    with safe_open(chunk.parent / "kv_cache/layer_2.safetensors", framework="pt") as taps:
        prefix = taps.get_slice("index_k_cache_layer_2")[: start // 2]
    names = [f"layers.2.attn.indexer.{name}.weight" for name in ("wq_b", "weights_proj")]
    checkpoint = PrefillCheckpoint(root)
    params = checkpoint.load(*names)
    query = TtV41IndexQuery(device, wq_b=params[names[0]], weights_proj=params[names[1]])
    rope = TtV41RoPE(device, start + torch.arange(64), theta=cfg["compress_rope_theta"], scaling=cfg["rope_scaling"])
    q, w = query(_upload(device, latent[None, None]), _upload(device, x[None, None]), rope)
    role = prefill_roles(cfg)[2]
    compressed = TtCompressedKV(device, checkpoint, role, cfg).forward(_upload(device, x), start=start)
    suffix = TtIndexKey(device, checkpoint, role, cfg).forward(compressed)
    scores = score_index_keys(q, w, ttnn.concat([_upload(device, prefix), suffix], dim=0))
    chosen = ttnn.to_torch(select_index_keys(scores, start=start))
    recall = torch.stack([torch.isin(gold, got).float().mean() for gold, got in zip(ids, chosen, strict=True)])
    print("ID recall mean/min", recall.mean().item(), recall.min().item())
    visible = torch.arange(scores.shape[1]) < ((start + torch.arange(64) + 1) // 2)[:, None]
    assert torch.equal(expected.isfinite(), visible)
    # Native FP32 vs device projections and BFP4. Blackhole c004ec5ead8 device.gOtx43
    # with all keys from cache, worst PCC .96627, NRMSE .06738, relative Linf .3113,
    # recall mean .8327 and min .7832. Allow margin for recomputing the final 32 keys.
    metrics = measure_accuracy(
        expected.float().masked_fill(~visible, 0),
        ttnn.to_torch(scores).float().masked_fill(~visible, 0),
        name="native",
        slice_dim=0,
        pcc_threshold=0.96,
        nrmse_threshold=0.075,
        linf_threshold=0.35,
    )
    print(metrics)
    assert metrics.ok, metrics.failures
    assert recall.mean() >= 0.82 and recall.min() >= 0.77
