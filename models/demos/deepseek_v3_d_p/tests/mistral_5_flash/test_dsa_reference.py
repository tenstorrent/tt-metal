# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Real checkpoint projections and the change from dense to sparse attention."""

import os

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig


def _stored(t):
    packed = ttnn.from_torch(t.contiguous(), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    assert packed.storage_type() == ttnn.StorageType.HOST
    return ttnn.to_torch(packed).float().as_subclass(torch.Tensor)


@pytest.mark.parametrize("layer", FlashConfig.DSA_LAYERS)
def test_qkv_shards_have_identical_weights(layer, request):
    ref = NemoChonkReference(os.environ["PREFILL_HF_MODEL"], layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    weights = [ref.w[layer][f"attention.{name}.weight"] for name in ("wq", "wv", "wk")]
    original = torch.cat(weights, dim=0).T
    rows = torch.cat([_stored(shard) for shard in original.chunk(4, dim=0)], dim=0)
    # Each local TP slice contains whole groups of 16 output channels.
    # Its BFP8_B weights must be identical to packing the full Q,V,K projection.
    assert torch.equal(rows, _stored(original))
    x = torch.randn(32, 5632, generator=torch.Generator().manual_seed(612 + layer), dtype=torch.bfloat16).float()
    projected = x @ rows
    for actual, expected in zip(projected.split([8192, 256, 256], dim=1), weights, strict=True):
        reference = x @ expected.T.float()
        assert (actual - reference).norm() / reference.norm() <= 0.10


@pytest.mark.parametrize("rounded", [False, True])
def test_sparse_transition(rounded, request):
    """The first native direct-MQA layer retains its raw and rounded state across 2,048 keys."""
    layer = FlashConfig.DSA_LAYERS[0]
    ref = NemoChonkReference(os.environ["PREFILL_HF_MODEL"], layers=[layer], fp8_diagnostic=rounded)
    request.addfinalizer(ref.ckpt.close)
    x = torch.randn(2050, ref.H, generator=torch.Generator().manual_seed(456)).bfloat16().float()

    def run(ends):
        state = ref.new_state(len(x) + 2)
        start = 0
        ids, outputs = [], []
        for end in ends:
            ctx = ref.chunk_context(layer, start, end - start, state)
            keys = ref.component(layer, "indexer")(ctx, x[start:end])
            ids.append(keys)
            outputs.append(ref.component(layer, "attention")(ctx, x[start:end], keys))
            start = end
        # Zero query inputs tie every indexer score. Both rows must choose the
        # earliest keys, even though the second query sees a longer causal prefix.
        ctx = ref.chunk_context(layer, len(x), 2, state)
        tied = ref.component(layer, "indexer")(ctx, torch.zeros_like(x[:2]))
        assert torch.equal(tied, torch.arange(2048, dtype=torch.int32).expand(2, -1))
        return torch.cat(ids), torch.cat(outputs), ref.state_tensors(state, layer, len(x))

    ids, y, cache = run([2050])
    other, z, resumed = run([2047, 2048, 2049, 2050])
    assert torch.equal(ids, other)
    assert (ids[2046:] >= 0).sum(1).tolist() == [2047, 2048, 2048, 2048]
    assert torch.equal(ids[2047], torch.arange(2048, dtype=torch.int32))
    assert (ids <= torch.arange(len(x))[:, None]).all()
    for actual, expected in [(z, y), *((resumed[name], tensor) for name, tensor in cache.items())]:
        # Single-query and batched CPU GEMMs round in different orders.
        rel = (actual[-4:] - expected[-4:]).norm() / expected[-4:].norm()
        print("Sparse transition", rounded, rel.item())
        assert rel < 1e-4
