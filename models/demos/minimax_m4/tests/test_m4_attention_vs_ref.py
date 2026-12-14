# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill: the attention module ALONE (M4PrefillAttention on an SP8xTP1 ring) vs the golden.

The indexer is bypassed: the module is fed the GOLDEN block ids, so latent rows, the sparse attention and the O-proj
are measured without top-k boundary flips (those are covered by test_m4_indexer_vs_ref). M3 test_attention_vs_ref
analogue. Goldens: reference/golden.py; weights: reference/weights_source.py; gates: reference/thresholds.py.
NEVER RUN ON SILICON (written 2026-12-14, CPU-only round); bounds from test_m4_layer_vs_ref (pre-FFN 0.99995,
latent 0.99941 with the same weights).
"""

import os

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.minimax_m4.reference import golden
from models.demos.minimax_m4.reference.weights_source import load_weights
from models.demos.minimax_m4.tests.m4_device_params import RING_8X1, pcc_report
from models.demos.minimax_m4.tt.attention import SENTINEL, M4PrefillAttention
from models.demos.minimax_m4.tt.weights import latent_perm


@pytest.mark.parametrize("layer", [0, 4], ids=["L0", "L4"])
@pytest.mark.parametrize("total_tokens", [4096], ids=["T4096"])
@RING_8X1
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_m4_attention_vs_ref(mesh_device, device_params, layer, total_tokens, m4_cfg, m4_threshold, m4_golden):
    cfg = m4_cfg
    w = load_weights(cfg, layers=[])  # attention weights only: no expert bank
    sp = mesh_device.shape[0]
    t = total_tokens // sp
    g = torch.Generator().manual_seed(87)
    x = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16()
    look = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16() if cfg.query_source(layer) != layer else None
    ref = golden.layer(cfg, w, layer, x, look)  # golden block ids come from the full golden layer
    pre_ref, kv_ref = golden.attention(cfg, w, layer, x, ref.block_ids)

    att = M4PrefillAttention(mesh_device, cfg, w, layer, num_links=int(os.getenv("M4_NUM_LINKS", "1")))
    ids = ref.block_ids.clone()
    ids[ids < 0] = SENTINEL
    dev_ids = att._shard_rows(
        ids.reshape(sp, 1, t, cfg.topk_blocks).to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    att.index_select = lambda *a, **k: (dev_ids, None)  # bypass the indexer: golden selection
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None))
    up = lambda a: ttnn.from_torch(  # noqa: E731
        a.reshape(sp, 1, t, -1), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
    )
    tx = up(x)
    out = att(tx, up(look) if look is not None else tx, total_tokens)
    ttnn.synchronize_device(mesh_device)

    got_ids = out["block_ids"]
    assert torch.equal(torch.where(got_ids == SENTINEL, -1, got_ids), ref.block_ids), "golden ids not applied"
    lat = ttnn.to_torch(ttnn.get_device_tensors(out["latent"])[0]).reshape(-1, cfg.head_dim)
    lat = lat[:, torch.argsort(latent_perm(cfg.head_dim, cfg.rotary_dim))]
    pre = ttnn.to_torch(
        out["pre_ffn"], mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1))
    ).reshape(-1, cfg.hidden)
    res = {
        "latent": pcc_report("latent rows", kv_ref, lat, m4_threshold("attention.latent")),
        "pre_ffn": pcc_report("pre-FFN", pre_ref, pre, m4_threshold("attention.pre_ffn")),
    }
    pcc_report("attention branch (pre-FFN - x; reported)", pre_ref.float() - x.float(), pre.float() - x.float(), 0.0)
    bad = {k: v[1] for k, v in res.items() if not v[0]}
    assert not bad, f"attention L{layer} T={total_tokens}: {bad}"
