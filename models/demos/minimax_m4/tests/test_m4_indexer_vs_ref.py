# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill: the sparse indexer ALONE (pooled keys + block scores + top-k) vs the golden.

L0 reads its own input (no lookahead); L4 reads layer 2's pre-FFN rows (lookahead 2). Checks the gathered pooled
keys (device channel order) and the per-token block-set overlap, past the 2048-token top-k onset. M3
test_msa_prefill_vs_ref analogue. NEVER RUN ON SILICON (written 2026-12-14); bounds from test_m4_layer_vs_ref
(keys 0.99994, overlap 0.993 at T4096).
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
from models.demos.minimax_m4.tt.weights import index_perm


@pytest.mark.parametrize("layer", [0, 4], ids=["L0_own_input", "L4_lookahead"])
@pytest.mark.parametrize("total_tokens", [4096, 8192], ids=["T4096", "T8192"])
@RING_8X1
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_m4_indexer_vs_ref(mesh_device, device_params, layer, total_tokens, m4_cfg, m4_threshold, m4_golden):
    cfg = m4_cfg
    w = load_weights(cfg, layers=[])
    sp = mesh_device.shape[0]
    t = total_tokens // sp
    g = torch.Generator().manual_seed(87)
    x = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16()
    look = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16()
    src = x if cfg.query_source(layer) == layer else look
    keys_ref = golden.index_keys(cfg, w, layer, x)[0]
    ids_ref = golden.select_blocks(cfg, golden.block_scores(cfg, golden.index_queries(cfg, w, layer, src), keys_ref))

    att = M4PrefillAttention(mesh_device, cfg, w, layer, num_links=int(os.getenv("M4_NUM_LINKS", "1")))
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None))
    up = lambda a: ttnn.from_torch(  # noqa: E731
        a.reshape(sp, 1, t, -1), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
    )
    tab = att.tables(total_tokens)
    keys, _ = att.index_keys(up(x), tab)
    block_ids, _ = att.index_select(up(src), keys, tab, att.score_mask(total_tokens))
    ttnn.synchronize_device(mesh_device)

    k_dev = ttnn.to_torch(ttnn.get_device_tensors(keys)[0]).reshape(-1, cfg.idx_dim)
    ok_k, _ = pcc_report(
        "pooled keys", keys_ref[:, index_perm(cfg.idx_dim, cfg.idx_rotary_dim)], k_dev, m4_threshold("indexer.keys")
    )
    ids = (
        ttnn.to_torch(
            block_ids, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1))
        ).to(torch.int64)
        & 0xFFFFFFFF
    )
    ids = ids.reshape(total_tokens, cfg.topk_blocks)
    overlap, exact = 0.0, 0
    for p in range(total_tokens):
        a = set(i for i in ids[p].tolist() if i != SENTINEL)
        b = set(i for i in ids_ref[p].tolist() if i >= 0)
        overlap += len(a & b) / max(len(b), 1)
        exact += a == b
    ov = overlap / total_tokens
    # Below 2048 tokens selection is dense-causal (all visible blocks): it must be exact there.
    dense_exact = all(
        set(i for i in ids[p].tolist() if i != SENTINEL) == set(i for i in ids_ref[p].tolist() if i >= 0)
        for p in range(min(2048, total_tokens))
    )
    bar = m4_threshold("indexer.selection_overlap")
    print(f"indexer L{layer} T{total_tokens}: overlap {ov:.4f} exact-set {exact / total_tokens:.4f} (bar {bar})")
    assert ok_k and dense_exact and ov > bar, f"keys ok {ok_k}, dense-causal exact {dense_exact}, overlap {ov:.4f}"
