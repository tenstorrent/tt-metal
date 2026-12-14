# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the M4 golden (reference/golden.py, the reference seam). No device.

M3's test_reference_model analogue: pins the reference the device tests are gated against to
  1. the config contract the kernels are built for (config.json -> M4Config);
  2. decode's per-token math: a prefill row equals decode's stepwise indexer + attention for that position (the
     prefill->decode identity the P/D handoff relies on; vendored m4ref selfcheck, here at CI size);
  3. selection invariants (forced block 0 and the current block, ranked history, -1 padding, budget);
  4. causality / prefix consistency (forward(T)[:t] == forward(t)) and determinism.
Runs on a shrunk config (hidden 256) and a top-4-block selection, so ranking starts at block 3 instead of 127.
On release day these run against the official reference unchanged (they only call golden.*).
"""

from __future__ import annotations

import pytest
import torch

from models.demos.minimax_m4.reference import golden
from models.demos.minimax_m4.reference.thresholds import threshold
from models.demos.minimax_m4.reference.weights_source import SYNTHETIC, load_weights

T = 200  # 12.5 blocks of 16: ranked selection active from block 3 with topk_blocks=4


@pytest.fixture(scope="module")
def small(m4_small_cfg):
    cfg = m4_small_cfg.with_(topk_blocks=4)
    w = load_weights(cfg, banked=False)  # synthetic, on-demand draws (small config)
    g = torch.Generator().manual_seed(87)
    x = torch.randn(T, cfg.hidden, generator=g).bfloat16()
    look = torch.randn(T, cfg.hidden, generator=g).bfloat16()
    return cfg, w, x, look


def test_config_contract():
    cfg = golden.load_config()
    assert (cfg.n_layers, cfg.hidden, cfg.vocab) == (68, 7168, 200064)
    assert (cfg.n_heads, cfg.head_dim, cfg.v_head_dim, cfg.rotary_dim) == (128, 256, 192, 64)
    # sparse attention: 128 blocks x 16 tokens = a 2048-token budget; 1 initial + 1 local forced
    assert cfg.block * cfg.topk_blocks == 2048
    assert (cfg.init_blocks, cfg.local_blocks) == (1, 1)
    # indexer: 16 heads x 128, rope 64, pool 4, lookahead 2 (L0/L1 read their own input)
    assert (cfg.idx_heads, cfg.idx_dim, cfg.idx_rotary_dim, cfg.pool_ratio) == (16, 128, 64, 4)
    assert [cfg.query_source(l) for l in (0, 1, 2, 5, 67)] == [0, 1, 0, 3, 65]
    # MoE: 384 experts, top-4 per token, from layer 4 on (L0-L3 dense)
    assert (cfg.n_experts, cfg.topk_experts) == (384, 4)
    assert [cfg.is_moe(l) for l in range(6)] == [False] * 4 + [True] * 2
    assert all(cfg.is_moe(l) for l in range(4, 68))


def test_reference_name_logged():
    assert golden.REFERENCE_NAME


@pytest.mark.parametrize("layer", [0, 4], ids=["dense_L0", "moe_L4"])
def test_prefill_row_equals_decode_step(small, layer):
    """Indexer keys / selection vs decode's token-by-token replay, and pre-FFN rows vs decode's attention math."""
    cfg, w, x, look = small
    src = x if cfg.query_source(layer) == layer else look
    o = golden.layer(cfg, w, layer, x, look if layer >= 2 else None)
    keys, pend, ids = golden.stepwise_indexer(cfg, w, layer, x, src)
    # Batched vs per-token fp32 sums can flip a bf16 rounding: 1 ulp.
    kd = (keys.float() - o.index_keys.float()).abs()
    ulp = 2.0 ** (torch.floor(torch.log2(keys.float().abs().clamp(min=1e-30))) - 7)
    assert bool((kd <= ulp).all()), f"index keys differ by > 1 ulp at {int((kd > ulp).sum())} elements"
    assert torch.allclose(pend, o.pending_keys, atol=1e-5, rtol=1e-5)
    mism = [p for p in range(T) if set(o.block_ids[p][o.block_ids[p] >= 0].tolist()) != set(ids[p])]
    assert not mism, f"selection sets differ at positions {mism[:8]}"
    bar = threshold("ref.decode_row", SYNTHETIC)
    for p in (0, 15, 16, 47, 48, 63, 100, T - 1):
        exp = golden.decode_attention_row(cfg, w, layer, x, p, ids[p], o.kv_rows)
        got = golden.pcc(exp, o.pre_ffn[p])
        assert got > bar, f"L{layer} p={p}: pre-FFN vs decode-style attention PCC {got:.6f} <= {bar}"


def test_selection_invariants(small):
    cfg, w, x, _ = small
    o = golden.layer(cfg, w, 0, x)
    ids = o.block_ids
    assert ids.shape == (T, cfg.topk_blocks)
    for p in range(T):
        cur = p // cfg.block
        row = [i for i in ids[p].tolist() if i >= 0]
        assert len(row) == len(set(row)), f"p={p}: duplicate blocks {row}"
        assert 0 in row and cur in row, f"p={p}: forced blocks 0 / {cur} missing from {row}"
        assert all(0 <= i <= cur for i in row), f"p={p}: future block in {row}"
        assert len(row) == min(cfg.topk_blocks, cur + 1), f"p={p}: {len(row)} blocks"
        assert all(i == -1 for i in ids[p].tolist()[len(row) :]), "padding must be -1 after the selected blocks"


def test_block_budget_matches_tokens(small):
    """Selected blocks x block size covers min(p+1, topk*block) causal tokens (the 2048-token budget at full size)."""
    cfg, w, x, _ = small
    ids = golden.layer(cfg, w, 0, x).block_ids
    for p in (0, 15, 16, 63, 64, T - 1):
        toks = {
            b * cfg.block + o for b in ids[p].tolist() if b >= 0 for o in range(cfg.block) if b * cfg.block + o <= p
        }
        assert len(toks) == min(p + 1, (cfg.topk_blocks - 1) * cfg.block + p % cfg.block + 1)


def test_prefix_consistency_and_determinism(small):
    cfg, w, x, _ = small
    t = 131  # not a multiple of the pool ratio: exercises the pending-key tail
    _, full = golden.forward_layers(cfg, w, x, range(0, 3))
    _, part = golden.forward_layers(cfg, w, x[:t], range(0, 3))
    _, again = golden.forward_layers(cfg, w, x[:t], range(0, 3))
    for l in range(3):
        assert torch.equal(part[l].out, again[l].out), "reference is not deterministic"
        assert torch.equal(full[l].block_ids[:t], part[l].block_ids)
        assert part[l].pending_keys.shape[0] == t % cfg.pool_ratio
        assert torch.allclose(full[l].out[:t].float(), part[l].out.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(full[l].index_keys[: t // 4].float(), part[l].index_keys.float(), atol=2e-2, rtol=2e-2)


def test_kv_rows_are_e4m3_and_logical_order(small):
    cfg, w, x, _ = small
    o = golden.layer(cfg, w, 0, x)
    assert o.kv_rows.shape == (T, cfg.head_dim)
    assert torch.equal(golden.e4m3_truncate(o.kv_rows), o.kv_rows), "KV rows must already be E4M3-truncated"
    assert o.index_keys.shape == (T // cfg.pool_ratio, cfg.idx_dim) and o.index_keys.dtype == torch.bfloat16


def test_ffn_branch_matches_layer_ffn(small):
    """golden.ffn_branch (the module gate) + residual == golden.ffn (the layer), dense and MoE."""
    cfg, w, x, _ = small
    h = x[:64]
    for layer in (0, 4):
        out, ids, _ = golden.ffn(cfg, w, layer, h)
        branch, bids = golden.ffn_branch(cfg, w, layer, h)
        assert torch.equal((branch + h.float()).bfloat16(), out)
        assert (ids is None) == (bids is None) and (ids is None or torch.equal(ids, bids))


def test_teacher_forced_is_layer(small):
    cfg, w, x, look = small
    a = golden.teacher_forced_layer(cfg, w, 2, x, look)
    b = golden.layer(cfg, w, 2, x, look)
    assert torch.equal(a.out, b.out)
