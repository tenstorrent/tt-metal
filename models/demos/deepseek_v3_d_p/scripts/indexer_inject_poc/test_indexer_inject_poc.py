# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of the forced-top-k POC: layout, avg/hot selections, the TT host tensor, and that GLM-5.3
L6 sparse attention consumes injected indices exactly as the repo's reference does.

    pytest models/demos/deepseek_v3_d_p/scripts/indexer_inject_poc/test_indexer_inject_poc.py
"""

import pytest
import torch

from .layout import GLM53_8X4, StageLayout, chips_from_coords, ubb_chips
from .patterns import (
    SENTINEL,
    containment,
    dispatch_rows,
    is_causal,
    make_selection,
    per_chip_counts,
    to_reference_topk,
    water_fill,
)
from .tt_glue import check_device_contract, chip_block, from_global_host, per_chip_shape, to_global_host

L = GLM53_8X4
LONG_START = 204800  # 40 chunks: the nd:mla-soak 200K prefix


def test_layout_stripes():
    assert L.stripe_rows == 160 and L.num_chips == 32
    assert int(L.owner_chip(torch.tensor(0))) == 0
    assert int(L.owner_chip(torch.tensor(5119))) == 31
    assert int(L.owner_chip(torch.tensor(LONG_START + 7 * 160))) == 7
    assert L.coord(7) == (1, 3)
    for chip in range(L.num_chips):
        q = L.query_rows(chip)
        assert (L.owner_chip(torch.arange(q.start, q.stop)) == chip).all(), "a chip attends for the rows it wrote"
    assert sum(len(r) for r in L.chip_positions(5, LONG_START + 5120)) == 41 * 160


def test_ubb_default_and_override():
    assert ubb_chips(0) == [0, 1, 4, 5, 8, 9, 12, 13] and ubb_chips(3) == [18, 19, 22, 23, 26, 27, 30, 31]
    assert ubb_chips(1, ubb_mesh_rows={1: [0, 7]}) == [0, 1, 2, 3, 28, 29, 30, 31]
    assert chips_from_coords([(1, 0), (0, 3)]) == [3, 4]


def test_water_fill():
    assert water_fill([10] * 4, 8) == [2, 2, 2, 2]
    assert water_fill([1, 10, 0, 10], 9) == [1, 4, 0, 4]
    assert sum(water_fill([3, 3], 100)) == 6


@pytest.mark.parametrize("d", [0, 7, 31])
def test_hot_chip_long_prefix(d):
    sel = make_selection("hot", start=LONG_START, rows=L.chunk, targets=[d], seed=1)
    idx = sel.indices
    assert sel.self_fallback_rows == 0 and sel.short_rows == 0, "chip d owns >= 6400 causal keys for every row"
    assert containment(idx, [d]) == 1.0
    assert is_causal(idx, LONG_START)
    counts = per_chip_counts(idx)
    assert counts[d] == L.chunk * 2048 and counts.sum() == counts[d]
    sent, recv = dispatch_rows(idx)
    assert sent.nonzero().flatten().tolist() == [d], "only the hot chip sends KV rows"
    assert recv[d] == 0, "the hot chip reads its own rows locally"


def test_hot_ubb_long_prefix():
    ubb = ubb_chips(3)
    sel = make_selection("hot", start=LONG_START, rows=L.chunk, targets=ubb, seed=1)
    assert containment(sel.indices, ubb) == 1.0 and sel.short_rows == 0
    counts = per_chip_counts(sel.indices)
    assert (counts[ubb] == L.chunk * 2048 // 8).all(), "spread evenly over the UBB's chips"


def test_avg_long_prefix_even():
    sel = make_selection("avg", start=LONG_START, rows=L.chunk, seed=1)
    own = L.owner_chip(sel.indices)
    per_row = torch.stack([(own == c).sum(1) for c in range(L.num_chips)], dim=1)
    assert (per_row == 2048 // 32).all(), "64 keys from every chip on every row"
    assert is_causal(sel.indices, LONG_START)


def test_hot_chip_no_prefix_causality():
    d = 7
    sel = make_selection("hot", start=0, rows=L.chunk, targets=[d], seed=1)
    idx = sel.indices
    assert sel.self_fallback_rows == d * 160, "rows before chip d's stripe own no key on it"
    first = d * 160
    assert (idx[:first, 0] == torch.arange(first)).all() and (idx[:first, 1:] == SENTINEL).all()
    assert ((idx[first:] != SENTINEL).sum(1) <= 160).all(), "at most chip d's 160 rows of this chunk"
    assert containment(idx[first:], [d]) == 1.0
    check_device_contract(idx, 0)


def test_avg_no_prefix_matches_causal_cap():
    sel = make_selection("avg", start=0, rows=L.chunk, seed=1)
    valid = (sel.indices != SENTINEL).sum(1)
    expect = torch.clamp(torch.arange(1, L.chunk + 1), max=2048)
    assert torch.equal(valid, expect), "a row takes all its causal keys until it has 2048"


def test_selection_deterministic():
    a = make_selection("hot", start=0, rows=L.chunk, targets=ubb_chips(0), seed=5).indices
    b = make_selection("hot", start=0, rows=L.chunk, targets=ubb_chips(0), seed=5).indices
    assert torch.equal(a, b)


def test_tt_host_layout():
    sel = make_selection("hot", start=LONG_START, rows=L.chunk, targets=[31], seed=1).indices
    host = to_global_host(sel)
    assert tuple(host.shape) == (1, 1, 8 * 160, 4 * 2048)
    assert torch.equal(from_global_host(host), sel)
    for chip in (0, 7, 31):
        blk = chip_block(host, chip)
        assert tuple(blk.shape) == per_chip_shape()
        q = L.query_rows(chip)
        assert torch.equal(blk[0, 0], sel[q.start : q.stop])
    assert int(host.max()) <= SENTINEL


def test_device_contract_rejects():
    ok = make_selection("avg", start=0, rows=L.chunk, seed=1).indices
    bad = ok.clone()
    bad[10, 0] = 11
    with pytest.raises(AssertionError, match="past its query"):
        check_device_contract(bad, 0)
    bad = ok.clone()
    bad[3, :] = SENTINEL
    with pytest.raises(AssertionError, match="all-sentinel"):
        check_device_contract(bad, 0)


def test_all_sentinel_row_is_nan_in_golden():
    from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.sparse_sdpa_prefill import sparse_mla

    q = torch.randn(1, 2, 2, 576)
    kv = torch.randn(4, 576)
    idx = torch.tensor([[[[0, 1], [SENTINEL, SENTINEL]]]])
    out = sparse_mla(q, kv, idx, 0.1)
    assert torch.isnan(out[0, :, 1]).all(), "why make_selection never emits an empty row"


# --- GLM-5.3 L6 at real width, short sequence (the dense-mask repo reference holds [S, H, S] scores) ---

SMALL = StageLayout(sp=8, tp=4, chunk=512)


@pytest.fixture(scope="module")
def glm_small():
    from .cpu_layer import GlmL6Attention, hidden_rows

    layer = GlmL6Attention(seq_len=SMALL.chunk)
    x = hidden_rows(0, SMALL.chunk, layer.config.hidden_size, seed=3)
    return layer, x


def test_key_writer_matches_reference_caches(glm_small):
    from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference

    layer, x = glm_small
    ref = SparseMLAReference(layer.config, layer.weights, seq_len=SMALL.chunk)
    ref.forward(x)
    layer.write_prefix(x, 0)
    n = SMALL.chunk
    assert torch.equal(layer.mla.kv_cache[:1, :n], ref._mla.kv_cache[:1, :n])
    assert torch.equal(layer.mla.pe_cache[:1, :n], ref._mla.pe_cache[:1, :n])
    assert torch.equal(layer.mla.indexer.k_cache[:1, :n], ref._mla.indexer.k_cache[:1, :n])


@pytest.mark.parametrize("shape", ["hot-chip7", "hot-ubb0", "avg"])
def test_injected_indices_consumed(glm_small, shape):
    from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference

    from .cpu_layer import pcc

    layer, x = glm_small
    kind, targets = {"hot-chip7": ("hot", [7]), "hot-ubb0": ("hot", ubb_chips(0)), "avg": ("avg", None)}[shape]
    sel = make_selection(kind, start=0, rows=SMALL.chunk, layout=SMALL, targets=targets, seed=2).indices
    normal = layer.forward_chunk(x, 0)
    a = layer.forward_chunk(x, 0, inject=sel)
    b = layer.forward_chunk(x, 0, inject=sel)
    assert torch.equal(a.out, b.out), "deterministic"
    ref = SparseMLAReference(layer.config, layer.weights, seq_len=SMALL.chunk)
    out_ref = ref.forward(x, indexer_topk=to_reference_topk(sel, SMALL.chunk).unsqueeze(0))
    assert pcc(out_ref, a.out) > 0.99, "the repo's indexer_topk override attends the same keys"
    same = (sel.sort(1).values == normal.indices.sort(1).values).all(1)
    diff = (a.out[0] - normal.out[0]).abs().amax(1)
    if kind == "hot":
        assert (~same).any() and float(diff[~same].min()) > 0, "rows with another key set change"
    else:
        assert same.all(), "topk 2048 > 512 rows: avg selects every causal key, as the indexer does"
    assert torch.allclose(a.out[0][same], normal.out[0][same], atol=2e-2, rtol=0)
