# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (P3h x QWEN4_PAGED_IDX, slice 3b, agent A): ``contract.snapshot`` reads the index keys through the lane's page row, a prefix-cache hit shares the index pages BY ID (no copy), a freed KV page
is a freed index page, and ``reset_state`` zeroes the whole pools.  The host half of ``ttnn/paged_idx.py`` is C's (``test_paged_idx_host.py``); these tests are the contract / restore / reset side.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_p3h_paged_idx_no_device.py

What they cannot prove: the device scorer / writers (C's rungs), that the pool the device read returns is the pool the writers filled (silicon), or cold == hit of the scores (``s_idx_hit_eq``, ttsim).
"""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mb
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk
from models.demos.blackhole.qwen4_35b_a3b.ttnn import reset_fast
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import contract as ct
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, PAGE
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool


def expect(exc, pattern):
    return pytest.raises(exc, match=pattern)  # allow-pytest.raises: no repo-level fixture under --confcutdir


H, CTX, LI = 2, 4224, 3  # 2 users per pair, 33 pages per lane, one QSA layer (model layer 3)


def mk(pool_cls=None, seeds=(11, 12)):
    kw = {} if pool_cls is None else dict(pool_cls=pool_cls)
    pg = pk.PagedKV(H, 2 * H, CTX, shuffle_seeds=seeds, **kw)
    for lane in range(2 * H):
        pg.reserve(lane, 1500)
    return pg, pi.PagedIdx(pg)


def snapshot_model(pg, px, idx_pools, W=8):
    """One QSA layer whose chain carries the paged index (``pidx=px``) or the static slab (``px`` None); ``idx_pools[pair]`` is what ``read(chain.idx, d)`` returns on the devices of that pair."""
    kv = [torch.arange(pg.n_pages * PAGE * W, dtype=torch.float32).reshape(1, 1, -1, W) * (p + 1) for p in range(2)]
    chain = NS(kv="kv", idx="idx", ring="ring", pidx=px)
    read = lambda name, d: {  # noqa: E731
        "kv": kv[d // 2],
        "idx": idx_pools[d // 2],
        "ring": torch.zeros(1, pg.pool_users, 32, 4),
    }[name]
    model = NS(layer_ids=[LI], layers=[NS(kind="qsa", mix=NS(chain=chain, paged=pg))], parts=NS(), pos=0)
    return model, read


def snap(model, read, lane, n):
    return ct.snapshot(model, lane, n, read, devices=4, qusers=H, v2=True, pool_users=2 * H)


def fill(px, pools, pair, user, keys):
    """Write ``keys`` into the pages the lane maps, the way the prefill writer does."""
    pages = px.lane_pages(pair, user)
    ip.write_prefill(pools[pair], pages[: -(-len(keys) // BLOCKS)], keys)


def host_pools(px):
    return [
        ip.IdxPool(px.n_pages) for _ in range(2)
    ]  # one layer's pool per pair (the two pairs hold different page ids)


def test_snapshot_index_keys_come_through_the_lane_page_row_of_the_owner_pair():
    pg, px = mk()
    pools = host_pools(px)
    rng = np.random.default_rng(5)
    n = 700
    want = {}
    for lane in range(2 * H):
        pair, user = divmod(lane, H)
        want[lane] = ip.bf16(rng.normal(size=(n // 4, pi.DIM)))
        fill(px, pools, pair, user, want[lane])
    model, read = snapshot_model(pg, px, [p.k for p in pools])
    for lane in range(2 * H):
        pair = lane // H
        s = snap(model, read, lane, n)
        for d in (2 * pair, 2 * pair + 1):
            got = s[f"qsa_index_keys[{LI}]@{d}"]
            assert got.shape == (n // 4, pi.DIM) and got.dtype == torch.float32
            assert np.array_equal(got.numpy(), want[lane])  # the lane's own keys, in logical order
        assert not any(
            k.startswith("qsa_index_keys") and k.endswith(f"@{d}")
            for d in (2 * (1 - pair), 2 * (1 - pair) + 1)
            for k in s
        )
    assert not np.array_equal(px.lane_pages(0, 0)[:6], px.lane_pages(1, 0)[:6])  # the pairs hold different page ids


def test_snapshot_past_the_lanes_pages_is_refused_not_zero_filled():
    pg, px = mk()
    pools = host_pools(px)
    model, read = snapshot_model(pg, px, [p.k for p in pools])
    mapped = len(px.lane_pages(0, 0)) * PAGE
    with expect(
        ValueError, "unmapped page"
    ):  # strict: the KV rows of the same snapshot raise first, and ``read_keys`` raises on its own (C's test_snapshot_read_through_the_table)
        snap(model, read, 0, mapped + 4 * PAGE)


def test_snapshot_static_branch_is_unchanged_when_the_chain_has_no_pidx():
    pg, _ = mk()
    slab = torch.arange(pg.pool_users * 64 * 4, dtype=torch.float32).reshape(pg.pool_users, 1, 64, 4)
    for chain_pidx in (None, "absent"):
        model, read = snapshot_model(pg, None, [slab, slab])
        if chain_pidx == "absent":
            del model.layers[0].mix.chain.pidx  # a chain object that never had the attribute (every pre-IDX fake)
        lane, n = 3, 480
        got = snap(model, read, lane, n)[f"qsa_index_keys[{LI}]@2"]
        want = slab.reshape(pg.pool_users, -1, 4)[lane % H, : n // 4].float()  # the old expression, slot-addressed
        assert torch.equal(got, want)


def test_a_hit_lane_reads_the_donors_keys_through_the_shared_page_ids_with_no_copy():
    pg, px = mk(SharedPairPool)
    pools = host_pools(px)
    pool0 = pg.pools[0]
    rng = np.random.default_rng(9)
    resume = 3 * PAGE
    donor_keys = ip.bf16(rng.normal(size=(resume // 4, pi.DIM)))
    fill(px, pools, 0, 0, donor_keys)  # the donor's cold prefill wrote its keys into its pages
    shared = px.lane_pages(0, 0)[:3].tolist()
    for p in shared:
        pool0.hold(p)  # the prefix index caches the three full pages
    pg.release(0)
    pg.release(1)
    before = pools[0].k.copy(), len(pools[0].writes)
    pg.reserve_shared(1, shared, 1500)  # lane 1 (same pair, another user) resumes from the cached pages
    assert (
        pools[0].k.shape == before[0].shape
        and np.array_equal(pools[0].k, before[0])
        and len(pools[0].writes) == before[1]
    )  # the hit moved no index byte
    model, read = snapshot_model(pg, px, [p.k for p in pools])
    hit = snap(model, read, 1, resume)[f"qsa_index_keys[{LI}]@0"]
    assert np.array_equal(hit.numpy(), donor_keys)  # lane 1's keys [0, resume / 4) ARE the donor's, by page id
    assert px.lane_pages(0, 1)[:3].tolist() == shared
    pool0.check()


def test_a_freed_kv_page_is_a_freed_index_page_and_the_new_owner_reads_through_its_own_row():
    pg, px = mk(SharedPairPool)
    pools = host_pools(px)
    pool0 = pg.pools[0]
    old = px.lane_pages(0, 0).tolist()
    free_before = len(pool0.free)
    keys = ip.bf16(np.random.default_rng(3).normal(size=(8 * BLOCKS, pi.DIM)))
    fill(px, pools, 0, 0, keys)
    pg.release(0)
    assert px.lane_pages(0, 0).tolist() == [] and len(pool0.free) == free_before + len(
        old
    )  # no index allocator: the KV pool's free list is the only one
    assert not hasattr(px, "free") and not hasattr(px, "reserve")
    model, read = snapshot_model(pg, px, [p.k for p in pools])
    with expect(ValueError, "maps"):
        px.read_keys(pools[0].k, 0, 0, 8 * BLOCKS)  # the released lane maps nothing: its keys cannot be read any more
    pg.reserve(0, 1500)  # the lane comes back: it gets pages off the free list, most of them its old ones
    new = px.lane_pages(0, 0).tolist()
    assert set(new) & set(old)  # at least one recycled id (the free list is LIFO)
    new_keys = ip.bf16(np.random.default_rng(4).normal(size=(8 * BLOCKS, pi.DIM)))
    fill(px, pools, 0, 0, new_keys)
    assert np.array_equal(snap(model, read, 0, 8 * BLOCKS * 4)[f"qsa_index_keys[{LI}]@0"].numpy(), new_keys)
    assert sorted(set(new)) == sorted(new) and all(pool0.lane_refs[p] == 1 for p in new)
    pool0.check()


class FakeTensor:
    def __init__(self, shape, layout="TILE"):
        self.shape, self.layout = tuple(shape), layout
        self.dtype = (
            ttnn.DataType.BFLOAT16
        )  # ``ConverterLayer.reset`` reads the dtype (M3: the fp8 pool is zeroed by ``kv_pool.zero_``)


def test_reset_zeroes_the_whole_pools_whatever_their_shape_so_pages_0_to_n_read_zero(monkeypatch):
    """``ConverterLayer.reset`` writes ``zeros(tuple(t.shape))`` into kv / idx / ring of the chain: shape-agnostic, so the paged KV pool [1, 1, pages * 128, row], the paged index pool [pages, 1, 32, 128] and the
    ring are each zeroed in full (page 1, the zero page, stays zero; the scratch page 0 is dirty by design and is zeroed too, which is harmless).
    """
    pages = 40
    kv, idx, ring = FakeTensor((1, 1, pages * PAGE, 1088)), FakeTensor((pages, 1, 32, 128)), FakeTensor((1, 4, 32, 128))
    layer = object.__new__(mb.ConverterLayer)
    layer.kind, layer.mix = "qsa", NS(chain=NS(kv=kv, idx=idx, ring=ring))
    made, written = [], []
    monkeypatch.setattr(reset_fast, "device", lambda: False)
    monkeypatch.setattr(mb.ttnn, "from_torch", lambda z, **kw: (made.append(z), z)[1])
    monkeypatch.setattr(mb.ttnn, "copy_host_to_device_tensor", lambda z, t: written.append((z, t)))
    layer.reset()
    assert [t for _, t in written] == [kv, idx, ring]
    for z, t in written:
        assert tuple(z.shape) == t.shape and not z.any()  # every page, every row: zero
    assert written[1][0].shape[0] == pages  # the index pool: all `pages` tiles (page id = tile index)


def test_reset_on_the_device_form_zeroes_each_tensor_in_place(monkeypatch):
    kv, idx, ring = FakeTensor((1, 1, 8 * PAGE, 8)), FakeTensor((8, 1, 32, 128)), FakeTensor((1, 2, 32, 128))
    layer = object.__new__(mb.ConverterLayer)
    layer.kind, layer.mix = "qsa", NS(chain=NS(kv=kv, idx=idx, ring=ring))
    seen = []
    monkeypatch.setattr(reset_fast, "device", lambda: True)
    monkeypatch.setattr(reset_fast, "zero_", lambda t: seen.append(t))
    layer.reset()
    assert seen == [kv, idx, ring]


# ------------------------------------------------------------------------------------------------------------------------ W3-A5..A8 (A's half): a prefix hit on pair 1, through the real PrefixCache


def cache_over(pg):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache

    for lane in range(pg.pool_users):
        pg.release(lane)  # the cache opens unmapped lanes only
    return PrefixCache(pg, b"w3a", arena_slots=4)  # store None: bookkeeping only (the carries are not the subject)


def prefill_through_cache(c, px, pools, lane, toks, blocks):
    """What the adapter + driver do for one lane: ``begin`` (cached pages mapped), the index blocks the resumed chunks own ([start // 4, n // 4)) written through the lane's pages, the record at every grid
    point, ``commit``.  ``blocks`` = the prompt's [n // 4, 128] keys: only the part from the resume position on is WRITTEN (the rest must already be on the shared pages).
    """
    pair, user = c.kv.where(lane)
    h = c.begin(lane, toks, c.confirm(toks), len(toks) + 8, req=f"l{lane}")
    lo = h.start // 4
    own = blocks[lo : len(toks) // 4]
    pages = px.lane_pages(pair, user)[h.start // PAGE : h.start // PAGE + -(-len(own) // BLOCKS)]
    ip.write_prefill(pools[pair], pages, own)
    for end in h.positions:
        c.on_chunk(h, end, lane)
    c.commit(h)
    return h


def prompt_and_keys(seed, n, head=None):
    """Tokens of a prompt (sharing ``head``'s first tokens when given) and its compressed keys [n // 4, 128]."""
    rng = np.random.default_rng(seed)
    toks = rng.integers(10, 1000, size=n).astype(np.int64)
    if head is not None:
        toks[: len(head)] = head
    return toks, ip.bf16(rng.normal(size=(n // 4, pi.DIM)))


def test_a_hit_on_pair_1_resumes_from_a_donor_of_pair_1_and_reads_its_keys_by_page_id():
    pg, px = mk(SharedPairPool)
    c, pools = cache_over(pg), host_pools(px)
    donor_t, donor_k = prompt_and_keys(1, 4096 + 100)
    d = prefill_through_cache(c, px, pools, 2, donor_t, donor_k)  # lane 2 = pair 1 user 0
    assert d.start == 0 and d.pair == 1
    donor_pages = px.lane_pages(1, 0)[:32].tolist()
    pg.release(2)  # the donor's request ends: its 32 full pages stay resident in pair 1's prefix index
    writes = len(pools[1].writes)
    hit_t, hit_k = prompt_and_keys(2, 4096 + 100, head=donor_t[:4096])
    hit_k[:1024] = donor_k[:1024]  # what the shared pages hold, for the comparison below
    h = c.begin(3, hit_t, c.confirm(hit_t), len(hit_t) + 8, req="hit")  # lane 3 = pair 1 user 1
    assert h.start == 4096 and h.pair == 1 and h.hit.resume == 4096
    assert (
        px.lane_pages(1, 1)[:32].tolist() == donor_pages
    )  # the hit lane maps the donor's pages by id: its index rows are the donor's
    assert len(pools[1].writes) == writes and not pools[0].k.any()  # no index byte moved, pair 0 untouched
    c.abort(h)
    pg.release(3)
    h = prefill_through_cache(c, px, pools, 3, hit_t, hit_k)  # the same, now through the whole prefill + commit
    assert h.start == 4096
    model, read = snapshot_model(pg, px, [p.k for p in pools])
    got = snap(model, read, 3, len(hit_t))[f"qsa_index_keys[{LI}]@2"].numpy()  # device 2 = pair 1
    assert np.array_equal(
        got, hit_k[: len(hit_t) // 4]
    )  # rows [0, 1024) = the donor's, rows [1024, 1049) = the hit's own chunk
    assert set(pools[1].writes[writes:]) == set(
        px.lane_pages(1, 1)[32:34].tolist()
    )  # the hit wrote only its own pages (page 32 and the one after)
    c.check()


def test_a_donor_of_pair_0_does_not_serve_a_lane_of_pair_1_and_leaves_its_own_index_rows_alone():
    pg, px = mk(SharedPairPool)
    c, pools = cache_over(pg), host_pools(px)
    donor_t, donor_k = prompt_and_keys(1, 4096 + 100)
    prefill_through_cache(c, px, pools, 0, donor_t, donor_k)  # lane 0 = pair 0
    pg.release(0)
    other_t, other_k = prompt_and_keys(2, 4096 + 100, head=donor_t[:4096])  # the same 4096-token head
    h = prefill_through_cache(c, px, pools, 2, other_t, other_k)  # lane 2 = pair 1: the cache of pair 1 has nothing
    assert h.start == 0 and h.ledger["wrong_pair"] == 4096  # a miss, counted as the other pair's data, never a hit
    model, read = snapshot_model(pg, px, [p.k for p in pools])
    assert np.array_equal(
        snap(model, read, 2, len(other_t))[f"qsa_index_keys[{LI}]@2"].numpy(), other_k[: len(other_t) // 4]
    )  # the pair-1 lane computed ALL its rows itself
    hit = c.begin(
        1, other_t, c.confirm(other_t), len(other_t) + 8, req="p0"
    )  # lane 1 = pair 0: now it is a hit on the donor's pages
    assert hit.start == 4096 and hit.pair == 0
    c.abort(hit)
    model, read = snapshot_model(pg, px, [p.k for p in pools])
    assert np.array_equal(
        px.read_keys(pools[0].k, 0, 1, 1024), donor_k[:1024]
    )  # pair 0's donor rows are still there after pair 1 ran the same head cold
    c.check()
