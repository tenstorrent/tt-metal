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
