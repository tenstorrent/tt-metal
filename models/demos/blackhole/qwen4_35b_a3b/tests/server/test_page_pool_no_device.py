# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the paged KV pool bookkeeping (P1, pure Python): identity table == the static-slab row formulas, a permuted table is a bijection that keeps every 32-row slab inside one page, the scratch page absorbs
idle-lane (PARK_POS) and padded writes, all-or-nothing allocation per pair, no padded-end term, and the block map is what a ``ttnn.gather`` of the u32 table gives (``ttnn.embedding`` cannot carry the ids)."""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import (
    PAGE,
    SCRATCH,
    PagePools,
    PairPool,
    PoolFull,
    pages_needed,
)

CTX = 16000 + 128  # QSA pool rows per user at the 16000 tier (DECODE_WINDOW = 128)
PPU = CTX // PAGE  # pages per user


def static_pools(B, perm_seed=None):
    """Both pairs with the static slab layout (user u of a pair owns pages [u * PPU, (u + 1) * PPU)), optionally with the page ids shuffled inside each pair: the P1 gate's identity / permuted tables."""
    h = B // 2
    pools = PagePools(B, h * PPU, PPU)
    for p in pools.pool:
        table = np.arange(h * PPU, dtype=np.int32).reshape(h, PPU)
        if perm_seed is not None:
            table = np.random.default_rng(perm_seed).permutation(h * PPU).astype(np.int32)[table]
        p.table, p.mapped, p.free = table, [PPU] * h, []
    return pools


@pytest.mark.parametrize("B", [4, 8, 16])
def test_identity_table_is_the_static_slab_staging(B):
    pools, h = static_pools(B), B // 2
    rng = np.random.default_rng(B)
    for lane in range(B):
        pos = rng.integers(0, CTX - 1, 500)
        assert (pools.rows(lane, pos) == (lane % h) * CTX + pos).all()  # mt_row / fill rows: user * ctx + pos
        assert (pools.rows(lane, pos & ~31) == (lane % h) * CTX + (pos & ~31)).all()  # starts: the 32-row slab


@pytest.mark.parametrize("B", [4, 8, 16])
def test_permuted_table_is_a_bijection_and_keeps_slabs_and_blocks_whole(B):
    pools, h = static_pools(B, perm_seed=7), B // 2
    for pair in range(2):
        rows = np.concatenate([pools.rows(pair * h + u, np.arange(PPU * PAGE)) for u in range(h)])
        assert (
            len(np.unique(rows)) == len(rows) == h * PPU * PAGE and rows.max() < h * PPU * PAGE
        )  # no two (lane, pos) share a row
    r = pools.rows(1, np.arange(0, PPU * PAGE, 32)[:, None] + np.arange(32))
    assert (np.diff(r, axis=1) == 1).all()  # a 32-row slab (starts) is contiguous: 32 divides 128
    assert not (pools.rows(1, np.arange(PPU * PAGE)) == np.arange(PPU * PAGE) + (1 % h) * CTX).all()  # really permuted


def test_block_map_is_the_gather_of_the_page_table_and_agrees_with_rows():
    pools = static_pools(8, perm_seed=3)
    lane = 2
    bm = pools.block_map(lane)  # int32 [PPU * 32]
    assert bm.dtype == np.int32 and len(bm) == PPU * 32
    for lb in (0, 1, 31, 32, 33, 4031, PPU * 32 - 1):  # physical block * 4 + t == the physical KV row of token 4 lb + t
        assert all(bm[lb] * 4 + t == pools.rows(lane, 4 * lb + t) for t in range(4))
    ids = torch.randint(0, PPU * 32, (32, 512))  # the layer's top-k logical block ids, one row per lane row
    table = torch.from_numpy(
        np.stack([pools.block_map(l) for l in range(4)] + [pools.block_map(0)] * 28).astype(np.int64)
    )
    assert (
        torch.gather(table, 1, ids)[2] == torch.from_numpy(bm.astype(np.int64))[ids[2]]
    ).all()  # ttnn.gather(u32 table rows, dim 3, ids)
    # ttnn.embedding takes BFLOAT16 weights only (embedding_device_operation.cpp:56): ids above 256 are not representable, so it cannot be the remap
    assert (torch.arange(PPU * 32 * 4).bfloat16().float() != torch.arange(PPU * 32 * 4).float()).any()


def test_allocation_is_all_or_nothing_and_never_hands_out_the_scratch_page(expect_error):
    p = PairPool(n_pages=6, lanes=2, max_pages=8)  # pages 1..5 allocatable
    assert p.reserve(0, 3 * PAGE) == [1, 2, 3] and p.free_pages == 2
    assert p.reserve(0, 3 * PAGE - 5) == [] and p.mapped[0] == 3  # idempotent
    with expect_error(PoolFull, "need 3 more pages, 2 free"):
        p.reserve(1, 3 * PAGE)
    assert p.free_pages == 2 and p.mapped[1] == 0 and (p.table[1] == SCRATCH).all()  # nothing was taken
    assert p.reserve(0, 5 * PAGE) == [4, 5] and p.free_pages == 0 and SCRATCH not in p.table[0, :5]
    with expect_error(PoolFull, "holds at most 8"):
        p.reserve(0, 9 * PAGE)
    assert p.release(0) == [1, 2, 3, 4, 5] and p.free_pages == 5 and (p.table[0] == SCRATCH).all()
    assert p.release(0) == []
    assert p.reserve(1, PAGE + 1) == [1, 2]  # released pages are reused, in order


def test_pairs_have_their_own_pool_and_lane_mapping():
    pools = PagePools(lanes=8, pages_per_pair=5, max_pages=8)  # 4 lanes per pair, 4 data pages per pair
    assert [pools.pair_of(l) for l in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]
    pools.reserve(0, 4 * PAGE)
    assert pools.free_pages(0) == 0 and pools.free_pages(1) == 4  # pair 0 full does not block pair 1
    assert pools.reserve(5, 2 * PAGE) == [1, 2]  # page ids are pair-local: pair 1 starts at 1 again
    t = pools.table()
    assert t.shape == (8, 8) and t[0, :4].tolist() == [1, 2, 3, 4] and t[5, :2].tolist() == [1, 2]
    pools.release(0)
    assert pools.free_pages(0) == 4 and (pools.table()[0] == SCRATCH).all()


def test_parked_lane_and_padded_rows_land_in_the_scratch_page():
    pools = PagePools(lanes=4, pages_per_pair=200, max_pages=PPU)
    pools.reserve(0, 15999)  # lane 0 holds a 15999-token prompt
    park = pools.rows(1, 0)  # lane 1 idle: its dummy round at PARK_POS = 0 writes rows pos0 .. pos0 + 1
    assert park == SCRATCH * PAGE and int(pools.rows(1, 1)) == 1
    owned = {int(r) // PAGE for r in pools.rows(0, np.arange(15999))}
    assert SCRATCH not in owned and len(owned) == 125  # the retained / live pages never contain the park rows
    pools.release(0)
    assert all(
        pools.rows(0, np.arange(0, 16000, 7)) < PAGE
    )  # a released lane parks too: nothing of it survives to be overwritten


def test_no_padded_end_term_a_15999_prompt_with_a_4096_padded_last_chunk(expect_error):
    assert pages_needed(15999) == 125 and pages_needed(16000) == 125 and pages_needed(16001) == 126
    pools = PagePools(
        lanes=4, pages_per_pair=1 + 125, max_pages=PPU
    )  # exactly 125 data pages: enough for the prompt, the slot would not hold the padded end
    pools.reserve(0, 15999)
    padded = pools.rows(
        0, np.arange(12288, 12288 + 4096)
    )  # the last chunk padded to the 4096 bucket: end 16384 > 16128 slot rows
    real = padded[: 15999 - 12288]
    assert (real >= PAGE).all() and (padded[15999 - 12288 :][(np.arange(15999, 16384) // PAGE) >= 125] < PAGE).all()
    assert (pools.rows(0, np.arange(PPU * PAGE, PPU * PAGE + 300)) < PAGE).all()  # past the table: scratch too
    with expect_error(PoolFull, "more pages"):
        pools.reserve(1, 16000)  # the pair has no page left for a second long prompt


def test_dirty_flag_is_set_by_allocation_and_release_only():
    pools = PagePools(lanes=4, pages_per_pair=10, max_pages=8)
    assert pools.take_dirty() and not pools.take_dirty()
    pools.reserve(0, PAGE)
    assert pools.take_dirty() and not pools.take_dirty()
    pools.reserve(0, PAGE - 3)  # no new page
    pools.release(1)  # nothing mapped: the row already parks
    assert not pools.take_dirty()
    pools.release(0)
    assert pools.take_dirty()
