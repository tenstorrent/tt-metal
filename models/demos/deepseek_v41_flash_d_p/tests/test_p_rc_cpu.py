# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of tt/p_rc.py (P's routing over decode's replica slots) against decode's moe_rc.Plan / moe_place.p_router_perm: every slot a token
is routed to holds the weights of the expert the router picked, the split keeps every row, and the per-chip loads. Tables: the image's
release table if present (DSV41_MOE_RC_TABLE), else random in-column tables."""
import os

import numpy as np
import pytest

from models.demos.deepseek_v41_flash_d_p.tt import p_rc

TABLE = os.environ.get(
    "DSV41_MOE_RC_TABLE",
    "/home/container_app_user/tt-inference-server/release/dsv41_flash_rel8/opt/rc_tables_agentfit.npz",
)


def sequential_perm():
    """moe_place.p_router_perm under the sequential placement (no device import)"""
    per = {d: sorted(e for e in range(p_rc.NE) if p_rc.seq_chip(e) == d) for d in range(p_rc.NCHIP)}
    return [per[b // p_rc.EPC][b % p_rc.EPC] for b in range(p_rc.NE)]


def random_rep(R, seed):
    g = np.random.default_rng(seed)
    rep = np.full(p_rc.NE, -1, dtype=np.int64)
    room = np.full(p_rc.NCHIP, R)
    for e in g.permutation(p_rc.NE)[: R * p_rc.NCHIP]:
        h = p_rc.seq_chip(int(e))
        cand = [c for c in range(h % p_rc.COLS, p_rc.NCHIP, p_rc.COLS) if c != h and room[c] > 0]
        if cand:
            c = int(g.choice(cand))
            rep[e] = c
            room[c] -= 1
    return rep


def tables(R):
    out = [("random0", random_rep(R, 0)), ("random1", random_rep(R, 1)), ("none", None)]
    if os.path.exists(TABLE):
        z = np.load(TABLE)
        out += [(f"release L{l}", z[f"rep_r{R}"][l]) for l in (0, 5, 21)]
    return out


@pytest.mark.parametrize("R", [1, 2])
def test_slots_hold_the_routed_expert(R):
    perm = sequential_perm()
    try:
        from models.demos.blackhole.deepseek_v41_flash.tt import moe_place

        assert list(moe_place.p_router_perm(0)) == perm or os.environ.get("DSV41_MOE_PLACE")
    except ImportError:
        pass
    g = np.random.default_rng(7)
    for name, rep in tables(R):
        t = p_rc.lut(rep, R, perm)
        held = p_rc.slot_blocks(rep, R, perm)
        slots = p_rc.EPC + R
        ids = np.stack([g.choice(p_rc.NE, 6, replace=False) for _ in range(256)])
        cols = np.arange(256) % 32
        s = p_rc.remap(ids, cols, t)
        # the slot a pick lands on holds that pick's expert
        assert (held[s // slots, s % slots] == ids).all(), name
        # a pick that stays home: chip b // 12
        stay = p_rc.split_bit(cols[:, None], ids) == 0
        assert (s[stay] // slots == ids[stay] // p_rc.EPC).all(), name
        # a replica's chip is in the home's mesh column
        assert ((s // slots) % p_rc.COLS == (ids // p_rc.EPC) % p_rc.COLS).all(), name
        # decode's slot contents (moe_rc.Plan rule) == P's: slot 12 + j of chip c holds sorted(decode ids)[j]
        if rep is not None:
            for (c, j), e in p_rc.replica_slots(rep, R).items():
                assert perm[held[c, p_rc.EPC + j]] == e, (name, c, j)


@pytest.mark.parametrize("R", [1, 2])
def test_split_keeps_rows(R):
    perm = sequential_perm()
    g = np.random.default_rng(3)
    for name, rep in tables(R):
        t = p_rc.lut(rep, R, perm)
        slots = p_rc.EPC + R
        T = 1280
        hot = g.choice(p_rc.NE, 4, replace=False)
        ids = np.stack(
            [
                np.concatenate(
                    [[hot[g.integers(4)]], g.choice(np.setdiff1d(np.arange(p_rc.NE), hot), 5, replace=False)]
                )
                for i in range(T)
            ]
        )
        s = p_rc.remap(ids, np.arange(T) % 32, t)
        by_block = np.bincount(ids.ravel(), minlength=p_rc.NE)
        held = p_rc.slot_blocks(rep, R, perm).ravel()
        by_slot = np.bincount(s.ravel(), minlength=p_rc.NCHIP * slots)
        back = np.zeros(p_rc.NE, dtype=np.int64)
        np.add.at(back, held[held >= 0], by_slot[held >= 0])
        assert (back == by_block).all(), name  # every row lands on exactly one holder
        for b in hot:  # a replicated hot expert: about half its rows on the copy
            if (t[b] >> 16) != p_rc.NO_REPLICA:
                assert abs(by_slot[t[b] >> 16] - by_block[b] / 2) <= by_block[b] * 0.15 + 4, (name, int(b))


@pytest.mark.parametrize("R", [1, 2])
def test_kernel_lut_tile_matches(R):
    """The head's LUT tile (head_weights.cpp: home slot at e, replica slot + 1 at 512 + e, 0: none - row-major 32 x 32 before
    tilizing) read the way router_common.hpp routing_rows::slot_of reads it (uint32 mix of column and expert) == p_rc.remap
    """
    perm = sequential_perm()
    for name, rep in tables(R):
        t = p_rc.lut(rep, R, perm)
        tile = np.zeros(1024, dtype=np.uint32)
        for e in range(p_rc.NE):
            home, r = int(t[e]) & 0xFFFF, int(t[e]) >> 16
            tile[e] = home
            tile[512 + e] = 0 if r == p_rc.NO_REPLICA else r + 1

        def slot_of(expert, column):
            replica = int(tile[expert + 512])
            mix = (column * 0x9E3779B1 + expert * 0x85EBCA6B) & 0xFFFFFFFF
            return replica - 1 if (replica != 0 and (mix >> 31)) else int(tile[expert])

        cols = np.arange(32)
        ids = np.tile(np.arange(p_rc.NE)[None, :], (32, 1))
        want = p_rc.remap(ids, cols, t)
        got = np.array([[slot_of(int(e), int(c)) for e in range(p_rc.NE)] for c in cols])
        assert (got == want).all(), name
        assert (t < 2**31).all(), name  # (the packed words survive int32 on their way to a uint32 tensor)
