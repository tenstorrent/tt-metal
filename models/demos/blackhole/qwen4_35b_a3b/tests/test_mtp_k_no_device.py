# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP6 host checks (no device): ``ttnn/mtp_k.py`` for k = 1 | 2 | 3.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=<tests dir> tests/test_mtp_k_no_device.py
"""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_k as K
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_rows, mtp_v2


def test_sizes():
    assert [K.max_users(k) for k in (1, 2, 3)] == [16, 10, 8]
    assert [K.users_per_pair_max(k) for k in (1, 2, 3)] == [8, 5, 4]
    assert [K.dead_rows(k, 4) for k in (1, 2, 3)] == [24, 20, 16]
    for bad in (0, 4, -1):
        with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
            K.check_k(bad)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        K.check_users(2, 11)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        K.lane_perm_matrix(2, 12, 6, 0)  # 6 users x 3 rows > 16 lanes


@pytest.mark.parametrize("B,h", [(4, 2), (8, 4), (16, 8), (7, 4)])
def test_k1_equals_the_v2_functions(B, h):
    for pair in (0, 1):
        for canonical in (False, True):
            assert torch.equal(
                K.lane_perm_matrix(1, B, h, pair, canonical), mtp_v2.lane_perm_matrix(B, h, pair, canonical)
            )
    pos = np.arange(B) * 37 + 5
    assert K.lane_positions(1, pos, B, h) == mtp_v2.lane_positions(pos, B, h)
    ups, downs, keep = K.shift_matrices(1, B)
    up, dn, kp = mtp_rows.shift_matrices(B)
    assert torch.equal(ups[0], up) and torch.equal(downs[0], dn) and torch.equal(keep, kp)


@pytest.mark.parametrize("k,B,h", [(2, 4, 2), (2, 10, 5), (3, 4, 2), (3, 8, 4)])
def test_lane_maps_k(k, B, h):
    g = k + 1
    for canonical in (False, True):
        seen = set()
        for pair in (0, 1):
            P = K.lane_perm_matrix(k, B, h, pair, canonical)
            assert set(P.sum(1).tolist()) <= {0.0, 1.0} and set(P.sum(0).tolist()) <= {0.0, 1.0}
            for i, u in enumerate(K.users_of_pair(pair, B, h)):
                for j in range(g):
                    lane = K.lane_row(k, pair, i, j, canonical)
                    assert P[lane, K.compact_lane(B, u, j)] == 1
                    seen.add((pair, lane))
        assert len(seen) == g * B
    pos = np.arange(B) * 11 + 3
    lp = K.lane_positions(k, pos, B, h)
    for pair in (0, 1):
        for i, u in enumerate(K.users_of_pair(pair, B, h)):
            assert [lp[K.lane_row(k, pair, i, j)] for j in range(g)] == [pos[u] + j for j in range(g)]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_shift_matrices_move_groups(k):
    B = K.max_users(k) - 1
    ups, downs, keep = K.shift_matrices(k, B)
    x = torch.randn(32, 5)
    for j in range(1, k + 1):
        moved = ups[j - 1] @ x
        assert torch.equal(moved[:B], x[j * B : (j + 1) * B]) and not moved[B:].any()
        back = downs[j - 1] @ moved
        assert torch.equal(back[j * B : (j + 1) * B], x[j * B : (j + 1) * B]) and not back[:B].any()
    assert keep[:B].all() and not keep[B:].any()


# ---- the verdict against a plain greedy toy model ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_verdict_equals_plain_greedy(k):
    """Toy model: next token = T[last token].  A round's row j holds the token d_j (row 0: x); the main output y_j = T[row j token] is the true next token only on the accepted prefix."""
    rng = np.random.default_rng(k)
    V, B = 11, 6
    for _ in range(200):
        T = rng.integers(0, V, size=V)
        x = rng.integers(0, V, size=B)
        truth = np.zeros((B, k + 2), dtype=np.int64)  # greedy stream: x, g1, g2 ...
        truth[:, 0] = x
        for j in range(1, k + 2):
            truth[:, j] = T[truth[:, j - 1]]
        # drafts: right with prob .6 else wrong
        d = np.where(rng.random((B, k)) < 0.6, truth[:, 1 : k + 1], rng.integers(0, V, size=(B, k)))
        rows = np.concatenate([x[:, None], d], axis=1)  # [B, k+1] round input tokens
        y = T[rows]  # [B, k+1]
        cand = rng.integers(0, V, size=(B, k + 1, k))
        a, adv, emitted, x_next, d_next = K.verdict(y, d, cand)
        for u in range(B):
            want = 0
            while want < k and d[u, want] == truth[u, want + 1]:
                want += 1
            assert a[u] == want and adv[u] == want + 1
            assert emitted[u] == truth[u, 1 : want + 2].tolist()  # y_0 .. y_a are the true next tokens
            assert x_next[u] == truth[u, want + 1] and (d_next[u] == cand[u, want]).all()


# ---- GDN roles ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_ring_chain_equals_direct_selection(k):
    rng = np.random.default_rng(10 + k)
    B, W = 7, 5
    names = K.roles(k)
    assert names == ["A", "B", "C"] + [f"W{j}" for j in range(1, k + 2)]
    for _ in range(50):
        seq = {r: rng.standard_normal((B, W)).astype(np.float32) for r in names}
        adv = rng.integers(1, k + 2, size=B)
        got = K.chain_ring(k, seq, adv)
        a_n, b_n, c_n = K.ring_after(k, adv)
        for u in range(B):
            assert np.array_equal(got["A"][u], seq[a_n[u]][u])
            assert np.array_equal(got["B"][u], seq[b_n[u]][u])
            assert np.array_equal(got["C"][u], seq[c_n[u]][u])
        for r in names[3:]:  # the scratch roles are never written by the chain
            assert np.array_equal(got[r], seq[r])


def test_ring_chain_k1_is_the_v1_where_chain():
    """``GdnShard.commit``: a' = m ? c : b, b' = m ? w1 : c, c' = m ? w2 : w1 (m = advanced 2), in this order."""
    rng = np.random.default_rng(3)
    seq = {r: rng.standard_normal((6, 4)) for r in K.roles(1)}
    adv = rng.integers(1, 3, size=6)
    m = (adv == 2)[:, None]
    a, b, c, w1, w2 = (seq[r] for r in K.roles(1))
    a2 = np.where(m, c, b)
    b2 = np.where(m, w1, c)
    c2 = np.where(m, w2, w1)
    got = K.chain_ring(1, seq, adv)
    assert np.array_equal(got["A"], a2) and np.array_equal(got["B"], b2) and np.array_equal(got["C"], c2)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_state_chain_selects_the_snapshot(k):
    rng = np.random.default_rng(20 + k)
    B = 6
    for _ in range(30):
        snaps = [rng.standard_normal((B, 3, 4)) for _ in range(k)]
        state = rng.standard_normal((B, 3, 4))
        adv = rng.integers(1, k + 2, size=B)
        got = K.chain_state(k, snaps, state, adv)
        for u in range(B):
            want = state[u] if adv[u] == k + 1 else snaps[adv[u] - 1][u]
            assert np.array_equal(got[u], want)


def test_conv_roles_replay_a_sequential_stream():
    """Run rounds of random accept counts on a stream of conv rows (row t = t): the history (A, B, C) after every commit is the three rows before the next position, and every step
    reads exactly the three rows before its own position (the role bookkeeping of the k + 1 steps)."""
    for k in (1, 2, 3):
        rng = np.random.default_rng(30 + k)
        B = 5
        pos = rng.integers(3, 20, size=B)  # next position of every user
        ring = {u: (pos[u] - 3, pos[u] - 2, pos[u] - 1) for u in range(B)}
        for _ in range(60):
            seq = {u: list(ring[u]) + [pos[u] + j for j in range(k + 1)] for u in range(B)}
            for j in range(k + 1):  # step j reads seq[j..j+2] = the 3 rows before position pos + j
                for u in range(B):
                    assert tuple(seq[u][j : j + 3]) == (pos[u] + j - 3, pos[u] + j - 2, pos[u] + j - 1)
            adv = rng.integers(1, k + 2, size=B)
            for u in range(B):
                ring[u] = tuple(seq[u][adv[u] : adv[u] + 3])
                pos[u] += adv[u]
                assert ring[u] == (pos[u] - 3, pos[u] - 2, pos[u] - 1)


# ---- PLE ------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_ple_taps_and_writes_replay_a_sequential_stream(k):
    """Per-lane rings over random accept counts: row c at position q = p + c reads x_{q-9}, x_{q-6}, x_{q-3} (ring slot or the stash of the same round); the commit leaves slot s with the
    latest committed x_t, t % 9 == s."""
    rng = np.random.default_rng(40 + k)
    B = 6
    pos = rng.integers(9, 30, size=B)
    ring = np.full((B, K.SLOTS), -1, dtype=np.int64)  # ring[u, s] = the position whose x the slot holds
    for u in range(B):
        for t in range(pos[u] - 9, pos[u]):
            ring[u, t % 9] = t
    for _ in range(80):
        plan = K.ple_tap_plan(k, pos)
        for c, taps in enumerate(plan):
            for i, (kind, src) in enumerate(taps):
                want = pos + c - (9 - 3 * i)
                if kind == "ring":
                    got = ring[np.arange(B), src]
                else:
                    assert (k, c, i) == (3, 3, 2) and src == 0  # the only same-round tap
                    got = pos + src
                assert np.array_equal(got, want), (k, c, i)
        adv = rng.integers(1, k + 2, size=B)
        for c, slots in enumerate(K.ple_write_slots(k, pos, adv)):
            for u in range(B):
                if slots[u] >= 0:
                    ring[u, slots[u]] = pos[u] + c
        pos = pos + adv
        for u in range(B):  # every slot holds one of the last 9 committed positions
            assert sorted(ring[u].tolist()) == list(range(pos[u] - 9, pos[u]))


def test_onehot_ignores_negative_slots():
    m = K.onehot([3, -1, None, 11])
    assert m.shape == (9, 1, 32, 1) and m[3, 0, 0, 0] == 1 and m[2, 0, 3, 0] == 1 and m.sum() == 2
