# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-0 golden host checks (no device): ``ttnn/dfl/iface.py``, the frozen Dflash2 interface contract.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=<tests dir> tests/test_dfl_iface_no_device.py

Every literal below is a frozen golden value (a change is an interface change request, INTERFACE.md section 9).  The k = 1 | 2 | 3 cases assert bit equality with ``mtp_k`` / ``mtp_v2``.
"""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_k, mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I

ALL_W = range(2, 9)
RNG = np.random.default_rng(20261215)
SPECIAL = [0, 1, I.VOCAB - 1, I.MASK_TOKEN_ID, 151645]  # specials: first / last id, the mask token, an EOS-like id


# ---- constants and sizes (golden) -------------------------------------------------------------------------------------------------------
def test_constants_golden():
    assert (I.IFACE_VERSION, I.TILE_ROWS, I.LANES_PER_PAIR, I.MAX_W) == (1, 32, 16, 8)
    assert (
        I.K_SET == (3, 4, 5, 7)
        and I.SERVED == ((4, 3), (4, 4), (4, 5), (4, 7), (8, 3), (16, 1))
        and I.SERVED_K == (1, 3, 4, 5, 7)
    )
    assert I.TAP_TARGET_LAYERS == (19, 23, 27, 31, 35) and I.TAP_READ_LAYERS == (20, 24, 28, 32, 36)
    assert (I.taps_shape(), I.taps_bytes(), I.FC_IN) == ((5, 32, 2048), 655360, 10240)
    assert I.KV_BYTES_PER_TOKEN == 5120 and I.ring_slot(2080) == 0 and I.ring_slot(2079) == 2079
    assert I.ring_bytes_per_chip(4) == 21_299_200 and I.ring_record_bytes() == 10_649_600
    assert [I.ring_min_slots(W) for W in (2, 4, 5, 6, 8)] == [
        2048,
        2050,
        2051,
        2052,
        2054,
    ] and I.RING_SLOTS >= I.ring_min_slots(8)
    assert I.snapshot_bytes_per_chip(8, 4) == 440_401_920 and I.snapshot_slots(8) == 7
    assert [I.ring_pages(W) for W in (2, 4, 8)] == [5, 7, 11]  # production k = 1 has 5 pages (A B C W1 W2)
    assert [I.kv_head_of_chip(c) for c in range(4)] == [0, 0, 1, 1]


def test_cfg_table():
    ok = {(B, K) for B in range(1, 17) for K in range(1, 8) if B * (K + 1) <= 32 and ((B + 1) // 2) * (K + 1) <= 16}
    for B in range(1, 17):
        for K in range(1, 8):
            if (B, K) in ok:
                c = I.Cfg(B, K)
                assert (c.W, c.rows, c.pad_rows) == (K + 1, B * (K + 1), 32 - B * (K + 1))
            else:
                with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
                    I.Cfg(B, K)
    assert [(I.Cfg(*bk).rows, I.Cfg(*bk).pad_rows, I.Cfg(*bk).h) for bk in I.SERVED] == [
        (16, 16, 2),
        (20, 12, 2),
        (24, 8, 2),
        (32, 0, 2),
        (32, 0, 4),
        (32, 0, 8),
    ]
    assert all(I.compile_cfg(*bk).served for bk in I.SERVED)
    for bad in ((4, 1), (4, 2), (4, 6), (8, 4), (8, 7), (5, 5)):
        with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
            I.compile_cfg(*bad)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.Cfg(8, 7)  # 64 rows
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.Cfg(5, 5)  # 3 users per pair x 6 rows = 18 lanes > 16


def test_wide_from_env():
    assert I.wide_from_env({}) is None and I.wide_from_env({"QWEN4_WIDE": ""}) is None
    assert [I.wide_from_env({"QWEN4_WIDE": str(w)}) for w in (2, 4, 5, 6, 8)] == [2, 4, 5, 6, 8]
    for bad in ("3", "7", "9", "x", "-4", "1"):
        with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
            I.wide_from_env({"QWEN4_WIDE": bad})


# ---- I1 row / lane maps ---------------------------------------------------------------------------------------------------------------
def test_compact_rows_roundtrip_and_golden():
    for B, K in I.SERVED:
        c = I.Cfg(B, K)
        seen = set()
        for u in range(B):
            for j in range(c.W):
                r = I.compact_row(c, u, j)
                assert r == j * B + u and I.compact_user_row(c, r) == (u, j)
                seen.add(r)
        assert seen == set(range(c.rows))
        assert all(I.compact_user_row(c, r) is None for r in range(c.rows, 32))
    c = I.Cfg(4, 7)
    assert [I.compact_row(c, 1, j) for j in range(8)] == [1, 5, 9, 13, 17, 21, 25, 29]
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.compact_row(c, 4, 0)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.compact_row(c, 0, 8)


def test_lane_table_golden_b4_k7():
    t = I.lane_to_compact(I.Cfg(4, 7)).tolist()
    # pair 0 = users 0, 1 on lanes 0..15 (user i row j at 8 i + j), pair 1 = users 2, 3 on lanes 16..31; entries are compact rows j * 4 + u
    assert t[:8] == [0, 4, 8, 12, 16, 20, 24, 28] and t[8:16] == [1, 5, 9, 13, 17, 21, 25, 29]
    assert t[16:24] == [2, 6, 10, 14, 18, 22, 26, 30] and t[24:] == [3, 7, 11, 15, 19, 23, 27, 31]
    t = I.lane_to_compact(I.Cfg(8, 3)).tolist()  # h = 4 users per pair x 4 rows = 16 lanes
    assert t[:4] == [0, 8, 16, 24] and t[12:16] == [3, 11, 19, 27] and t[16:20] == [4, 12, 20, 28]
    t = I.lane_to_compact(I.Cfg(4, 3)).tolist()  # 8 live lanes per pair, the rest dead
    assert (
        t[:8] == [0, 4, 8, 12, 1, 5, 9, 13]
        and set(t[8:16]) == {-1}
        and t[16:24] == [2, 6, 10, 14, 3, 7, 11, 15]
        and set(t[24:]) == {-1}
    )


@pytest.mark.parametrize("B,K", I.SERVED)
def test_lane_maps_are_injective_and_consistent(B, K):
    c = I.Cfg(B, K)
    t = I.lane_to_compact(c)
    live = t[t >= 0]
    assert sorted(live.tolist()) == list(range(c.rows))  # every live compact row feeds exactly one lane
    for pair in range(2):
        P = I.lane_perm_matrix(c, pair)
        x = np.arange(32, dtype=np.float32) + 1
        y = P @ x
        for i, u in enumerate(I.users_of_pair(c, pair)):
            for j in range(c.W):
                assert y[I.lane_row(c, pair, i, j)] == I.compact_row(c, u, j) + 1
        assert int(P.sum()) == len(I.users_of_pair(c, pair)) * c.W
    pos = np.arange(1, B + 1) * 10
    lp = I.lane_positions(c, pos)
    for pair in range(2):
        for i, u in enumerate(I.users_of_pair(c, pair)):
            assert [lp[I.lane_row(c, pair, i, j)] for j in range(c.W)] == [int(pos[u]) + j for j in range(c.W)]
    assert sum(1 for v in lp if v == 0) == 32 - c.rows


@pytest.mark.parametrize("B,h", [(4, 2), (8, 4), (7, 4)])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_equals_mtp_k_lane_maps(B, h, k):
    if B * (k + 1) > 32 or h * (k + 1) > 16:
        pytest.skip("geometry does not exist at this k")
    c = I.Cfg(B, k)
    assert c.h == h
    pos = np.arange(B) * 37 + 5
    assert I.lane_positions(c, pos) == mtp_k.lane_positions(k, pos, B, h)
    for pair in (0, 1):
        assert np.array_equal(I.lane_perm_matrix(c, pair), mtp_k.lane_perm_matrix(k, B, h, pair).numpy())
    for u in range(B):
        for j in range(k + 1):
            assert I.compact_row(c, u, j) == mtp_k.compact_lane(B, u, j)
    if k == 1:
        for pair in (0, 1):
            assert torch.equal(
                torch.from_numpy(I.lane_perm_matrix(c, pair)), mtp_v2.lane_perm_matrix(B, h, pair, False)
            )
        assert I.lane_positions(c, pos) == mtp_v2.lane_positions(pos, B, h)


@pytest.mark.parametrize("B,K", I.SERVED)
def test_pack_ids_pad_and_unpack(B, K):
    c = I.Cfg(B, K)
    x = RNG.integers(0, I.VOCAB, B)
    d = RNG.integers(0, I.VOCAB, (B, K))
    ids = I.pack_ids(c, x, d)
    assert ids.dtype == np.uint32 and ids.shape == (32,)
    for u in range(B):
        assert ids[I.compact_row(c, u, 0)] == x[u]
        for j in range(1, K + 1):
            assert ids[I.compact_row(c, u, j)] == d[u, j - 1]
    assert (ids[c.rows :] == ids[I.PAD_SOURCE_ROW]).all()  # padded rows replicate compact row 0
    y32 = np.arange(32) * 3
    assert np.array_equal(
        I.unpack_rows(c, y32), np.array([[y32[I.compact_row(c, u, j)] for j in range(c.W)] for u in range(B)])
    )
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.pack_ids(c, x, d[:, :-1])


def test_draft_block_ids():
    c = I.Cfg(4, 7)
    x = np.array([5, 6, 7, 8])
    ids = I.draft_block_ids(c, x)
    assert ids[:4].tolist() == [5, 6, 7, 8] and (ids[4:] == 248077).all()
    c = I.Cfg(4, 3)
    ids = I.draft_block_ids(c, x)
    assert ids[:4].tolist() == [5, 6, 7, 8] and (ids[4:16] == 248077).all() and (ids[16:] == 5).all()


# ---- I2 verdict (exhaustive) --------------------------------------------------------------------------------------------------------------
def _scenario(c, a_target, draw):
    """y / d [B, W] / [B, K] where user u accepts exactly a_target[u] drafts: matches up to a, a mismatch at a + 1 (when a < K), then a draw of agreeing / disagreeing tails (resurrection test)."""
    B, K, W = c.B, c.K, c.W
    y = RNG.integers(0, I.VOCAB, (B, W))
    if draw == 2:  # specials also in y (before d is derived from it)
        y[:, 0] = SPECIAL[draw]
        y[:, 1] = SPECIAL[(draw + 1) % len(SPECIAL)]
    d = np.zeros((B, K), np.int64)
    for u in range(B):
        a = a_target[u]
        for i in range(K):  # draft i + 1 compares with y[u, i]
            if i < a:
                d[u, i] = y[u, i]
            elif i == a:
                d[u, i] = (y[u, i] + 1) % I.VOCAB
            else:  # after the first mismatch: tails that AGREE (draw 0), disagree (1), or special values (2)
                d[u, i] = (
                    y[u, i] if draw == 0 else (y[u, i] + 1) % I.VOCAB if draw == 1 else SPECIAL[(u + i) % len(SPECIAL)]
                )
    return y, d


@pytest.mark.parametrize("B,K", I.SERVED)
def test_verdict_exhaustive_adv(B, K):
    c = I.Cfg(B, K)
    pos = np.arange(B) * 11 + 100
    for draw in range(3):
        for a0 in range(K + 1):  # every ADV = 1 .. W on every user, rotated so each user sees each value
            a_target = [(a0 + u) % (K + 1) for u in range(B)]
            y, d = _scenario(c, a_target, draw)
            v = I.verdict(c, y, d, pos)
            assert v.a.tolist() == a_target and v.adv.tolist() == [a + 1 for a in a_target]
            for u in range(B):
                a = a_target[u]
                assert (
                    v.emitted[u] == y[u, : a + 1].tolist() and v.x_next[u] == y[u, a] and v.p_next[u] == pos[u] + a + 1
                )
            assert I.check_accepted_counts(c, v.adv).tolist() == v.adv.tolist()


def test_verdict_num_valid_caps_and_zero():
    c = I.Cfg(4, 7)
    y = RNG.integers(0, I.VOCAB, (4, 8))
    d = y[:, :7].copy()  # everything would be accepted
    assert I.verdict(c, y, d, np.zeros(4, np.int64)).adv.tolist() == [8, 8, 8, 8]
    nv = [0, 3, 7, 5]
    assert I.verdict(c, y, d, np.zeros(4, np.int64), nv).adv.tolist() == [
        1,
        4,
        8,
        6,
    ]  # a fresh row (num_valid 0) is a forced-reject round, adv 1


@pytest.mark.parametrize("k", [1, 2, 3])
def test_verdict_equals_mtp_k(k):
    B = 4
    c = I.Cfg(B, k)
    for _ in range(50):
        y = RNG.integers(0, 5, (B, k + 1))  # tiny vocab: many accepts
        d = RNG.integers(0, 5, (B, k))
        cand = RNG.integers(0, 9, (B, k + 1, k))
        a, adv, emitted, x_next, _ = mtp_k.verdict(y, d, cand)
        v = I.verdict(c, y, d, np.zeros(B, np.int64))
        assert (v.a == a).all() and (v.adv == adv).all() and (v.x_next == x_next).all() and v.emitted == emitted


def test_check_accepted_counts_raises():
    c = I.Cfg(4, 7)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.check_accepted_counts(c, [1, 2, 3, 9])
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.check_accepted_counts(c, [0, 2, 3, 4])
    I.check_accepted_counts(c, [0, 2, 3, 4], live=[False, True, True, True])  # a dead row's count is not read
    with pytest.raises(I.AdvMismatch):  # allow-pytest.raises: run with --noconftest
        I.check_accepted_counts(c, [1, 2, 3, 4], dev_adv=[1, 2, 3, 5])
    I.check_accepted_counts(c, [1, 2, 3, 4], dev_adv=[1, 2, 3, 4])
    I.check_accepted_counts(c, [1, 2, 3, 4], dev_adv=[1, 2, 3, 8], live=[True, True, True, False])


def test_consumed_tokens():
    assert I.consumed_tokens(10, [11, 12, 13], 1) == [10]
    assert I.consumed_tokens(10, [11, 12, 13], 3) == [10, 11, 12]
    assert I.consumed_tokens(10, [11, 12, 13], 4) == [10, 11, 12, 13]


# ---- I2 conv ring roles, GDN state ---------------------------------------------------------------------------------------------------
def test_roles_golden():
    assert I.roles(2) == ["A", "B", "C", "W1", "W2"]
    assert I.roles(8) == ["A", "B", "C"] + [f"W{j}" for j in range(1, 9)] and len(I.roles(8)) == 11
    assert I.step_reads(8, 0) == (["A", "B", "C"], "W1") and I.step_reads(8, 7) == (["W5", "W6", "W7"], "W8")
    assert I.ring_after(8, [1]) == (["B"], ["C"], ["W1"]) and I.ring_after(8, [8]) == (["W6"], ["W7"], ["W8"])
    for adv in range(1, 9):  # ring after adv: seq[adv], seq[adv + 1], seq[adv + 2]
        s = I.roles(8)
        assert I.ring_after(8, [adv]) == ([s[adv]], [s[adv + 1]], [s[adv + 2]])


@pytest.mark.parametrize("W", ALL_W)
def test_chain_ring_is_the_stream_gather(W):
    """Simulate the conv history over a token stream: after a commit of adv rows the ring (A, B, C) holds the rows of positions p' - 3 .. p' - 1."""
    B = 5
    p = RNG.integers(10, 1000, B)
    names = I.roles(W)
    for adv0 in range(1, W + 1):
        adv = np.array([(adv0 + u - 1) % W + 1 for u in range(B)])
        seq = {}
        for i, nm in enumerate(
            names
        ):  # seq[i] = conv row of position p + i - 3 (history rows t-3, t-2, t-1, then round rows 0 .. W-1)
            seq[nm] = (p + i - 3).reshape(B, 1).astype(np.float32)
        out = I.chain_ring(W, seq, adv)
        pn = p + adv
        for nm, off in (("A", -3), ("B", -2), ("C", -1)):
            assert (out[nm][:, 0] == pn + off).all(), (W, adv.tolist(), nm)
        assert all(
            np.array_equal(out[r], seq[r]) for r in names[3:]
        )  # the W pages are untouched (garbage past adv stays until overwritten)
        ra, rb, rc = I.ring_after(W, adv.tolist())
        assert all(
            seq[ra[u]][u, 0] == pn[u] - 3 and seq[rb[u]][u, 0] == pn[u] - 2 and seq[rc[u]][u, 0] == pn[u] - 1
            for u in range(B)
        )


@pytest.mark.parametrize("k", [1, 2, 3])
def test_chain_equals_mtp_k(k):
    W, B = k + 1, 6
    adv = RNG.integers(1, W + 1, B)
    seq = {r: RNG.standard_normal((B, 7)).astype(np.float32) for r in mtp_k.roles(k)}
    assert I.roles(W) == mtp_k.roles(k)
    a, b = I.chain_ring(W, seq, adv), mtp_k.chain_ring(k, seq, adv)
    assert all(np.array_equal(a[r], b[r]) for r in seq)
    snaps = [RNG.standard_normal((B, 4, 3)).astype(np.float32) for _ in range(k)]
    st = RNG.standard_normal((B, 4, 3)).astype(np.float32)
    assert np.array_equal(I.chain_state(W, snaps, st, adv), mtp_k.chain_state(k, snaps, st, adv))
    fl, mf = I.commit_flags(W, adv), mtp_k.chain_masks(k, adv)
    assert all(np.array_equal(fl[g][m], mf[g][m]) for g in ("ge", "eq") for m in mf[g])
    assert I.ring_after(W, adv.tolist()) == mtp_k.ring_after(k, adv.tolist())
    assert [I.step_reads(W, j) for j in range(W)] == [mtp_k.step_reads(k, j) for j in range(W)]


@pytest.mark.parametrize("W", ALL_W)
def test_chain_state_picks_snapshot_adv(W):
    B = 6
    adv = np.array([(u % W) + 1 for u in range(B)])
    snaps = [np.full((B, 3), 100.0 * m, np.float32) for m in range(1, W)]  # S_1 .. S_{W-1}
    live = np.full((B, 3), 100.0 * W, np.float32)  # S_W
    out = I.chain_state(W, snaps, live, adv)
    assert (out[:, 0] == 100.0 * adv).all()


def test_snapshot_layout_dense_and_disjoint():
    for W, B in ((8, 4), (4, 8), (6, 4), (5, 4)):
        idx = [
            I.snapshot_index(W, B, lane, adv, h)
            for lane in range(B)
            for adv in range(1, W)
            for h in range(I.GDN_HEADS_PER_CHIP)
        ]
        assert sorted(idx) == list(range(B * (W - 1) * I.GDN_HEADS_PER_CHIP))  # dense, no hole, no overlap
        assert len(idx) * I.GDN_STATE_BYTES * I.GDN_LAYERS == I.snapshot_bytes_per_chip(W, B)
    for bad in ((8, 4, 0, 8, 0), (8, 4, 0, 0, 0), (8, 4, 4, 1, 0), (8, 4, 0, 1, 8)):
        with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
            I.snapshot_index(*bad)


# ---- I2 PLE 9-slot ring --------------------------------------------------------------------------------------------------------------------
def test_ple_plan_golden_w8():
    plan = I.ple_tap_plan(8, [100])
    kinds = [[t[0] for t in row] for row in plan]
    assert kinds[:3] == [["ring"] * 3] * 3  # rows 0..2: ring only
    assert [row[2] for row in plan[3:]] == [
        ("stash", c - 3) for c in range(3, 8)
    ]  # rows 3..7: the last tap is row c - 3 of the same round
    assert plan[6][1] == ("stash", 0) and plan[7][1] == ("stash", 1)  # rows 6, 7 tap TWO same-round rows
    assert all(plan[c][1][0] == "ring" for c in range(6)) and all(plan[c][0][0] == "ring" for c in range(8))
    assert (
        plan[0][0][1].tolist() == [100 % 9]
        and plan[0][1][1].tolist() == [(100 + 3) % 9]
        and plan[0][2][1].tolist() == [(100 + 6) % 9]
    )


@pytest.mark.parametrize("k", [1, 2, 3])
def test_ple_equals_mtp_k(k):
    pos, adv = RNG.integers(0, 10_000, 6), RNG.integers(1, k + 2, 6)
    pa, pb = I.ple_tap_plan(k + 1, pos), mtp_k.ple_tap_plan(k, pos)
    for ra, rb in zip(pa, pb):
        for ta, tb in zip(ra, rb):
            assert ta[0] == tb[0] and (np.array_equal(ta[1], tb[1]) if ta[0] == "ring" else ta[1] == tb[1])
    for sa, sb in zip(I.ple_write_slots(k + 1, pos, adv), mtp_k.ple_write_slots(k, pos, adv)):
        assert np.array_equal(sa, sb)
    s = [None, 3, 13, 4, 0, 8]
    assert np.array_equal(I.ple_onehot(s), mtp_k.onehot(s))


def _ple_run(W, commit_all=False, rounds=400, lanes=4):
    """Random rounds on the 9-slot ring: every tap read must return the value of position p + c - 9 + 3 i (ring or same-round stash).  The ring value of a position is the position itself."""
    p = RNG.integers(20, 40, lanes)
    ring = np.zeros((lanes, 9), np.int64)
    for u in range(lanes):
        for q in range(p[u] - 9, p[u]):
            ring[u, q % 9] = q
    for _ in range(rounds):
        adv = RNG.integers(1, W + 1, lanes)
        plan = I.ple_tap_plan(W, p)
        for c, taps in enumerate(plan):
            for i, (kind, ref) in enumerate(taps):
                want = p + c - 9 + 3 * i
                got = (
                    ring[np.arange(lanes), ref] if kind == "ring" else p + ref
                )  # a stash holds row ref's value (its position p + ref)
                if not np.array_equal(got, want):
                    return False
        slots = I.ple_write_slots(W, p, adv)
        for c in range(W):
            for u in range(lanes):
                s = slots[c][u] if not commit_all else (p[u] + c) % 9
                if s >= 0:
                    ring[u, s] = p[u] + c
        p = p + adv
    return True


@pytest.mark.parametrize("W", ALL_W)
def test_ple_commit_rule_on_the_9_slot_ring(W):
    assert _ple_run(W)


def test_ple_commit_all_rows_is_wrong():  # negative control: the "write row c iff adv >= c + 1" rule is load-bearing
    assert not _ple_run(8, commit_all=True)


# ---- I3 taps -------------------------------------------------------------------------------------------------------------------------------
def test_taps_order_and_fc_input():
    c = I.Cfg(4, 7)
    taps = np.zeros((5, 32, 2048), np.float32)
    for k in range(5):
        for r in range(32):
            taps[k, r, :] = k * 1000 + r
    ut = I.taps_user_rows(c, taps, 2)
    assert ut.shape == (5, 8, 2048) and [int(ut[1, j, 0]) for j in range(8)] == [1000 + j * 4 + 2 for j in range(8)]
    f = I.fc_input(ut)
    assert f.shape == (8, 10240) and [int(f[3, k * 2048]) for k in range(5)] == [
        k * 1000 + 3 * 4 + 2 for k in range(5)
    ]  # tap-major within a row
    assert np.array_equal(f[:, :2048], ut[0]) and np.array_equal(f[:, 8192:], ut[4])
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.taps_user_rows(c, taps[:, :16], 0)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.fc_input(taps[:4])


# ---- I4 draft ring ---------------------------------------------------------------------------------------------------------------------------
def test_ring_append_segments():
    assert I.ring_append_segments(0, 8) == [(0, 0, 8)] and I.ring_append_segments(100, 8) == [(100, 0, 8)]
    assert I.ring_append_segments(2076, 8) == [(2076, 0, 4), (0, 4, 4)] and I.ring_append_segments(2079, 8) == [
        (2079, 0, 1),
        (0, 1, 7),
    ]
    assert I.ring_append_segments(2080 * 3 + 2072, 8) == [(2072, 0, 8)]
    for p in (0, 5, 2072, 2073, 2079, 2080, 4999):
        covered = [s for (s0, r0, n) in I.ring_append_segments(p, 8) for s in range(s0, s0 + n)]
        assert covered == [(p + j) % 2080 for j in range(8)]


def test_draft_ctx_range_golden():
    assert I.draft_ctx_range(5000, 0, 5000) == (2953, 5000)  # anchor row: 2047 context keys
    assert I.draft_ctx_range(5000, 7, 5000) == (2960, 5000)  # row 7: 2040
    assert I.draft_ctx_range(10, 7, 10) == (0, 10)  # cold start: everything so far


def _drive(c, slots, window, rounds, seed, adv_rule=None, restore_at=None):
    rng = np.random.default_rng(seed)
    r = I.DraftRing(c, slots, window)
    saved = None
    for n in range(rounds):
        for lane in range(c.B):
            adv = int(rng.integers(1, c.W + 1)) if adv_rule is None else adv_rule(n, lane)
            r.append(lane, int(r.dlen[lane]), adv)
            r.check_visible(lane)
        if restore_at == n:
            saved = r.snapshot(0)
        elif (
            saved is not None and n == restore_at + 20
        ):  # lane 0 jumps back: a prefix-cache style restore, then continues
            r.restore(0, saved)
            r.check_visible(0)
            saved = None
    return r


@pytest.mark.parametrize("W", range(2, 9))
@pytest.mark.parametrize("window", [8, 24])
def test_ring_minimum_is_proven_and_tight(W, window):
    c = I.Cfg(2, W - 1)
    slots = I.ring_min_slots(W, window)
    for seed in range(3):
        _drive(c, slots, window, 200, seed)  # random advances at the minimum
    _drive(c, slots, window, 200, 9, adv_rule=lambda n, lane: 1)  # the worst case: every round advances 1
    r = I.DraftRing(c, slots + 5, window)  # (any ring above the minimum is fine too)
    r.slots, r.tag = slots - 1, np.full((c.B, slots - 1), -1, np.int64)  # one slot too small: must break under adv = 1
    with pytest.raises(I.RingStale):  # allow-pytest.raises: run with --noconftest
        for n in range(200):
            r.append(0, int(r.dlen[0]), 1)
            r.check_visible(0)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.DraftRing(c, slots - 1, window)


@pytest.mark.parametrize("B,K", I.SERVED)
def test_ring_real_window_with_wraps_and_a_restore(B, K):
    c = I.Cfg(B, K)
    r = _drive(
        c, I.RING_SLOTS, I.WINDOW, 11000 // c.W + 300, 3, restore_at=300
    )  # > 2 x 2080 tokens of random advances (lane 0 additionally jumps back to a restored record at round 320)
    assert int(r.dlen[1:].min()) > 2 * I.RING_SLOTS
    assert r.check_visible(1) == 2047  # row 0 of an anchor sees 2047 context keys once warm
    r.check_visible(0)


def test_ring_cold_start_garbage_and_reset():
    c = I.Cfg(4, 7)
    r = I.DraftRing(c)
    r.append(1, 0, 1)  # first round of a lane: 8 rows written, one committed
    assert r.dlen[1] == 1 and r.check_visible(1) == 1  # the anchor sees only the committed position 0
    assert (r.tag[1, :8] == np.arange(8)).all()  # the 7 garbage rows sit in the slots, invisible
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        r.append(1, 5, 2)  # a hole: p != DLEN
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        r.append(1, 1, 9)
    r.reset(1)
    assert r.dlen[1] == 0 and (r.tag[1] == -1).all()


def test_ring_record_roundtrip():
    c = I.Cfg(4, 7)
    r = _drive(c, I.RING_SLOTS, I.WINDOW, 1100, 5)  # warm: > 2048 tokens on every lane (adv >= 1, mean 4.5)
    rec = r.snapshot(2)
    assert rec.dlen == r.dlen[2] and rec.image.shape == (2080,)
    fresh = I.DraftRing(c)
    fresh.restore(3, rec)
    assert fresh.dlen[3] == rec.dlen and fresh.check_visible(3) == 2047
    fresh.append(3, int(fresh.dlen[3]), 4)  # decode continues after the restore
    assert fresh.check_visible(3) == 2047
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        fresh.restore(0, I.RingRecord(0, np.zeros(10, np.int64)))


# ---- I6 adapter contract ---------------------------------------------------------------------------------------------------------------
def test_d2h_buffer_golden_and_next_ids():
    c = I.Cfg(4, 7)
    assert I.d2h_words(c) == 68 and I.d2h_words(I.Cfg(8, 3)) == 32 + 8 + 32 and I.d2h_words(I.Cfg(4, 3)) == 16 + 4 + 32
    for B, K in I.SERVED:
        c = I.Cfg(B, K)
        x, d, adv = RNG.integers(0, I.VOCAB, B), RNG.integers(0, I.VOCAB, (B, K)), RNG.integers(1, c.W + 1, B)
        y32 = RNG.integers(0, I.VOCAB, 32)
        buf = I.pack_d2h(c, x, d, adv, y32)
        assert buf.dtype == np.int32 and buf.shape == (I.d2h_words(c),)
        u = I.unpack_d2h(c, buf)
        assert np.array_equal(u["x_next"], x) and np.array_equal(u["d_next"], d) and np.array_equal(u["adv"], adv)
        assert np.array_equal(u["y"], I.unpack_rows(c, y32))
        assert np.array_equal(
            I.next_ids(c, buf), I.pack_ids(c, x, d)
        )  # the buffer prefix IS the next round's verify ids
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.unpack_d2h(I.Cfg(4, 7), np.zeros(67, np.int32))


def test_verify_block_and_draft_output_validators():
    c = I.Cfg(4, 7)
    tok = RNG.integers(0, I.VOCAB, (4, 8))
    sp = np.array([[100 + j for j in range(8)], [-1] * 8, [7 + j for j in range(8)], [-1] * 8])
    assert I.check_verify_block(c, tok, sp).tolist() == [True, False, True, False]
    bad = sp.copy()
    bad[0, 3] += 1
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.check_verify_block(c, tok, bad)
    bad = sp.copy()
    bad[1, 5] = 3
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.check_verify_block(c, tok, bad)
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.check_verify_block(c, tok[:, :2], sp[:, :2])
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        I.check_verify_block(c, tok + I.VOCAB, sp)
    d = RNG.integers(0, I.VOCAB, (4, 7))
    I.check_draft_output(c, d, [0, 3, 7, 7])
    for dd, nv in ((d[:, :6], [0] * 4), (d, [0, 1, 2, 8]), (d, [0, 1, 2, -1]), (d + I.VOCAB, [0] * 4), (d, [0] * 3)):
        with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
            I.check_draft_output(c, dd, nv)


def test_spec_plan_fields_golden():
    p = I.spec_plan_fields(I.compile_cfg(4, 7))
    assert (p["effective_k"], p["lanes_per_request"], p["accept_modes"], p["drafter_state"], p["k_by_rows"]) == (
        7,
        8,
        ("argmax_ids",),
        "internal",
        ((4, 7),),
    )
    assert p["extra_bytes_per_seq"] == 10_649_600 + 7 * 32 * 65536 * 30 and p["extra_bytes_per_token"] == 0
    p = I.spec_plan_fields(I.compile_cfg(8, 3))
    assert (p["effective_k"], p["lanes_per_request"], p["k_by_rows"]) == (3, 4, ((8, 3),))
