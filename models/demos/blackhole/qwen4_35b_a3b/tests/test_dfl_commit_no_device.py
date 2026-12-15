# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-B1 host checks (no device): ``ttnn/dfl/commit.py``, the I2 commit for W <= 8 rows per user.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml nice -n 19 taskset -c 12-15 python -m pytest --confcutdir=<tests dir> tests/test_dfl_commit_no_device.py

The oracle is the SEQUENTIAL ground truth (advance the lane ``adv`` single rows from the start of the round); the commit built from the round's products (conv roles, snapshots or pending records,
PLE rows) must equal it for every W in 2..8, every adv in 0..W (0 = idle lane), both state modes, many random rounds.  Negative controls show the checks can fail.
"""

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I

ALL_W = range(2, 9)


def _eq(got, want):
    assert all(np.array_equal(g, w) for g, w in zip(got["ring"], want["ring"])), (got["ring"], want["ring"])
    assert np.array_equal(got["S"], want["S"])
    assert np.array_equal(got["ple"], want["ple"])
    assert got["pos"] == want["pos"]


# ---- the commit == the sequential ground truth ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", C.MODES)
@pytest.mark.parametrize("W", ALL_W)
def test_commit_equals_sequential_every_adv(W, mode):
    rng = np.random.default_rng(1000 * W + (mode == C.PENDING))
    for _ in range(
        40
    ):  # random rounds, every adv 1..W each time, every PLE phase (pos mod 9 covers all residues over the run)
        rnd = C.make_round(rng, W)
        for pos in range(9):
            for adv in range(1, W + 1):
                _eq(C.commit_round(rnd, pos, adv, W, mode), C.sequential(rnd, pos, adv))


@pytest.mark.parametrize("mode", C.MODES)
@pytest.mark.parametrize("W", ALL_W)
def test_idle_lane_moves_no_state(W, mode):
    """Idle (adv 0): state, PLE and position untouched; the ring takes the plain shift (content garbage by contract, but the device does exactly this)."""
    rnd = C.make_round(np.random.default_rng(W), W)
    got = C.commit_round(rnd, 5, 0, W, mode)
    want = C.sequential(rnd, 5, 0)
    assert np.array_equal(got["S"], want["S"]) and np.array_equal(got["ple"], want["ple"]) and got["pos"] == 5
    assert all(np.array_equal(a, b) for a, b in zip(got["ring"], C.commit_round(rnd, 5, 1, W, mode)["ring"]))


def test_negative_controls():
    """Each wrong variant must differ from the ground truth somewhere (the oracle can fail)."""
    W, rng = 8, np.random.default_rng(7)
    bad = {"ring_off_by_one": 0, "state_snapshot_off_by_one": 0, "ple_commit_all_rows": 0}
    for _ in range(30):
        rnd = C.make_round(rng, W)
        for adv in range(1, W):  # adv == W has no neighbour on the right
            want = C.sequential(rnd, 3, adv)
            seq = [*rnd["hist"], *rnd["conv"]]
            wrong_ring = tuple(seq[adv - 1 + i] for i in range(3))  # shifted one role to the left
            bad["ring_off_by_one"] += not all(np.array_equal(a, b) for a, b in zip(wrong_ring, want["ring"]))
            Ss = [rnd["S0"]]
            for k, u, g in rnd["recs"]:
                Ss.append(g * Ss[-1] + np.outer(k, u))
            bad["state_snapshot_off_by_one"] += not np.array_equal(Ss[adv + 1], want["S"])
            ple = rnd["ple"].copy()
            for c in range(W):  # write every row, accepted or not
                ple[(3 + c) % 9] = rnd["ple_vals"][c]
            bad["ple_commit_all_rows"] += not np.array_equal(ple, want["ple"])
    assert all(v > 0 for v in bad.values()), bad


def test_replay_equals_snapshot():
    """V2: replaying the first adv pending records onto S_0 gives exactly the V1 snapshot S_adv."""
    rng = np.random.default_rng(11)
    for W in ALL_W:
        rnd = C.make_round(rng, W)
        Ss = [rnd["S0"]]
        for k, u, g in rnd["recs"]:
            Ss.append(g * Ss[-1] + np.outer(k, u))
        for adv in range(1, W + 1):
            assert np.array_equal(C.replay_records(rnd["S0"], rnd["recs"], adv), Ss[adv])


# ---- table words ------------------------------------------------------------------------------------------------------------------------
def test_table_is_w_independent_and_fits():
    assert C.table_words(30) == 152 and C.table_words(30) * 4 <= 2048
    assert 32 + (2 * 7 + 5) * 30 == 602 > 512  # the per-role address scheme at K = 7 that base + stride replaces
    assert C.LAYER_WORDS == 4 and (C.W_RING, C.W_SNAP, C.W_STATE) == (0, 1, 2)


def test_adv_words_live_idle_and_checks():
    cfg = I.compile_cfg(4, 7)
    w = C.adv_words(cfg, [1, 8, 5, 3], live=[True, True, False, True])
    assert w.dtype == np.uint32 and w.shape == (32,) and w.tolist()[:4] == [1, 8, 0, 3] and not w[4:].any()
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        C.adv_words(cfg, [0, 1, 1, 1])  # adv 0 on a LIVE lane
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        C.adv_words(cfg, [1, 9, 1, 1])
    with pytest.raises(I.AdvMismatch):  # allow-pytest.raises: run with --noconftest
        C.adv_words(cfg, [1, 2, 3, 4], dev_adv=[1, 2, 3, 5])
    C.adv_words(cfg, [1, 2, 3, 4], live=[1, 1, 1, 0], dev_adv=[1, 2, 3, 99])  # a dead lane's device value is ignored


def test_kernel_adv_clamps():
    assert [C.kernel_adv(w, 8) for w in (0, 1, 8, 9, 2**32 - 1)] == [0, 1, 8, 8, 8]


# ---- the plan ---------------------------------------------------------------------------------------------------------------------------
def test_plan_b4_w8_mixed_lanes():
    cfg = I.compile_cfg(4, 7)
    pos = np.array([100, 200, 0, 777])
    p = C.plan_commit(cfg, pos, [1, 8, 3, 6], live=[True, True, False, True])
    assert p.adv.tolist() == [1, 8, 0, 6] and p.words[:4].tolist() == [1, 8, 0, 6]
    assert p.ring_roles[0] == ("B", "C", "W1")  # adv 1: the plain shift
    assert p.ring_roles[1] == ("W6", "W7", "W8")  # adv 8 = W: seq[8], seq[9], seq[10] = the last three conv rows
    assert p.ring_roles[2] is None and p.ring_roles[3] == ("W4", "W5", "W6")  # adv 6: seq[6], seq[7], seq[8]
    assert p.state == [("snap", 1), ("live", 8), ("none", 0), ("snap", 6)]
    assert p.pos_next.tolist() == [101, 208, 0, 783]
    assert p.lane_pos_next == I.lane_positions(cfg, p.pos_next)
    for c in range(8):  # PLE: row c written iff adv >= c + 1; idle lane never
        want = [(pos[u] + c) % 9 if p.adv[u] >= c + 1 else -1 for u in range(4)]
        assert p.ple_slots[c].tolist() == want
        m = p.ple_masks[c]
        assert m.shape == (9, 1, 32, 1) and m.sum() == sum(x >= 0 for x in want) and not m[:, :, 4:, :].any()
    pend = C.plan_commit(cfg, pos, [1, 8, 3, 6], live=[True, True, False, True], mode=C.PENDING)
    assert pend.state == [("replay", 1), ("replay", 8), ("none", 0), ("replay", 6)] and pend.ring_roles == p.ring_roles


@pytest.mark.parametrize("B,K", I.SERVED)
def test_plan_every_adv_served_cfgs(B, K):
    cfg = I.compile_cfg(B, K)
    rng = np.random.default_rng(B * 10 + K)
    for _ in range(50):
        adv = rng.integers(1, cfg.W + 1, size=B)
        live = rng.random(B) < 0.7
        pos = rng.integers(0, 5000, size=B)
        p = C.plan_commit(cfg, pos, adv, live=live)
        assert (p.adv == np.where(live, adv, 0)).all()
        assert (p.pos_next == pos + p.adv).all()
        for u in range(B):
            if live[u]:
                assert p.ring_roles[u] == tuple(r[0] for r in I.ring_after(cfg.W, [adv[u]]))
            else:
                assert p.ring_roles[u] is None and p.state[u] == ("none", 0)


def test_snapshot_units_dense_and_unique():
    for B, K in I.SERVED:
        cfg = I.compile_cfg(B, K)
        seen = sorted(u for lane in range(B) for adv in range(1, cfg.W) for u in C.snapshot_units(cfg, lane, adv))
        assert seen == list(range(B * (cfg.W - 1) * I.GDN_HEADS_PER_CHIP))
    assert I.snapshot_bytes_per_chip(8, 4) == 440_401_920


# ---- cost model (the <= 0.03 ms per extra row objective) ---------------------------------------------------------------------------
def test_cost_model_per_row_and_totals():
    b = C.cost_bytes(4, 8)
    assert (
        b["ring_read"] == 1920 * 10 * 2048
        and b["ring_write"] == 1920 * 3 * 2048
        and b["state"] == 4 * 8 * 30 * 2 * 65536
    )
    assert C.cost_bytes(4, 8, C.PENDING)["state"] == 0
    for B, K in ((4, 3), (4, 4), (4, 5), (4, 7), (8, 3)):
        W = K + 1
        assert C.per_row_us(B, W) <= 30.0, (B, W)  # the objective: <= 0.03 ms per extra row
        assert C.per_row_us(B, W, C.PENDING) == pytest.approx(C.per_row_us(B, W))
    assert C.cost_us(4, 8) <= 600.0  # G-B1 pass line (0.6 ms), worst case: every lane copies state; a FLOOR at 400 GB/s
    assert C.cost_us(4, 8, C.PENDING) <= 150.0
    # mixed accept: only the lanes with adv < W copy state
    assert C.cost_us(4, 8, lanes_with_state_copy=2) < C.cost_us(4, 8)


# ---- PLE: write mask + tap plan over many rounds ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("W", ALL_W)
def test_ple_taps_read_the_true_dilated_context_over_many_rounds(W):
    """Users advance by random adv for 200 rounds: every committed row's three taps (ring slot or same-round stash) must read the token at p + c - 9 + 3 i; the 9-slot ring is only ever written by ``ple_commit``."""
    B = 4 if W <= 8 else 2
    cfg = I.Cfg(B, W - 1) if B * W <= 32 and ((B + 1) // 2) * W <= 16 else I.Cfg(2, W - 1)
    B = cfg.B
    rng = np.random.default_rng(W)
    val = lambda u, t: 100_000 * (u + 1) + t  # noqa: E731  the token value of user u at position t
    pos = rng.integers(9, 40, size=B)
    ring = np.zeros((B, 9), np.int64)
    for u in range(B):
        for t in range(pos[u] - 9, pos[u]):
            ring[u, t % 9] = val(u, t)
    for _ in range(200):
        adv = rng.integers(1, W + 1, size=B)
        plan = C.ple_tap_masks(cfg, pos)
        for c in range(W):
            for i, (kind, v) in enumerate(plan[c]):
                for u in range(B):
                    if c >= adv[u]:
                        continue  # a rejected row's taps are never consumed
                    t = pos[u] + c - 9 + 3 * i
                    got = ring[u, int(np.flatnonzero(v[:, 0, u, 0])[0])] if kind == "ring" else val(u, pos[u] + v)
                    assert got == val(u, t), (W, c, i, kind, u)
        slots = C.ple_commit(cfg, pos, adv)
        masks = C.ple_masks(cfg, pos, adv)
        for c in range(W):
            for u in range(B):
                assert (masks[c][:, 0, u, 0].sum() == 1) == (slots[c][u] >= 0) == (adv[u] >= c + 1)
                if slots[c][u] >= 0:
                    ring[u, slots[c][u]] = val(u, pos[u] + c)
        pos = pos + adv
