# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-D (D-713): W query rows per user in the QSA chain, host side (no device): the 4-slot ring hazard of the per-row index programs and the K2 (position-keyed snapshot) fix against the
W-sequential-single-row oracle, the numeric twin of the index pass (K1 vs K2, -0 / NaN), flag / cap geometry, the rpu 8 lane tables (causal visibility, positions, KV rows), pages
(straddle, strict unmapped page, ``extra_rows``), the one-upload lane-vector packing and the cost / depth model anchors.  Run: ``--noconftest``, TT_VISIBLE_DEVICES unset."""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv, qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_wide as qw
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

SENT, CTX = qs.SENT, 8320
ENVS = (qw.ENV_ROWS8, qw.ENV_K2, qsa_flag.ENV_ROWS34, "QWEN4_WIDE")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for e in ENVS:
        monkeypatch.delenv(e, raising=False)


@pytest.fixture
def wide(monkeypatch):
    monkeypatch.setenv(qw.ENV_ROWS8, "1")


def refused(fn, match=""):
    """``fn`` must raise a ValueError whose text contains ``match`` (the repo hook bans the pytest context manager for this; the ``expect_error`` fixture needs the root conftest, which ``--noconftest`` runs lack)."""
    try:
        fn()
    except ValueError as e:
        assert match in str(e), str(e)
        return str(e)
    raise AssertionError(f"not refused (wanted {match!r})")


# ------------------------------------------------------------------------------------------------------------------------ the hazard and the fix
def test_legacy_ring_is_safe_at_rpu_2_only():
    """K0 / K1 per-row programs share ONE 4-slot ring: rejected rows (j >= adv) overwrite slots holding true keys of the open block.  rpu 2 is safe; every W >= 3 corrupts a later block-completion row."""
    assert qw.hazard_cases(2, "legacy") == []
    for W in range(3, 9):
        bad = qw.hazard_cases(W, "legacy", rounds=40, seeds=20)
        assert bad, f"W={W}: the legacy index pass produced no violation (the hazard model is wrong)"


@pytest.mark.parametrize("W", range(1, 9))
def test_k2_equals_the_sequential_oracle(W):
    """K2: every accepted lane's view (complete-block compressed rows + open-block KV rows) equals W sequential single-row calls, for random accept lengths, at every position phase."""
    assert qw.hazard_cases(W, "k2", rounds=60, seeds=30) == []


def test_k2_needs_w_plus_1_distinct_groups():
    assert qw.race_free(8, 16) and qw.race_free(15, 16) and not qw.race_free(16, 16)
    assert not qw.race_free(8, 8)
    assert qw.hazard_cases(8, "k2") == []
    bad = [b for s in range(20) for b in qw.run_trace("k2", 8, 40, seed=s, groups=8)]
    assert bad, "8 groups alias the committed read with a lane write at W = 8"


def test_k2_writes_the_compressed_row_only_on_block_completion():
    for p in range(0, 12):
        assert qw.cache_write_lanes([p + j for j in range(8)]) == [j for j in range(8) if (p + j) % 4 == 3]


# ------------------------------------------------------------------------------------------------------------------------ numeric twin
def _raw(rng, W, specials):
    raw = rng.standard_normal((W, 128)).astype(np.float32)
    if specials:
        raw[0, :4] = -0.0
        raw[-1, 4:8] = -0.0
        raw[min(1, W - 1), 8:12] = np.nan
        raw[W // 2, 12:16] = np.inf
    return raw


@pytest.mark.parametrize("W", [2, 3, 5, 8])
@pytest.mark.parametrize("p", [0, 1, 2, 3, 13, 14, 15, 16, 4095])
@pytest.mark.parametrize("specials", [False, True])
def test_k2_index_pass_bit_equals_k1(W, p, specials):
    """The K2 lane (read group (p - 1) & 15, patch lanes 0..j, write group (p + j) & 15) = the K1 lane j (in-place ring after lanes 0..j - 1, then its own key), bit for bit (-0 -> +0, NaN / inf propagate)."""
    rng = np.random.default_rng(p * 8 + W)
    ring0 = _raw(rng, 4, specials)
    groups = np.zeros((16, 4, 128), np.float32)
    groups[(p - 1) % 16] = ring0
    raw, P = _raw(rng, W, specials), [p + j for j in range(W)]
    pool1, after = qw.index_pass_legacy(ring0, raw, P)
    pool2, snaps, gid = qw.index_pass_k2(groups, p, raw, P)
    assert np.array_equal(pool1.view(np.uint32), pool2.view(np.uint32))
    assert np.array_equal(after.view(np.uint32), snaps.view(np.uint32))
    assert gid.tolist() == [(p + j) % 16 for j in range(W)] and len(set(gid.tolist() + [(p - 1) % 16])) == W + 1


# ------------------------------------------------------------------------------------------------------------------------ flags / caps
def test_flag_off_is_unchanged():
    assert (
        qsa_flag.max_rows_per_user() == 2 and not qsa_flag.index_k2_on() and "ring_pos" not in qsa_flag.chain_options()
    )
    for rpu in (3, 5, 8):
        msg = refused(lambda: qsa_flag.check_rows_per_user(rpu, 2, 32))
        assert msg.startswith(f"rows_per_user 1|2 with at most 32 lanes, got {rpu} x 2"), msg


def test_rows34_cap_is_unchanged(monkeypatch):
    monkeypatch.setenv(qsa_flag.ENV_ROWS34, "1")
    assert qsa_flag.max_rows_per_user() == 4 and not qsa_flag.index_k2_on()
    qsa_flag.check_rows_per_user(4, 4, 32)
    refused(lambda: qsa_flag.check_rows_per_user(5, 2, 32))


def test_rows8_cap_and_k2_requirement(wide):
    assert qsa_flag.max_rows_per_user() == 8 and qsa_flag.index_k2_on() and qsa_flag.chain_options()["ring_pos"] is True
    for users, rpu in ((2, 8), (4, 4), (8, 2), (3, 5), (1, 8), (2, 7)):
        qsa_flag.check_rows_per_user(rpu, users, 32)
        qw.check_rows(rpu, users)
    for users, rpu in (
        (3, 8),
        (5, 4),
        (9, 2),
        (1, 9),
        (2, 0),
    ):  # > 16 lanes of a pair (B 4 / W 8, B 8 / W 4 fill it exactly) or out of range
        refused(lambda: qw.check_rows(rpu, users))


def test_rpu_over_4_needs_k2(monkeypatch):
    monkeypatch.setenv(qw.ENV_ROWS8, "1")
    monkeypatch.setenv(qw.ENV_K2, "0")
    assert qsa_flag.max_rows_per_user() == 8 and not qsa_flag.index_k2_on()
    qsa_flag.check_rows_per_user(4, 4, 32)
    refused(lambda: qsa_flag.check_rows_per_user(5, 3, 32), "needs the K2 index program")
    refused(lambda: qw.check_rows(8, 2), "needs the K2 index program")
    assert qw.ring_pos_required(5) and not qw.ring_pos_required(4)


def test_wide_env_implies_rows8(monkeypatch):
    monkeypatch.setenv("QWEN4_WIDE", "8")
    assert qw.rows_cap() == 8 and qw.k2_on() is False  # the width flag lifts the cap; K2 itself is ROWS8 / explicit


# ------------------------------------------------------------------------------------------------------------------------ rpu 8 lane tables
def _inputs(users, live, rpu, row0=0):
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX, 2112)
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    return s, qs.StepInputs(s, row0, cos, sin, live, rpu)


def _rows(h, name):
    return h[name][0].reshape(32, -1)


@pytest.mark.parametrize(
    "users,live,rpu", [(2, 2, 8), (1, 1, 8), (2, 1, 8), (4, 4, 4), (3, 3, 5), (2, 2, 7), (8, 8, 2)]
)
@pytest.mark.parametrize("row0", [0, 16])
def test_wide_lane_tables_causal_positions_dead(wide, users, live, rpu, row0):
    """Per-row causal visibility at W = rpu rows per user: lane (u, r) sits at position n + r, sees exactly the first (n + r + 1) // 4 compressed blocks + its own open-block tokens (never a later
    row's), writes its KV row at u * CTX + n + r; dead lanes attend the one all-zero row."""
    if row0 + users * rpu > 32:
        pytest.skip("pair does not fit")
    s, si = _inputs(users, live, rpu, row0)
    for n in (4096, 4097, 4098, 4099, 5, 6, 127, 128, 1021):  # every phase n % 4 and a 128-page edge inside the round
        h = si.host(n)
        keep, fill = _rows(h, "keep_bits").to(torch.int64), _rows(h, "fill").to(torch.int64)
        P = h["it_pos"][0].reshape(32).to(torch.int64)
        mt = h["mt_row"][0].reshape(32).to(torch.int64)
        neg = h["neg_mask"][0].reshape(32, -1).float()
        for u in range(live):
            lens = []
            for r in range(rpu):
                lane, p = row0 + rpu * u + r, n + r
                assert P[lane] == p and mt[lane] == u * CTX + p
                length, cb = p + 1, (p + 1) // 4
                body = 4 * min(cb, 512)
                tail = fill[lane][body : body + (length - 4 * cb)] - u * CTX
                assert (
                    tail == torch.arange(4 * cb, length)
                ).all()  # own open block: positions 4 cb .. p, nothing past p
                assert (keep[lane][:body] == SENT).all() and (keep[lane][body:] == 0).all()
                assert (neg[lane, :cb] == 0).all() and (neg[lane, cb:] < 0).all()
                lens.append(length)
            assert lens == sorted(lens) and lens[-1] - lens[0] == rpu - 1
        dead = [r for r in range(32) if not row0 <= r < row0 + live * rpu]
        assert all(fill[r, 0] == CTX - 1 and (keep[r] == 0).all() for r in dead)
        assert h["row_mask"][0].reshape(32).tolist() == [1.0 if r not in dead else 0.0 for r in range(32)]


@pytest.mark.parametrize("B,K", [(4, 7), (8, 3), (4, 3), (6, 4), (2, 7), (1, 7), (8, 1)])
def test_lane_row_layouts_agree(B, K):
    """``QsaShard.lane_row`` = ``iface.lane_row`` (16 pair + W i + j): always for the canonical 1x4-mesh row (the serving feed: every device runs the row0 = 0 chain), and for both pairs when the pair is
    full (B = 4 / W = 8 and B = 8 / W = 4 fill the 16 lanes exactly; the eager 2-pair layout puts pair 1 at ``users * rpu``).
    """
    cfg = I.Cfg(B, K)
    for pair in (0, 1):
        for i in range(cfg.h):
            for j in range(cfg.W):
                assert (
                    QsaShard.lane_row(cfg.h, cfg.W, pair, i, j, canonical=True)
                    == cfg.W * i + j
                    == I.lane_row(cfg, 0, i, j)
                )
                assert qw.lanes_of_user(cfg, pair, i)[j] == I.lane_row(cfg, pair, i, j)
                if cfg.h * cfg.W == 16:
                    assert QsaShard.lane_row(cfg.h, cfg.W, pair, i, j) == I.lane_row(cfg, pair, i, j)
    assert QsaShard.max_users(8) == 4 and QsaShard.max_users(4) == 8


# ------------------------------------------------------------------------------------------------------------------------ pages
@pytest.mark.parametrize("p", [0, 100, 121, 124, 126, 127, 128, 250, 254, 255, 1000])
def test_page_segments_cover_the_round(p):
    segs = qw.page_segments(p, 8)
    assert sum(n for _, n, _ in segs) == 8 and [j for j, _, _ in segs] == sorted({j for j, _, _ in segs})
    assert len(segs) == (2 if (p % 128) + 8 > 128 else 1)  # at most one straddle per round
    for j0, n, pg in segs:
        assert all((p + j) // 128 == pg for j in range(j0, j0 + n))


def test_extra_rows_and_straddle_with_the_real_pool():
    """PagedKV.reserve(n_tokens) keeps ``extra`` rows more: the 2 of the MTP k = 1 round are too few for an 8-row round at the last position (a straddle into an unreserved page raises at feed time)."""
    assert qw.extra_rows(2) == paged_kv.EXTRA == 2 and qw.extra_rows(3) == 3 and qw.extra_rows(8) == 8
    n = 250  # prompt + decode budget; the last round runs at position n - 1 = 249 and writes 249 .. 249 + 7 = 256 (page 2)
    for extra, ok in ((paged_kv.EXTRA, False), (qw.extra_rows(8), True)):
        pk = paged_kv.PagedKV(2, 2, 1024, extra=extra)
        pk.reserve(0, n)
        rm = pk.rowmaps[0]
        pos = np.arange(n - 1, n - 1 + 8)
        if ok:
            rows = rm.rows(0, pos)
            pg = pk.pools[0].table[0]
            assert (rows == pg[pos // 128].astype(np.int64) * 128 + pos % 128).all()
            assert qw.page_coverage_violation(pk.pools[0].mapped[:2], [n - 1, 0], 8, live=[True, False]) is None
        else:
            refused(lambda: rm.rows(0, pos), "unmapped page")
            assert "need 3 pages, 2 mapped" in qw.page_coverage_violation(
                pk.pools[0].mapped[:2], [n - 1, 0], 8, live=[True, False]
            )
    assert paged_kv.PagedKV(2, 2, 1024).extra == paged_kv.EXTRA  # default unchanged


def test_straddling_round_rows_are_per_lane_independent():
    """Each lane's KV row is its own ``rows(pos)``: a round straddling a page edge writes lanes 0..j0 into one page and the rest into the next with no lane-group assumption."""
    pk = paged_kv.PagedKV(2, 2, 1024, extra=8)
    pk.reserve(1, 300)
    rm = pk.rowmaps[0]
    pos = np.arange(124, 132)
    rows = rm.rows(1, pos)
    assert (
        (np.diff(rows[:4]) == 1).all() and (np.diff(rows[4:]) == 1).all() and rows[4] // 128 == pk.pools[0].table[1][1]
    )
    assert [(j, n) for j, n, _ in qw.page_segments(124, 8)] == [(0, 4), (4, 4)]


# ------------------------------------------------------------------------------------------------------------------------ one upload
def test_pack_lane_vectors_roundtrip():
    rng = np.random.default_rng(0)
    vecs = {k: rng.integers(0, 2**31, 32).astype(np.uint32) for k in qw.PACK_NAMES}
    buf = qw.pack_lane_vectors(vecs)
    assert buf.shape == (8, 32) and buf.dtype == np.uint32 and not buf[4:].any()
    back = qw.unpack_lane_vectors(buf)
    assert all(np.array_equal(back[k], vecs[k]) for k in qw.PACK_NAMES)
    refused(lambda: qw.pack_lane_vectors({**vecs, "it_pos": np.zeros(31)}))
    refused(lambda: qw.unpack_lane_vectors(np.zeros((4, 32))))


def test_host_vectors_do_not_grow_with_w(wide):
    """The per-round lane tensors are [32, ...] lane-row tensors whatever W is: the host feed (and the H2D count) is W-independent."""
    shapes = {}
    for rpu in (2, 4, 8):  # the same 2 users per pair
        _, si = _inputs(2, 2, rpu)
        shapes[rpu] = {k: tuple(v[0].shape) for k, v in si.host(100).items()}
    assert shapes[8] == shapes[4] == shapes[2]


# ------------------------------------------------------------------------------------------------------------------------ cost / depth model anchors
def test_cost_model_anchors():
    assert (
        qw.layer_us(2, "k0") == qw.CHAIN_US[4]
        and qw.chain_us(8) == qw.CHAIN_US[8]
        and qw.chain_us(16) == qw.CHAIN_US[16]
    )
    got = {m: {W: round(qw.per_row_ms(W, m), 3) for W in (4, 5, 6, 8)} for m in ("k0", "k1", "k2")}
    assert got["k0"][8] == 0.188 and got["k1"][8] == 0.111 and got["k2"][8] == 0.066
    assert got["k2"][4] == 0.034 and got["k2"][5] == 0.050 and got["k1"][4] == 0.079 and got["k0"][4] == 0.156
    for W in (4, 5, 6, 8):  # the target: K2 <= 0.10 ms per extra row at 8K, K1 / K0 above it at W = 8
        assert got["k2"][W] <= 0.10
    assert got["k1"][8] > 0.10 and got["k0"][8] > 0.10
    assert all(qw.per_row_ms(W, "k2") < qw.per_row_ms(W, "k1") < qw.per_row_ms(W, "k0") for W in (4, 5, 6, 8))


def test_depth_model_anchors():
    mix = 1028.0  # K tokens of context summed on the busiest chip (1M mix)
    assert (
        round(qw.depth_ms(2, mix), 2) == 4.93
        and round(qw.depth_ms(8, mix), 2) == 19.74
        and round(qw.depth_ms(8, mix, True), 2) == 9.66
    )
    assert (
        round(qw.depth_m(8), 2) == 4.0
        and round(qw.depth_m(8, True), 2) == 1.96
        and round(qw.depth_m(4), 2) == 2.0
        and round(qw.depth_m(4, True), 2) == 1.12
    )
    assert round(qw.depth_row_slope_ms(mix), 2) == 2.47 and round(qw.depth_row_slope_ms(mix, True), 2) == 1.03
    assert round(qw.depth_row_slope_ms(230.0), 2) == 0.55 and round(qw.depth_row_slope_ms(230.0, True), 2) == 0.23


# ------------------------------------------------------------------------------------------------------------------------ the G-D1 readout (host)
def test_gd1_readout_grades_pass_iterate_stop():
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import gd1_readout as g

    cells = {f"k2_r{W}": qw.layer_us(W, "k2") for W in (2, 4, 5, 6, 8)}
    v = g.verdict(cells)
    assert (v["chain"], v["c"]) == ("PASS", "PASS") and [round(r[3], 3) for r in v["rows"]] == [
        0.034,
        0.05,
        0.058,
        0.066,
    ]
    base = cells["k2_r2"]
    assert g.verdict(dict(cells, k2_r8=base + 72.0))["c"] == "ITERATE"  # c = 0.12 ms / row
    assert g.verdict(dict(cells, k2_r8=base + 120.0))["c"] == "STOP"  # c = 0.20
    assert (
        g.verdict(dict(cells, k2_r8=351.0))["chain"] == "ITERATE"
        and g.verdict(dict(cells, k2_r8=404.0))["chain"] == "STOP"
    )
    assert g.verdict({"k2_r8": 300.0})["c"] == "MISSING" and g.verdict(dict(cells, k0_r2=base + 13.2))[
        "k2_saving_us"
    ] == pytest.approx(13.2)
