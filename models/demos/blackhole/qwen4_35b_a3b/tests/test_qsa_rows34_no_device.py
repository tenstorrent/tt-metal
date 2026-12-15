# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa D-69 (MTP k = 2 / 3: ``rows_per_user`` 3 / 4, flag ``QWEN4_QSA_ROWS34``): host-side lane tables, set_lane_pos geometry, K-split composition, flag-off identity (no device).
Run with ``--noconftest`` and TT_VISIBLE_DEVICES unset."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

SENT, CTX = qs.SENT, 8320


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(qsa_flag.ENV_ROWS34, "1")
    monkeypatch.setenv(qsa_flag.ENV_K2, "1")  # rpu 3 / 4 refuses at build without the K2 index program (K-D F1)


def _inputs(users, live, rpu, row0=0):
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX, 2112)
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    return s, qs.StepInputs(s, row0, cos, sin, live, rpu), cos, sin


def _rows(h, name):
    return h[name][0].reshape(32, -1)


def test_flag_off_rejects_rows_3_4_and_keeps_the_message(monkeypatch):
    monkeypatch.delenv(qsa_flag.ENV_ROWS34, raising=False)
    assert qsa_flag.max_rows_per_user() == 2
    s, _, cos, sin = _inputs(4, 4, 2)
    for rpu in (3, 4, 0):
        for f in (
            lambda: qs.StepInputs(s, 0, cos, sin, 4, rpu),
            lambda: qs.QsaChipStock(None, None, s, 0, rows_per_user=rpu, fused=True, idx_tail=True),
        ):
            try:
                f()
            except ValueError as e:
                assert str(e).startswith(f"rows_per_user 1|2 with at most 32 lanes, got {rpu} x 4"), str(e)
                continue
            raise AssertionError("flag off must reject rows_per_user %d" % rpu)
    qs.StepInputs(s, 0, cos, sin, 4, 2)  # 1 and 2 stay accepted
    assert QsaShard.max_users(2) == 16 and QsaShard.max_users(1) == 32


def test_flag_on_limits(on):
    assert qsa_flag.max_rows_per_user() == 4
    s, _, cos, sin = _inputs(9, 9, 3)  # 27 lanes: fine for StepInputs
    qs.StepInputs(s, 0, cos, sin, 9, 3)
    for users, rpu in ((11, 3), (9, 4), (4, 5), (4, 0)):  # > 32 lanes / unsupported rows
        try:
            qs.StepInputs(qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX), 0, cos, sin, 1, rpu)
        except ValueError:
            continue
        raise AssertionError((users, rpu))
    assert [QsaShard.max_users(r) for r in (2, 3, 4)] == [16, 10, 8]  # B <= 16 / 10 / 8 (k = 1 / 2 / 3)
    try:  # pair 1's lanes would leave the 32-row tile
        QsaShard(None, None, None, 2, users=9, rows_per_user=3)
    except ValueError as e:
        assert "outside the 32-row tile" in str(e)
    else:
        raise AssertionError("pair 1 of 9 x 3 lanes must be rejected")


@pytest.mark.parametrize("users,live,rpu", [(5, 5, 3), (5, 2, 3), (4, 4, 4), (4, 3, 4), (2, 2, 4), (1, 1, 4)])
@pytest.mark.parametrize("row0", [0, 15, 16])
def test_rows34_lane_tables_causal_regions_dead(on, users, live, rpu, row0):
    if row0 + users * rpu > 32:
        pytest.skip("pair does not fit")
    s, si, cos, _ = _inputs(users, live, rpu, row0)
    for n in (4096, 4097, 4098, 4099, 5, 6):  # every phase n % 4: the rpu rows of a user cross 0 / 1 / 2 block edges
        h = si.host(n)
        assert all(
            torch.equal(h[k][0].float(), v[0].float())
            for k, v in si.host_lanes([n + k % rpu for k in range(live * rpu)]).items()
        )
        keep, fill = _rows(h, "keep_bits").to(torch.int64), _rows(h, "fill").to(torch.int64)
        P = h["it_pos"][0].reshape(32).to(torch.int64)
        mt = h["mt_row"][0].reshape(32).to(torch.int64)
        neg = h["neg_mask"][0].reshape(32, -1).float()
        for u in range(live):
            tails = []
            for r in range(rpu):
                lane, p = row0 + rpu * u + r, n + r
                assert P[lane] == p and mt[lane] == u * CTX + p  # own KV row in the user's shared region
                length, cb = p + 1, (p + 1) // 4
                body = 4 * min(cb, 512)
                tail = fill[lane][body : body + (length - 4 * cb)] - u * CTX
                assert (tail == torch.arange(4 * cb, length)).all() and (tail.max() if tail.numel() else -1) <= p
                assert (keep[lane][:body] == SENT).all() and (keep[lane][body:] == 0).all()
                assert (neg[lane, :cb] == 0).all() and (neg[lane, cb:] < 0).all()  # column mask ends at ITS block count
                tails.append(length)
            assert tails == sorted(tails) and tails[-1] - tails[0] == rpu - 1  # row r never selects past n + r
        dead = [r for r in range(32) if not row0 <= r < row0 + live * rpu]
        assert all(
            fill[r, 0] == CTX - 1 and (keep[r] == 0).all() for r in dead
        )  # dead lanes attend the one all-zero KV row: exactly 0
        assert h["row_mask"][0].reshape(32).tolist() == [1.0 if r not in dead else 0.0 for r in range(32)]


def test_rows34_block_offsets_and_validation(on):
    for users, rpu in ((5, 3), (4, 4)):
        s, si, _, _ = _inputs(users, users, rpu)
        offs = qs.block_offsets_host(s, 0, rpu)
        for u in range(users):
            for r in range(rpu):
                assert torch.equal(offs[rpu * u + r], offs[rpu * u]) and offs[rpu * u, 0] == u * CTX
        assert (offs[users * rpu :] == 0).all()
        assert [QsaShard.lane_row(users, rpu, 1, u, r) for u, r in ((0, 0), (1, 2))] == [
            users * rpu,
            users * rpu + rpu + 2,
        ]
        assert QsaShard.lane_row(users, rpu, 1, 1, 2, canonical=True) == rpu + 2
        for bad in ([5] * (users * rpu - 1), [CTX - 1] * (users * rpu)):
            try:
                si.host_lanes(bad)
            except ValueError:
                continue
            raise AssertionError(bad)


@pytest.mark.parametrize("users,rpu,pair", [(5, 3, 0), (5, 3, 1), (4, 4, 1)])
def test_set_lane_pos_geometry(on, users, rpu, pair):
    """``QsaShard.set_lane_pos``: k + 1 positions per live user at ``lane_row`` of the FULL tile list, per pair (eager chip path and the per-device canonical path)."""
    live = users
    s, _, cos, sin = _inputs(users, live, rpu)
    pos = [1000 + 37 * u for u in range(users)]
    full = [0] * 32
    for p in (0, 1):
        for u in range(users):
            for r in range(rpu):
                full[QsaShard.lane_row(users, rpu, p, u, r)] = pos[u] + 100 * p + r
    got = []
    block = users * rpu
    fake = SimpleNamespace(
        live=live, rpu=rpu, global_row0=block * pair, row0=block * pair, block=block, shape=s, perm_in=None,
        chain=SimpleNamespace(set_inputs=lambda h: got.append(h)), _lane_tables=lambda si, cos: si.host_lanes, paged=None,
    )  # fmt: skip
    fake._no_paged = lambda what: QsaShard._no_paged(fake, what)  # the single-feed path refuses a paged chain
    fake._pair_si = lambda p, c, s_: QsaShard._pair_si(
        fake, p, c, s_
    )  # each pair's StepInputs (its own row map when paged)
    fake._lane_hosts = lambda lp, c, s_, pairs: QsaShard._lane_hosts(
        fake, lp, c, s_, pairs
    )  # the canonical path builds its per-device tables through it (FEED_THREAD split)
    QsaShard.set_lane_pos(fake, full, cos, sin)
    P = got[0]["it_pos"][0].reshape(32).tolist()
    for u in range(users):
        for r in range(rpu):
            assert P[block * pair + rpu * u + r] == pos[u] + 100 * pair + r
    # canonical rows (1x4 mesh): device d gets the lane tables of ITS pair on the row0 = 0 chain
    fake.row0, fake.perm_in, fed = 0, object(), []
    fake._feed_devices = lambda hosts, pd: fed.extend(hosts)
    QsaShard.set_lane_pos(fake, full, cos, sin, pd=object(), pairs=[0, 1, 0, 1])
    for d, p in enumerate([0, 1, 0, 1]):
        Pd = fed[d]["it_pos"][0].reshape(32).tolist()
        assert Pd[: users * rpu] == [pos[u] + 100 * p + r for u in range(users) for r in range(rpu)]


@pytest.mark.parametrize("users,rpu", [(1, 4), (2, 4), (4, 4), (1, 3), (5, 3), (3, 3)])
def test_ksplit_composes_with_rows34(on, users, rpu):
    """K is keyed by the lane count (users x rpu): the K-split tables of rpu rows per user partition each lane's K = 1 selection exactly, the empty virtual rows get the F-1 dummy key."""
    nl = users * rpu
    k = ksp.pick_k(nl)
    assert (k, nl <= 32, nl * max(k, 1) <= 64) == ((8 if nl in (4, 8) else 1), True, True)
    if k == 1:
        return
    ks = ksp.KSplit(k, nl)
    s, si, _, _ = _inputs(users, users, rpu)
    for n in (3, 700, 2100, 8000):
        h = si.host(n)
        keep, fill = (_rows(h, x).to(torch.int64) for x in ("keep_bits", "fill"))
        kv, fv = ksp.split_tables(keep, fill, 0, ks, CTX)
        assert ks.rows <= 64 and fv.shape == (ks.rows, ks.cols)
        for lane in range(nl):
            ref = sorted(
                fill[lane][fill[lane] != SENT].tolist()
            )  # K = 1 non-sentinel entries of the lane (body is SENT-keep: ids fill later)
            rows = ksp.strip_dummy(fv[lane * k : (lane + 1) * k], CTX)
            got = sorted(rows[rows != SENT].tolist())
            assert got == ref, (n, lane)  # the splits partition the lane's fill entries, nothing lost / duplicated
        assert ((fv != SENT).sum(dim=1) >= 1).all()  # no all-sentinel virtual row (F-1)


def test_chain_users_with_rows34():
    cu = QsaShard.chain_users
    assert cu(0, 5, None, 2, False) == 5 and cu(0, 4, None, 2, False) == 4  # flag off: the full pool
    assert cu(0, 5, None, 2, True) == 2 and cu(1, 4, None, 2, True) == 2  # live pool: 2 users x rpu lanes
    assert cu(0, 4, None, 4, True) == 4 and cu(0, 5, None, None, True) == 5  # every lane live: unchanged
    assert (
        QsaShard.lane_row(4, 4, 1, 0, 0) == 16 and QsaShard.lane_row(8, 2, 1, 3, 1) == 23
    )  # rpu 2 = the WP3 layout 16 p + 2 u + r
