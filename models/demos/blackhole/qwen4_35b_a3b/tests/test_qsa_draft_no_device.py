# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa D-69 fix S (draft passes 2 .. k on scratch KV rows, no index state; flag ``QWEN4_QSA_DRAFT_SCRATCH``): host tables, guards, QsaShard pass API, flag-off identity (no device).
Run with ``--noconftest`` and TT_VISIBLE_DEVICES unset."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

SENT, CTX = qs.SENT, 8320


@pytest.fixture(autouse=True)
def rows34(monkeypatch):
    monkeypatch.setenv(qsa_flag.ENV_ROWS34, "1")
    monkeypatch.setenv(qsa_flag.ENV_K2, "1")  # rpu 3 / 4 refuses at build without the K2 index program (K-D F1)
    monkeypatch.delenv(qsa_flag.ENV_DRAFT, raising=False)


def _inputs(users, live, rpu, row0=0):
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX, 2112)
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    return s, qs.StepInputs(s, row0, cos, sin, live, rpu), cos, sin


def _rows(h, name):
    return h[name][0].reshape(32, -1).to(torch.int64) if name != "neg_mask" else h[name][0].reshape(32, -1).float()


def _vec(h, name):
    return h[name][0].reshape(32).to(torch.int64)


@pytest.mark.parametrize("rpu,users,live,row0", [(3, 5, 4, 0), (4, 4, 3, 0), (3, 5, 5, 15), (4, 4, 4, 16)])
@pytest.mark.parametrize("d", [1, 2])
def test_draft_tables(rpu, users, live, row0, d):
    if d * rpu > qs.SCRATCH_ROWS:
        pytest.skip("pass beyond the scratch rows")
    s, si, cos, sin = _inputs(users, live, rpu, row0)
    nlive = live * rpu
    # positions: block edges (p % 4 = 0..3), a row inside the top-k cap (cb > 512), different per lane
    lane_pos = [100 + 7 * k + (3000 if k % 5 == 4 else 0) for k in range(nlive)]
    h = si.host_lanes_draft(lane_pos, d)
    keep, fill, it, mt = _rows(h, "keep_bits"), _rows(h, "fill"), _vec(h, "it_pos"), _vec(h, "mt_row")
    neg = h["neg_mask"][0].reshape(32, -1).float()
    seen = set()
    for k in range(nlive):
        r, u, j, p = row0 + k, k // rpu, k % rpu, lane_pos[k]
        assert torch.equal(h["cos"][0].reshape(32, -1)[r], cos[p + d]), "RoPE rows at p + d"
        assert it[r] == p, "length mask / index position = the TRUE position, not p + d"
        row = u * CTX + qs.scratch_row(s, rpu, d, j)
        assert mt[r] == row and row not in seen and row > u * CTX + p + d + 8
        seen.add(row)
        cb = (p + 1) // 4
        done = 4 * min(cb, 512)
        assert (keep[r, :done] == SENT).all() and (keep[r, done:] == 0).all()
        assert (fill[r, :done] == 0).all()
        tail = fill[r, done : done + (p + 1 - 4 * cb) + d].tolist()
        want = [u * CTX + t for t in range(4 * cb, p + 1)] + [
            u * CTX + qs.scratch_row(s, rpu, dd, j) for dd in range(1, d + 1)
        ]
        assert tail == want and tail[-1] == row, "true tail tokens, then this row's scratch entries, own last"
        assert (fill[r, done + len(tail) :] == SENT).all()
        victims = {u * CTX + p + dd for dd in range(1, d + 1)}  # pass-1 entries of the later rows: never selected
        assert not victims & set(fill[r].tolist())
        assert (neg[r, :cb] == 0).all() and (neg[r, cb:] == qs.NEG).all()
    dead = [r for r in range(32) if not row0 <= r < row0 + nlive]
    assert (neg[dead] == qs.NEG).all() and (fill[dead, 0] == CTX - 1).all() and (keep[dead] == 0).all()
    # the broken variant (mutation sanity): the index position moves to p + d, everything else is unchanged
    hb = si.host_lanes_draft(lane_pos, d, broken_index_state=True)
    itb = _vec(hb, "it_pos")
    assert all(itb[row0 + k] == lane_pos[k] + d for k in range(nlive))
    assert all(torch.equal(h[n][0], hb[n][0]) for n in h if n != "it_pos")


def test_draft_guards():
    s, si, _, _ = _inputs(4, 4, 4)
    ok = [100] * 16
    si.host_lanes_draft(ok, 2)
    for args in (
        (ok, 0),  # pass index starts at 1
        (ok, 3),  # 3 x 4 rows > 8 scratch rows
        ([CTX - 2 - qs.SCRATCH_ROWS] * 16, 1),  # position + d inside the scratch region
    ):
        try:
            si.host_lanes_draft(*args)
        except ValueError:
            continue
        raise AssertionError(args[1])
    si.host_lanes_draft([CTX - 3 - qs.SCRATCH_ROWS] * 16, 1)  # the last allowed true position + 1
    s3, si3, _, _ = _inputs(4, 4, 3)
    assert qs.scratch_row(s3, 3, 1, 2) == CTX - 4
    si3.host_lanes_draft([100] * 12, 2)  # 2 x 3 rows <= 8 is fine


def _shard(rpu=3, users=5, live=4):
    s, si, cos, sin = _inputs(users, live, rpu)
    fed = []
    chain = SimpleNamespace(
        inp={}, draft=0, idx_tail=True, set_inputs=lambda h: fed.append((chain.inp, chain.draft, h))
    )
    q = object.__new__(QsaShard)
    q.__dict__.update(shape=s, row0=0, live=live, rpu=rpu, global_row0=0, perm_in=None, chain=chain)
    return q, chain, fed, cos, sin


def test_pass_api_flag_off_is_the_naive_body():
    q, chain, fed, cos, sin = _shard()
    q.enable_passes(2)
    lp = list(range(100, 112))
    q.set_lane_pos_pass(2, lp, cos, sin)
    inp, draft, h = fed[0]
    ref = qs.StepInputs(q.shape, 0, cos, sin, 4, 3).host_lanes([x + 2 for x in lp])
    assert inp is q.pass_inp[1] and draft == 0 and chain.inp == {} and chain.draft == 0
    assert h.keys() == ref.keys() and all(torch.equal(h[n][0], ref[n][0]) for n in h)
    q.mixer_lanes = lambda block: (chain.inp is q.pass_inp[0], chain.draft)
    assert q.mixer_lanes_pass(1, None) == (True, 0)
    q.enable_passes(3)  # flag off: no scratch limit


def test_pass_api_flag_on(monkeypatch):
    monkeypatch.setenv(qsa_flag.ENV_DRAFT, "1")
    q, chain, fed, cos, sin = _shard()
    q.enable_passes(2)
    lp = list(range(100, 112))
    q.set_lane_pos_pass(1, lp, cos, sin)
    inp, draft, h = fed[0]
    ref = qs.StepInputs(q.shape, 0, cos, sin, 4, 3).host_lanes_draft(lp, 1)
    assert inp is q.pass_inp[0] and draft == 1
    assert h.keys() == ref.keys() and all(torch.equal(h[n][0], ref[n][0]) for n in h)
    q.mixer_lanes = lambda block: (chain.inp is q.pass_inp[1], chain.draft)
    assert q.mixer_lanes_pass(2, None) == (True, 2) and chain.draft == 0 and chain.inp == {}
    for n, rpu, tile in (
        (3, 3, True),
        (1, 1, True),
        (1, 3, False),
    ):  # 9 scratch rows > 8 / rows_per_user 1 / not the idx_tail chain
        q2, c2, _, _, _ = _shard(rpu=rpu if rpu > 1 else 1, users=4, live=4)
        q2.chain.idx_tail = tile
        try:
            q2.enable_passes(n)
        except ValueError:
            continue
        raise AssertionError((n, rpu, tile))
    q.perm_in = object()
    try:
        q.set_lane_pos_pass(1, lp, cos, sin)
    except NotImplementedError:
        return
    raise AssertionError("canonical-rows path is not wired")
