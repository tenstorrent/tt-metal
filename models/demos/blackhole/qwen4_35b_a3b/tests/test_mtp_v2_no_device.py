# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2b host checks (no device): the per-lane bookkeeping of the V2 round (ttnn/mtp_v2.py): lane permutations / positions of the QSA lanes chain, the GDN conv-ring roles
and their where-commit, the PLE stacked-ring one-hot taps / writes.  Each model replays random per-user accept sequences (users diverge) and compares every window a step reads with
plain stepping of that user; the negative controls break one per-lane index and must fail.

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest tests/test_mtp_v2_no_device.py
"""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import (
    PleLaneRing,
    lane_perm_matrix,
    lane_positions,
    lane_row,
    users_of_pair,
)


@pytest.mark.parametrize("B,h", [(4, 2), (4, 4), (8, 4), (8, 8), (16, 8), (2, 1)])
def test_lane_perm(B, h):
    x = torch.randn(32, 5)
    seen = set()
    for pair in (0, 1):
        P = lane_perm_matrix(B, h, pair)
        assert set(P.unique().tolist()) <= {0.0, 1.0}
        us = users_of_pair(pair, B, h)
        y = P @ x
        for k, u in enumerate(us):
            assert torch.equal(y[lane_row(pair, k, 0)], x[u]) and torch.equal(y[lane_row(pair, k, 1)], x[B + u])
            seen.add(u)
        live_rows = {lane_row(pair, k, r) for k in range(len(us)) for r in range(2)}
        assert all(not y[r].any() for r in range(32) if r not in live_rows)  # dead lanes exactly 0
        back = P.t() @ y  # the chain output goes back through P^T: compact rows of OTHER users are exactly 0
        for u in range(B):
            for r in (0, 1):
                want = x[u + r * B] if u in us else torch.zeros(5)
                assert torch.equal(back[u + r * B], want)
    assert seen == set(range(B)) or h * 2 < B  # the two pairs cover every user when balanced


def test_lane_positions():
    pos = [5, 9, 6, 100]
    lp = lane_positions(pos, 4, 2)
    assert lp[0:4] == [5, 6, 9, 10] and lp[16:20] == [6, 7, 100, 101]
    assert all(v == 0 for i, v in enumerate(lp) if not (i < 4 or 16 <= i < 20))


# ---- GDN roles ----------------------------------------------------------------------------------------------------------------------------------
def gdn_commit(roles, m2):
    """``GdnShard.commit`` on per-lane lists: roles = dict A B C W1 W2 (one row id per lane), m2 = advanced-2 flags."""
    a, b, c, w1, w2 = (roles[k] for k in ("A", "B", "C", "W1", "W2"))
    where = lambda m, t, f: [tt if mm else ff for mm, tt, ff in zip(m, t, f)]  # noqa: E731
    roles["A"] = where(m2, c, b)
    roles["B"] = where(m2, w1, c)  # reads the old C (written last)
    roles["C"] = where(m2, w2, w1)


def run_gdn(seed, lanes=6, rounds=40, break_commit=False):
    rng = np.random.default_rng(seed)
    pos = [0] * lanes
    row = lambda u, t: (u, t)  # the conv input row of user u at position t  # noqa: E731
    zero = lambda: None  # noqa: E731
    roles = {k: [zero()] * lanes for k in ("A", "B", "C", "W1", "W2")}
    for _ in range(rounds):
        m2 = rng.random(lanes) < 0.6
        # step 1 (x rows) reads (A, B, C), writes W1 ; step 2 (d rows) reads (B, C, W1), writes W2
        for u in range(lanes):
            plain1 = [row(u, t) if t >= 0 else None for t in (pos[u] - 3, pos[u] - 2, pos[u] - 1)]
            assert [roles["A"][u], roles["B"][u], roles["C"][u]] == plain1
            roles["W1"][u] = row(u, pos[u])
            plain2 = [row(u, t) if t >= 0 else None for t in (pos[u] - 2, pos[u] - 1, pos[u])]
            assert [roles["B"][u], roles["C"][u], roles["W1"][u]] == plain2
            roles["W2"][u] = row(u, pos[u] + 1)
        gdn_commit(roles, list(~m2) if break_commit else list(m2))
        pos = [p + 1 + int(a) for p, a in zip(pos, m2)]


@pytest.mark.parametrize("seed", range(4))
def test_gdn_roles(seed):
    run_gdn(seed)


def test_gdn_roles_negative_control():
    with pytest.raises(AssertionError):  # allow-pytest.raises: --noconftest
        run_gdn(0, break_commit=True)


# ---- PLE stacked ring ---------------------------------------------------------------------------------------------------------------------------
def run_ple(seed, lanes=5, rounds=60, slot_offset=0):
    rng = np.random.default_rng(seed)
    ring = [[None] * lanes for _ in range(9)]  # ring[slot][lane] = (user, position) of the row held
    onehot = lambda slots: PleLaneRing._onehot(None, slots)  # noqa: E731
    pos = [int(p) for p in rng.integers(0, 30, lanes)]  # users start at different positions: pre-fill their history
    for u in range(lanes):
        for t in range(max(0, pos[u] - 9), pos[u]):
            ring[t % 9][u] = (u, t)
    for _ in range(rounds):
        acc = rng.random(lanes) < 0.7
        for c in range(2):
            for j in range(3):
                m = onehot([p + c + 3 * j + slot_offset for p in pos])[:, 0, :lanes, 0]  # [9, lanes]
                for u in range(lanes):
                    got = ring[int(m[:, u].argmax())][u]
                    t = pos[u] + c - 9 + 3 * j
                    assert got == ((u, t) if t >= 0 else None), (c, j, u, got, t)
        w0, w1 = onehot(pos)[:, 0, :, 0], onehot([p + 1 if a else None for p, a in zip(pos, acc)])[:, 0, :, 0]
        for u in range(lanes):
            ring[int(w0[:, u].argmax())][u] = (u, pos[u])
            if acc[u]:
                ring[int(w1[:, u].argmax())][u] = (u, pos[u] + 1)
            else:
                assert not w1[:, u].any()  # a rejected lane writes nothing
        pos = [p + 1 + int(a) for p, a in zip(pos, acc)]


@pytest.mark.parametrize("seed", range(4))
def test_ple_ring(seed):
    run_ple(seed)


def test_ple_ring_negative_control():  # a wrong per-lane slot must be caught
    with pytest.raises(AssertionError):  # allow-pytest.raises: --noconftest
        run_ple(0, slot_offset=1)


# ---- the host loop (prefill pairs / odd tail, per-user accept, x / d / position bookkeeping) on a toy language model --------------------------------------------------
from types import SimpleNamespace  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import RoundOut  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model  # noqa: E402

V = 1000


def toy(hist):  # next token of a history (depends on its length: a wrong per-user position changes it)
    return (7 * hist[-1] + 3 * hist[-2] + len(hist)) % V if len(hist) > 1 else (7 * hist[-1] + 1) % V


class FakeV2(MtpV2Model):
    """MtpV2Model with the device replaced by the toy model: committed history per user, rounds computed from it."""

    def __init__(self, B):
        self.B, self.h, self.chip, self.uses_ple, self.draft_noise = B, B // 2, 0, False, 0
        self.opts = SimpleNamespace(use_trace=False, context=100000, live=B)
        self.override_seen = []

    def reset_state(self):
        self.hist = [[] for _ in range(self.B)]

    def round(self, x, d, pos):
        B = self.B
        assert [len(h) for h in self.hist] == [int(p) for p in pos], "round position != committed length"
        y0, y1, d0, d1 = [], [], [], []
        for u in range(B):
            h = self.hist[u] + [int(x[u])]
            a = toy(h)
            b = toy(h + [int(d[u])])
            y0.append(a)
            y1.append(b)
            d0.append(a if (u + len(h)) % 3 else (a + 1) % V)  # a draft that is right 2 / 3 of the time
            d1.append(b if (u + len(h)) % 4 else (b + 1) % V)
        self.last = (x.clone(), d.clone())
        if self._override is not None:
            self.override_seen.append(self._override)
        t = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
        return RoundOut(t(y0), t(y1), t(d0), t(d1), 0.0, False), None

    def commit(self, pos, acc):
        x, d = self.last
        for u in range(self.B):
            self.hist[u] += [int(x[u])] + ([int(d[u])] if acc[u] else [])


def plain_greedy(prompt, n):
    h = list(prompt)
    out = []
    for _ in range(n):
        h.append(toy(h))
        out.append(h[-1])
    return out


@pytest.mark.parametrize("P", [1, 2, 7, 8])
@pytest.mark.parametrize("B", [2, 4])
def test_generate_loop_matches_plain(P, B):
    rng = np.random.default_rng(P * 10 + B)
    prompts = rng.integers(0, V, (B, P)).tolist()
    ref = [plain_greedy(p, 100) for p in prompts]  # users that run ahead keep emitting until the slowest has 30
    m = FakeV2(B)

    def hook(rnd, emitted, d):  # each user independently right / wrong
        out = d.clone()
        for u in range(B):
            nxt = ref[u][len(emitted[u])]
            out[u] = nxt if rng.random() < 0.6 else (nxt + 1) % V
        return out

    for h in (hook, None):
        res = m.generate_mtp(prompts, 30, draft_hook=h)
        assert res.tokens == [r[:30] for r in ref]
        if h is not None:
            accs = np.array([r["acc"] for r in res.rounds])
            assert accs.any() and not accs.all()  # mixed accepts: the users diverge
            assert max(max(r["pos"]) - min(r["pos"]) for r in res.rounds) > 0
    assert len(m.override_seen) > 0 or P < 3


# ---- per-user n-gram contexts: two chained tokens + the context after the ACCEPTED count == sequential single-token lookups ---------------------------------------------
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import ngram_ids  # noqa: E402


@pytest.mark.parametrize("seed", range(3))
def test_ngram_contexts_per_user_advance(seed):
    rng = np.random.default_rng(seed)
    lanes, k = 5, 2
    mult, sizes, offs = [3, 5, 11], [101, 103, 107, 109], [0, 101, 204, 311]  # 2 heads per n-gram size
    kw = dict(eos_token_id=0, multipliers=mult, head_vocab_sizes=sizes, head_offsets=offs)
    stream = rng.integers(0, 6, (lanes, 80))  # small vocab with EOS (0) inside
    ctx_v2 = np.zeros((lanes, k), dtype=np.int64)
    ctx_pl = ctx_v2.copy()
    n = np.zeros(lanes, dtype=np.int64)
    for _ in range(25):
        toks = np.stack([stream[u, n[u] : n[u] + 2] for u in range(lanes)])
        ids, hist = ngram_ids(toks, ctx_v2, **kw)
        acc = rng.random(lanes) < 0.6
        adv = 1 + acc.astype(np.int64)
        for u in range(lanes):  # plain: one token at a time from the lane's own context
            for r in range(adv[u]):
                i1, h1 = ngram_ids(toks[u : u + 1, r : r + 1], ctx_pl[u : u + 1], **kw)
                assert np.array_equal(i1[0, 0], ids[u, r]), (u, r)
                ctx_pl[u] = h1[0, 1:]
        ctx_v2 = np.stack([hist[u, adv[u] : adv[u] + k] for u in range(lanes)])
        assert np.array_equal(ctx_v2, ctx_pl)
        n += adv
