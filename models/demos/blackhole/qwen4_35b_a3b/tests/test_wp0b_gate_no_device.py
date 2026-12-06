# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP0b, CPU only: the gate pieces (``wp0b_gate.py``) and a whole ``sp4_users.run_equal_v2`` run on a fake V2 model / driver (the glue between the oracle, the SP4 state, the contract,
the V2 round and the events that ``window4.sh`` summarizes; the device ops are replaced by the fakes below)."""

import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

PERF = str(Path(__file__).resolve().parent / "perf" / "prefill")
sys.path.insert(0, PERF)
import wp0b_gate as g  # noqa: E402

VOCAB = 248320  # CFG.vocab_size: the fake logit rows are full width (identity token -> row index)


# ---------------------------------------------------------------------------------------------------------------------------------- gate
def rnd(y0, y1, d0=None, d1=None):
    return dict(y0=y0, y1=y1, d0=d0 or [0] * len(y0), d1=d1 or [0] * len(y0))


def test_gate_equal_rounds_pass_and_y1_only_counts_where_accepted():
    x, d = [1, 2, 3, 4], [10, 99, 12, 98]  # accepted: lanes 0 and 2 (the oracle's y0 == d)
    orc = rnd([10, 11, 12, 13], [20, 21, 22, 23])
    got = rnd([10, 11, 12, 13], [20, 77, 22, 78])  # y1 differs only in the REJECTED lanes 1 and 3
    r = g.round_gate(x, d, orc, got)
    assert r["accepted"] == [True, False, True, False]
    assert r["ok"] and r["y0_class"] == ["same"] * 4 and r["y1_class"] == ["same", "n/a", "same", "n/a"]
    assert r["y1_equal"] == [True, False, True, False]  # recorded, not gated
    assert g.lane_classes(r, 1) == ["same", "n/a"] and g.lane_classes(r, 0) == ["same", "same"]


def test_gate_fails_on_a_y0_or_an_accepted_y1_mismatch():
    x, d = [1, 2], [10, 99]
    orc = rnd([10, 11], [20, 21])
    assert not g.round_gate(x, d, orc, rnd([10, 12], [20, 21]))["ok"]  # y0 of lane 1
    r = g.round_gate(x, d, orc, rnd([10, 11], [21, 21]))  # y1 of the accepted lane 0
    assert not r["ok"] and r["y1_class"] == ["REAL", "n/a"]


def test_gate_near_tie_labels_pass_and_real_labels_fail():
    x, d = [1, 2], [10, 11]
    orc, got = rnd([10, 11], [20, 21]), rnd([10, 12], [20, 21])
    assert g.round_gate(x, d, orc, got, cls0=["same", "near_tie"])["ok"]
    r = g.round_gate(x, d, orc, got, cls0=["same", "REAL"])
    assert not r["ok"]
    assert not g.round_gate(x, d, orc, got, cls0=["same", "unseen"])["ok"]  # a token outside the row is never a pass


def test_gate_drafts_are_informational():
    x, d = [1, 2], [10, 99]
    orc, got = rnd([10, 11], [20, 21], [5, 6], [7, 8]), rnd([10, 11], [20, 21], [5, 0], [0, 8])
    r = g.round_gate(x, d, orc, got)
    assert r["ok"] and not r["drafts_equal"] and r["d0_equal"] == [True, False] and r["d1_equal"] == [False, True]


def test_first_class():
    assert g.first_class(5, 5, 0.0, 0.25) == "same"
    assert g.first_class(5, 6, 0.2, 0.25) == "near_tie"
    assert g.first_class(5, 6, 0.5, 0.25) == "REAL"
    assert g.first_class(5, 6, None, 0.25) == "REAL"


# ----------------------------------------------------------------------------------------------------------------------- run_equal_v2 fakes
@pytest.fixture(scope="module")
def su():
    cwd, sig = os.getcwd(), signal.getsignal(signal.SIGTERM)
    try:
        import sp4_users
    finally:  # sp4_run chdirs to the repo root and installs a SIGTERM handler on import
        os.chdir(cwd)
        signal.signal(signal.SIGTERM, sig)
    return sp4_users


def tok(p, j):
    return int(np.sum(p)) * 31 % 5000 + 7 * j + 100


class FakeModel:
    """State = the B prompts it was prefilled / fed with and who did it ('orc' = feed_prompts, 'sp4' = driver).  Round outputs are functions of the prompts, except for the injected
    divergences: ``y0_bad`` users get a different y0 from the SP4 state (``near``: the oracle's row has the SP4 token 0.1 below its top-1).
    """

    layer_ids = [0, 1, 2, 3]

    def __init__(self, B, n, y0_bad=(), near=()):
        self.B, self.n, self.y0_bad, self.near = B, n, set(y0_bad), set(near)
        self.state, self.sp4, self.lane_tok, self.lane_alt = None, {}, {}, {}
        self.commits, self.rounds, self.feeds = [], 0, 0

    def reset_state(self):
        self.state, self.sp4, self.lane_tok, self.lane_alt = None, {}, {}, {}

    def feed_prompts(self, prompts):
        self.feeds += 1
        B, n = self.B, self.n
        self.state = ("orc", [list(map(int, p)) for p in prompts])
        x = torch.tensor([tok(p, 0) for p in prompts])
        y0 = [tok(p, 2) for p in prompts]
        d = torch.tensor([y0[u] + u % 2 for u in range(B)])  # even users: the draft is right
        for u in range(B):
            self.lane_tok[(B + u) if n % 2 == 0 else u] = int(x[u])
        return x, d, np.full(B, n, dtype=np.int64), 0.5

    def prefill(self, user, tokens):
        self.sp4[user] = list(map(int, tokens))
        self.lane_tok[user] = tok(tokens, 0)
        if len(self.sp4) == self.B:
            self.state = ("sp4", [self.sp4[u] for u in range(self.B)])
        return tok(tokens, 0)

    def round(self, x, d, pos):
        B = self.B
        kind, prompts = self.state
        y0 = [tok(p, 2) + (1000 if kind == "sp4" and u in self.y0_bad else 0) for u, p in enumerate(prompts)]
        y1 = [tok(p, 3) for p in prompts]
        for u in range(B):
            self.lane_tok[u], self.lane_tok[B + u] = y0[u], y1[u]
            if kind == "orc" and u in self.near:
                self.lane_alt[u] = y0[u] + 1000
        self.rounds += 1
        d0 = [tok(p, 4) + (kind == "sp4") for p in prompts]  # the SP4 state's drafts differ (empty draft KV)
        t = torch.tensor
        return NS(y0=t(y0), y1=t(y1), d0=t(d0), d1=t([tok(p, 5) for p in prompts]), wall_s=0.01), None

    def commit(self, pos, acc):
        self.commits.append(np.asarray(acc))


class FakeDriver:
    def __init__(self, model):
        self.model, self.released = model, []

    def prefill_forward(self, tokens, rid, user):
        return NS(first_token=self.model.prefill(user, tokens))

    def release(self, rid):
        self.released.append(rid)


def make_run(su, monkeypatch, tmp_path, B=4, n=6, nonowner_bad=False, snap_noise=False, **kw):
    model = FakeModel(B, n, **kw)

    def lane_margins(m, io, lanes, rows=None):
        out = {}
        for lane in lanes:
            t = m.lane_tok[lane]
            r = torch.zeros(VOCAB)
            r[t] = 5.0
            if lane in m.lane_alt:
                r[m.lane_alt[lane]] = 4.9
            if rows is not None:
                rows[lane] = r
            out[lane] = dict(v=[5.0, 0.0], ids=[t, 0], gap=5.0)
        return out

    def lane_taps(m, io, lanes):
        return {
            lane: {
                dv: torch.randn(4, 2048, generator=torch.Generator().manual_seed(lane % B * 10 + dv)) for dv in range(4)
            }
            for lane in lanes
        }

    def snapshot(m, u, n_, read, devices=4, qusers=16, p3=True, *, v2=False, pool_users=None):
        assert v2 and qusers == B // 2 and pool_users == 8 and n_ == n
        p = np.array(m.state[1][u])
        gen = torch.Generator().manual_seed(int(p.sum()))
        s = {f"gdn_state[0]@{dv}": torch.randn(8, 128, 128, generator=gen) for dv in range(devices)}
        if snap_noise and m.state[0] == "sp4" and u == 1:
            s["gdn_state[0]@0"] = torch.randn(
                8, 128, 128, generator=torch.Generator().manual_seed(99)
            )  # a broken hand-off
        s.update({"position": n_, "ple_host_tail": p[-2:].copy()})
        return s

    nonowner = lambda m, u, read, devices, qusers, owners, pool_users: {
        "kv[3]@2": 1.0 if nonowner_bad and u == 0 else 0.0
    }  # noqa: E731
    monkeypatch.setattr(su, "lane_margins", lane_margins)
    monkeypatch.setattr(su, "lane_taps", lane_taps)
    monkeypatch.setattr(su.sr, "prompt_tokens", lambda n_, seed, text=False: np.arange(n_) * (seed + 3) + seed * 17)
    monkeypatch.setattr(su.ct, "snapshot", snapshot)
    monkeypatch.setattr(su.ct, "qsa_pool_users", lambda m, read: 8)
    monkeypatch.setattr(su.ct, "nonowner_max_abs", nonowner)
    monkeypatch.setattr(su.gdn_p3, "enabled", lambda: True)
    a = NS(live=B, n=n, seed=0, chips="0,1,2,3", layer_ids="0,1,2,3", cache=str(tmp_path), no_cache=False)
    ev, io = [], NS(k=4, read=None, sync=lambda: None)

    def run(model=model):
        driver = FakeDriver(model)
        ok = su.run_equal_v2(a, lambda **k_: ev.append(k_), model, io, driver, [0, 1, 2, 3])
        return ok, driver

    return model, ev, run


def by(ev, name):
    return [e for e in ev if e["ev"] == name]


@pytest.mark.parametrize("n", [6, 7])  # even / odd prompt length: the oracle's tap lane (B + u / u)
def test_run_equal_v2_passes_and_emits_the_summary_events(su, monkeypatch, tmp_path, n):
    model, ev, run = make_run(su, monkeypatch, tmp_path, B=4, n=n)
    ok, driver = run()
    assert ok
    rd, users = by(ev, "round")[0], by(ev, "user")
    assert (
        rd["ok"]
        and rd["accepted"] == 2
        and rd["y0_equal"] == 4
        and rd["y1_equal_accepted"] == 2
        and not rd["drafts_equal"]
    )
    assert rd["oracle"]["y0"] == rd["sp4"]["y0"] and rd["oracle"]["d0"] != rd["sp4"]["d0"]
    assert [e["lane"] for e in users] == [0, 1, 2, 3] and driver.released == ["u0", "u1", "u2", "u3"]
    for e in users:  # the fields window4.sh summ reads
        assert (
            e["n"] == n
            and e["contract_ok"]
            and e["nonowner_ok"]
            and e["first_class"] == "same"
            and e["first_class_new"] == "same"
        )
        assert e["follow_class"] == e["follow_class_new"] == ["same", "same" if e["accepted"] else "n/a"]
        assert e["tap_pcc"] == [1.0]
    assert len(model.commits) == 2 and model.rounds == 2  # one round (one commit) from each state
    assert [bool(a_) for a_ in model.commits[0]] == [True, False, True, False]  # accept = the state's own y0 == d
    assert model.lane_tok[0] == tok(model.state[1][0], 2)  # the SP4 round ran on the SP4 state


def test_run_equal_v2_reuses_the_cached_oracle(su, monkeypatch, tmp_path):
    model, ev, run = make_run(su, monkeypatch, tmp_path)
    assert run()[0] and model.feeds == 1
    ev.clear()
    model2 = FakeModel(4, 6)
    model.__dict__.update(
        {k_: v for k_, v in model2.__dict__.items() if k_ in ("sp4", "lane_tok", "lane_alt", "state")}
    )
    assert run()[0] and model.feeds == 1 and by(ev, "oracle_cached") and not by(ev, "oracle")


@pytest.mark.parametrize(
    "kw, expect",
    [
        (dict(y0_bad=[1]), "REAL y0"),
        (dict(nonowner_bad=True), "nonowner"),
        (dict(snap_noise=True), "contract"),
    ],
)
def test_run_equal_v2_fails_on_each_gate(su, monkeypatch, tmp_path, kw, expect):
    model, ev, run = make_run(su, monkeypatch, tmp_path, **kw)
    ok, _ = run()
    assert not ok
    users = by(ev, "user")
    if expect == "REAL y0":
        assert not by(ev, "round")[0]["ok"] and users[1]["follow_class"][0] == "REAL"
    elif expect == "nonowner":
        assert [e["nonowner_ok"] for e in users] == [False, True, True, True]
    else:
        assert [e["contract_ok"] for e in users] == [True, False, True, True]


def test_run_equal_v2_near_tie_y0_flip_passes(su, monkeypatch, tmp_path):
    model, ev, run = make_run(su, monkeypatch, tmp_path, y0_bad=[1], near=[1])
    ok, _ = run()
    users = by(ev, "user")
    assert ok and users[1]["follow_class"][0] == "near_tie" and not by(ev, "round")[0]["y0_equal"] == 4
