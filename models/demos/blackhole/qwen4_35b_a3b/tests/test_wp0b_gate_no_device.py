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


def test_mask_odd_tail_ring_only_removes_the_ring_slot_residue_of_an_odd_n():
    ring = torch.zeros(32, 128)
    ring[:4] = torch.arange(1.0, 513.0).reshape(4, 128)
    snap = {"qsa_index_ring[3]@0": ring, "qsa_index_keys[3]@0": torch.ones(2, 128), "position": 7}
    assert g.mask_odd_tail_ring(snap, 6) is snap  # even n: nothing to mask
    m = g.mask_odd_tail_ring(snap, 7)  # odd n: row 7 % 4 = 3 zeroed, in a copy
    assert (
        not m["qsa_index_ring[3]@0"][3].any()
        and (m["qsa_index_ring[3]@0"][:3] == ring[:3]).all()
        and snap["qsa_index_ring[3]@0"][3].any()
    )
    assert m["qsa_index_keys[3]@0"] is snap["qsa_index_keys[3]@0"] and m["position"] == 7


@pytest.mark.parametrize(
    "row, passes", [(3, True), (0, False), (31, False)]
)  # n = 7: the residue row is 3; a mutation in any other row (live or dead) still fails
def test_mask_odd_tail_ring_still_fails_a_mutation_in_another_row(su, row, passes):
    ring = torch.zeros(32, 128)
    ring[:4] = torch.randn(4, 128, generator=torch.Generator().manual_seed(3))
    other = ring.clone()
    other[row] = torch.randn(128, generator=torch.Generator().manual_seed(4)) * 3
    cmp = lambda a, b: su.ct.ok(su.ct.compare({"qsa_index_ring[3]@0": a}, {"qsa_index_ring[3]@0": b}))  # noqa: E731
    assert (
        cmp(
            g.mask_odd_tail_ring({"qsa_index_ring[3]@0": ring}, 7)["qsa_index_ring[3]@0"],
            g.mask_odd_tail_ring({"qsa_index_ring[3]@0": other}, 7)["qsa_index_ring[3]@0"],
        )
        == passes
    )
    assert not cmp(ring, other)  # unmasked: all three fail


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

    def __init__(self, B, n, y0_bad=(), near=(), y1_bad=()):
        self.B, self.n, self.y0_bad, self.near, self.y1_bad = B, n, set(y0_bad), set(near), set(y1_bad)
        self.state, self.sp4, self.lane_tok, self.lane_alt = None, {}, {}, {}
        self.commits, self.rounds, self.feeds, self.pos_seen = [], 0, 0, []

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
        self.pos_seen.append(np.asarray(pos).copy())
        off = 10 * int(pos[0] - self.n)  # a later round (positions + 2) gives other tokens
        y0 = [tok(p, 2) + off + (1000 if kind == "sp4" and u in self.y0_bad else 0) for u, p in enumerate(prompts)]
        y1 = [tok(p, 3) + off + (1000 if kind == "sp4" and u in self.y1_bad else 0) for u, p in enumerate(prompts)]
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


def make_run(
    su,
    monkeypatch,
    tmp_path,
    B=4,
    n=6,
    nonowner_bad=False,
    snap_noise=False,
    force_accept=False,
    ring_residue=False,
    **kw,
):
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
        ring = torch.zeros(32, 128)
        ring[:4] = torch.randn(4, 128, generator=torch.Generator().manual_seed(int(p.sum()) + 1))
        if (
            ring_residue and m.state[0] == "orc" and n_ % 2
        ):  # the oracle's odd-tail forced-reject round leaves a draft row in slot n % 4
            ring[n_ % 4] = torch.randn(128, generator=torch.Generator().manual_seed(77))
        s["qsa_index_ring[3]@0"] = ring
        return s

    nonowner_calls = []

    def nonowner(m, u, read, devices, qusers, owners, pool_users):
        nonowner_calls.append((u, len(m.sp4)))  # (lane, how many users were prefilled at that moment)
        return {"kv[3]@2": 1.0 if nonowner_bad and u == 0 else 0.0}

    monkeypatch.setattr(su, "lane_margins", lane_margins)
    monkeypatch.setattr(su, "lane_taps", lane_taps)
    monkeypatch.setattr(su.sr, "prompt_tokens", lambda n_, seed, text=False: np.arange(n_) * (seed + 3) + seed * 17)
    monkeypatch.setattr(su.ct, "snapshot", snapshot)
    monkeypatch.setattr(su.ct, "qsa_pool_users", lambda m, read: 8)
    monkeypatch.setattr(su.ct, "nonowner_max_abs", nonowner)
    monkeypatch.setattr(su.gdn_p3, "enabled", lambda: True)
    a = NS(
        live=B,
        n=n,
        seed=0,
        chips="0,1,2,3",
        layer_ids="0,1,2,3",
        cache=str(tmp_path),
        no_cache=False,
        force_accept=force_accept,
    )
    ev, io = [], NS(k=4, read=None, sync=lambda: None)

    def run(model=model):
        driver = FakeDriver(model)
        ok = su.run_equal_v2(a, lambda **k_: ev.append(k_), model, io, driver, [0, 1, 2, 3])
        return ok, driver

    model.nonowner_calls = nonowner_calls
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


def test_run_equal_v2_checks_the_nonowner_zeros_of_pair_0_while_pair_1_is_still_empty(su, monkeypatch, tmp_path):
    model, ev, run = make_run(su, monkeypatch, tmp_path, B=4)
    ok, _ = run()
    assert ok and model.nonowner_calls == [
        (0, 2),
        (1, 2),
    ]  # pair-0 lanes only, after the last pair-0 prefill and before the first pair-1 prefill
    assert [e["nonowner_ok"] for e in by(ev, "user")] == [True] * 4


def test_run_equal_v2_odd_n_ring_residue_is_masked_but_not_other_ring_rows(su, monkeypatch, tmp_path):
    model, ev, run = make_run(su, monkeypatch, tmp_path, n=7, ring_residue=True)
    ok, _ = run()
    assert ok and all(e["contract_ok"] for e in by(ev, "user"))
    model, ev, run = make_run(
        su, monkeypatch, tmp_path / "even", n=6, ring_residue=True
    )  # even n: the fake leaves no residue (and no mask is applied)
    assert run()[0]


def test_run_equal_v2_force_accept_runs_two_accepted_rounds_per_state(su, monkeypatch, tmp_path):
    model, ev, run = make_run(su, monkeypatch, tmp_path, force_accept=True)
    ok, driver = run()
    assert ok
    r0, r1 = by(ev, "round_fa")
    assert (
        (r0["which"], r1["which"]) == ("R0", "R1") and r0["accepted"] == 4 and r0["y1_equal_accepted"] == 4
    )  # every user accepted (d := the oracle's y0)
    summ = by(ev, "fa_summary")[0]
    assert summ["ok"] and summ["all_accepted_r0"] and by(ev, "oracle_fa") and by(ev, "oracle_fa")[0]["x_same"]
    assert [list(p) for p in model.pos_seen[-4:]] == [
        [6] * 4,
        [8] * 4,
    ] * 2  # oracle R0 / R1, then the SP4 state's R0 / R1 at positions + 2
    c = model.commits  # [first pass: oracle, SP4, force-accept: oracle R0, R1, SP4 R0, R1]
    assert (
        c[2].all() and c[4].all() and (c[3] == c[5]).all()
    )  # R0 accepted everywhere; the SP4 state commits R1 with the oracle's flags
    assert driver.released == [f"u{u}" for u in range(4)] + [f"f{u}" for u in range(4)]
    feeds = model.feeds
    ev.clear()
    assert (
        run()[0] and model.feeds == feeds and by(ev, "oracle_fa_cached") and not by(ev, "oracle_fa")
    )  # both oracle caches reused


def test_run_equal_v2_force_accept_catches_a_y1_error_the_first_pass_cannot_see(su, monkeypatch, tmp_path):
    model, ev, run = make_run(
        su, monkeypatch, tmp_path, y1_bad=[1]
    )  # lane 1 is REJECTED in the first pass (d = y0 + 1): its y1 is not gated there
    assert run()[0]
    model, ev, run = make_run(su, monkeypatch, tmp_path / "fa", y1_bad=[1], force_accept=True)
    ok, _ = run()
    assert not ok and by(ev, "round_fa")[0]["y1_class"][1] == "REAL" and not by(ev, "fa_summary")[0]["ok"]
    assert by(ev, "round")[0]["ok"]  # the first pass alone still passes
