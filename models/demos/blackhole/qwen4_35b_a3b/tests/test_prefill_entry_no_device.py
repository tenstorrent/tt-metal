# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host tests of ``ttnn/prefill/entry.py`` + ``Qwen4Model.generate(prefilled=)`` / ``MtpV2Model.generate_mtp(prefilled=)`` with a toy per-lane model (no device).

    env -u TT_VISIBLE_DEVICES python -m pytest --confcutdir=models/demos/blackhole/qwen4_35b_a3b/tests models/demos/blackhole/qwen4_35b_a3b/tests/test_prefill_entry_no_device.py
"""

import os
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

os.environ.pop("TT_VISIBLE_DEVICES", None)

from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry, lockstep  # noqa: E402

USERS = 8


def nxt(h):
    return (sum((i + 1) * t for i, t in enumerate(h[-3:])) * 2654435761 + len(h)) % 1000


class FakeModel:
    """Per-lane order-sensitive history; ``step(cur, pos)`` needs every lane at ``pos``."""

    def __init__(self):
        self.opts = SimpleNamespace(live=USERS, users=USERS, context=4096)
        self.hist = [[] for _ in range(USERS)]
        self.resets = 0
        self.B = USERS

    def reset_state(self):
        self.hist = [[] for _ in range(USERS)]
        self.resets += 1

    def step(self, cur, pos):
        assert all(len(h) == pos for h in self.hist), "lanes must share the position"
        for u in range(USERS):
            self.hist[u].append(int(cur[u]))
        return SimpleNamespace(tokens=torch.tensor([nxt(h) for h in self.hist]), wall_s=0.0)

    def can_pipeline(self, pos, steps):
        return False


class FakeDriver:
    pages = None  # entry.prefill_batch's paged-pool reserve reads driver.pages (None = the default whole-slot plan)

    def __init__(self, model, fail_at=None):
        self.model, self.fail_at, self.rids, self.calls = model, fail_at, {}, []

    @property
    def slots(self):
        return SimpleNamespace(bound=dict(self.rids))

    def prefill_forward(self, tokens, rid, *, user, reserve_rows=None, on_chunk=None):
        if user == self.fail_at:
            raise RuntimeError("boom")
        self.rids[user] = rid
        self.calls.append((user, len(tokens)))
        self.model.hist[user] = list(tokens)
        return SimpleNamespace(first_token=nxt(self.model.hist[user]))

    def release(self, rid):
        (u,) = [u for u, r in self.rids.items() if r == rid]
        del self.rids[u]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (entry.PREFILL_ENV, entry.STRICT_ENV, lockstep.MIN_N_ENV):
        monkeypatch.delenv(k, raising=False)


def gen(model, prompts, new, pf=None):
    return M.Qwen4Model.generate(model, prompts, new, prefilled=pf).tokens


@pytest.mark.parametrize("seed", range(4))
def test_sp4_entry_equals_prefill_by_decode_any_n_mixed(seed):
    rng = random.Random(seed)
    lens = [rng.randrange(1, 40) for _ in range(USERS)] if seed else [1] * USERS
    prompts = [[rng.randrange(1000) for _ in range(n)] for n in lens]
    ref = gen(FakeModel(), prompts, 12)
    m = FakeModel()
    drv = FakeDriver(m)
    pf = entry.prefill_batch(m, prompts, driver=drv, mode_="sp4")
    assert (pf.mode, pf.p) == ("sp4", min(lens))  # n < 128 goes through SP4 under the flag
    assert [c[1] for c in drv.calls] == [min(lens)] * USERS
    assert gen(m, prompts, 12, pf) == ref


def test_default_is_the_old_feed_and_floor_env_wins(monkeypatch, expect_error):
    m, prompts = FakeModel(), [[1, 2, 3, 4, 5]] * USERS
    drv = FakeDriver(m)
    pf = entry.prefill_batch(m, prompts, driver=drv)  # QWEN4_PREFILL unset = decode
    assert (pf.mode, pf.p, drv.calls) == ("decode", 0, [])
    monkeypatch.setenv(entry.PREFILL_ENV, "sp4")
    monkeypatch.setenv(lockstep.MIN_N_ENV, "128")
    pf = entry.prefill_batch(m, prompts, driver=drv)
    assert (pf.mode, pf.p, drv.calls) == ("decode", 0, []) and pf.policy["reason"].startswith("common prefix < min_n")
    monkeypatch.setenv(lockstep.MIN_N_ENV, "0")
    assert entry.prefill_batch(m, prompts, driver=drv).p == 5
    assert (
        entry.prefill_batch(m, prompts, driver=drv, floor_=128).p == 0
    )  # the explicit floor beats the env (the harness's --min-n)
    with expect_error(ValueError):
        entry.prefill_batch(m, prompts, mode_="sp4")  # no driver
    with expect_error(ValueError):
        entry.mode("bogus")


def test_failure_falls_back_unless_strict(expect_error):
    prompts = [[7, 8, 9, 10]] * USERS
    ref = gen(FakeModel(), prompts, 6)
    m = FakeModel()
    drv = FakeDriver(m, fail_at=3)
    evs = []
    pf = entry.prefill_batch(m, prompts, driver=drv, mode_="sp4", rec=lambda **k: evs.append(k))
    assert pf.fell_back and (pf.mode, pf.p) == ("decode", 0) and drv.rids == {}
    assert any(e["ev"] == "fallback" for e in evs) and gen(m, prompts, 6, pf) == ref
    drv = FakeDriver(m, fail_at=3)
    with expect_error(RuntimeError):
        entry.prefill_batch(m, prompts, driver=drv, mode_="sp4", strict=True)
    assert drv.rids == {}


def test_previous_batch_lanes_are_released():
    m, prompts = FakeModel(), [[1, 2, 3]] * USERS
    drv = FakeDriver(m)
    entry.prefill_batch(m, prompts, driver=drv, mode_="sp4")
    entry.prefill_batch(m, prompts, driver=drv, mode_="sp4")  # would raise on a still-bound lane
    assert len(drv.rids) == USERS


class FakeV2(FakeModel):
    """feed_prompts must NOT run on the SP4 path; ``round`` rejects every draft (y0 = x + 1 never equals d = 0 for x >= 0)."""

    def __init__(self):
        super().__init__()
        self.uses_ple, self.parts, self.rounds = False, SimpleNamespace(ple_host=None), []

    def feed_prompts(self, prompts, prefill="eager"):
        raise AssertionError("SP4 path must not feed the prompts")

    def round(self, x, d, pos):
        self.rounds.append(pos.copy())
        y0 = x + 1
        ro = SimpleNamespace(y0=y0, y1=y0 + 1, d0=y0 + 2, d1=y0 + 3, wall_s=0.0)
        return ro, np.zeros((len(x), 3), dtype=np.int64)

    def commit(self, pos, acc):
        pass

    final_chip_check = (
        mtp_v2.MtpV2Model.final_chip_check
    )  # base (QWEN4_V2_READ0): the real method; a no-op without ``check_chips``
    prefetch_feeds = (
        mtp_v2.MtpV2Model.prefetch_feeds
    )  # model branch (QWEN4_V2_FEED_THREAD): the real method; returns at once without the c2 / c3 levels
    _drop_prefetch = mtp_v2.MtpV2Model._drop_prefetch
    _prefetch = None
    va_level, va_p1 = 0, None  # verdict advance (QWEN4_VERDICT_ADVANCE): off, the host-fed loop the fake exercises
    _generate_loop = (
        mtp_v2.MtpV2Model._generate_loop
    )  # verdict advance: the loop body of ``generate_mtp`` (a method of its own now)


def test_v2_entry_per_user_n_and_generate_mtp(expect_error):
    rng = random.Random(0)
    lens = [rng.randrange(1, 300) for _ in range(USERS)]
    prompts = [[rng.randrange(1000) for _ in range(n)] for n in lens]
    m = FakeV2()
    drv = FakeDriver(m)
    pf = entry.prefill_batch(m, prompts, driver=drv, mode_="sp4")
    assert [c[1] for c in drv.calls] == lens  # every user at its OWN n
    assert pf.pos.tolist() == lens and not pf.d.any() and pf.x.tolist() == [nxt(p) for p in prompts]
    res = mtp_v2.MtpV2Model.generate_mtp(m, prompts, 5, prefilled=pf)
    assert [t[0] for t in res.tokens] == pf.x.tolist() and all(len(t) == 5 for t in res.tokens)
    assert m.rounds[0].tolist() == lens and m.rounds[1].tolist() == [n + 1 for n in lens]  # forced reject: +1 each
    with expect_error(ValueError):
        mtp_v2.MtpV2Model.generate_mtp(m, prompts, 5)  # the old feed still wants one length


def test_auto_mode_floor_is_12_x_b_and_v2_mixed_forces_sp4(monkeypatch):
    short, long_ = [[1, 2, 3, 4, 5]] * USERS, [list(range(100))] * USERS  # floor = 12 x 8 = 96
    m = FakeModel()
    drv = FakeDriver(m)
    pf = entry.prefill_batch(m, short, driver=drv, mode_="auto")
    assert (pf.mode, pf.p, pf.policy["requested_mode"], drv.calls) == ("decode", 0, "auto", [])
    assert pf.policy["min_n"] == entry.AUTO_FACTOR * USERS
    assert entry.prefill_batch(m, long_, driver=drv, mode_="auto").p == 100
    monkeypatch.setenv(lockstep.MIN_N_ENV, "0")
    assert entry.prefill_batch(m, short, driver=drv, mode_="auto").p == 5  # QWEN4_PREFILL_MIN_N wins
    monkeypatch.delenv(lockstep.MIN_N_ENV)
    monkeypatch.setenv(entry.PREFILL_ENV, "auto")
    assert entry.mode() == "auto" and entry.prefill_batch(m, short, driver=drv).p == 0
    v2, mixed = FakeV2(), [[1, 2, 3]] * (USERS - 1) + [[1, 2, 3, 4]]
    pf = entry.prefill_batch(
        v2, mixed, driver=FakeDriver(v2), mode_="auto"
    )  # below the floor, but the V2 feed cannot take unequal lengths
    assert pf.mode == "sp4" and pf.pos.tolist() == [3] * (USERS - 1) + [4] and "V2 mixed" in pf.policy["reason"]


def test_flip_n():
    assert entry.flip_n([(34, 1.0, 0.5), (128, 1.0, 1.0), (1024, 1.0, 5.0)]).startswith("~128")
    assert entry.flip_n([(34, 1.0, 0.5), (128, 1.0, 1.0), (512, 1.0, 3.0)]).startswith("~128")
    assert entry.flip_n([(100, 1.0, 2.0), (200, 1.0, 3.0)]).startswith("< 100")
    assert entry.flip_n([(100, 2.0, 1.0), (200, 3.0, 2.0)]).startswith("> 200")
    assert entry.flip_n([(100, 6.0, 2.0), (500, 6.0, 8.0)]).startswith("~367")  # d = feed - sp4: -4 -> +2


class FakeFeedV2(FakeV2):
    def feed_prompts(self, prompts, prefill="eager"):
        return None, None, None, 0.5 if prefill == "forced_traced" else 0.9


def test_ttft_sweep_records():
    recs = []
    m = FakeModel()
    out = entry.ttft_sweep(m, FakeDriver(m), None, [4, 6], rec=lambda **k: recs.append(k))
    assert [(r["kind"], r["B"], r["n"]) for r in out] == [("plain", USERS, 4), ("plain", USERS, 6)] and recs == out
    assert (
        "feed_cold_s" in out[0]
        and "feed_cold_s" not in out[1]
        and all(r["sp4_s"] >= 0 and r["feed_s"] >= 0 for r in out)
    )
    v = FakeFeedV2()
    out = entry.ttft_sweep(v, FakeDriver(v), None, [4, 300], rec=lambda **k: None)
    assert (out[0]["feed_s"], out[0]["feed_eager_s"], out[0]["feed_cold_s"]) == (
        0.5,
        0.9,
        0.5,
    ) and "feed_eager_s" not in out[1]


class WinModel(FakeModel):
    """can_pipeline from n >= 6; ``decode_pipelined`` remembers how the state was built (feed steps vs the SP4 driver) and is 10 % slower after SP4."""

    stages, cfg, _traces = [], None, {}

    def __init__(self):
        super().__init__()
        self.origin, self.windows, self.host = None, [], False
        self.last_tokens = torch.zeros(USERS, dtype=torch.int64)

    def step(self, cur, pos):
        r = super().step(cur, pos)
        if (
            self.host
        ):  # the diagnostic non-pipelined window (after a decode window): 10 % more host time and wall after SP4
            sp = self.origin == "sp4"
            return SimpleNamespace(tokens=r.tokens, wall_s=0.0165 if sp else 0.015, host_s=0.0022 if sp else 0.002)
        self.origin = "feed"
        return r

    def reset_state(self):
        super().reset_state()
        self.host = False

    def _captured(self, pos):
        return pos >= 6

    def can_pipeline(self, pos, steps):
        return pos >= 6

    def replay_only_us(self, pos):
        return dict(median_us=14000.0 if self.origin == "feed" else 14100.0)

    def decode_pipelined(self, tokens, pos0, steps):
        assert tokens.shape == (USERS,) and int(tokens[0]) == 1000 and pos0 >= 6
        self.windows.append((self.origin, pos0, steps))
        for h in self.hist:  # the window advances every lane's history
            h.extend([0] * steps)
        self.host = True
        w = 0.0132 if self.origin == "sp4" else 0.012
        return [
            SimpleNamespace(wall_s=100.0 if i < 2 else w) for i in range(steps)
        ]  # the first two steps (ramp) are dropped


class WinDriver(FakeDriver):
    def prefill_forward(self, tokens, rid, *, user, reserve_rows=None, on_chunk=None):
        self.model.origin = "sp4"
        return super().prefill_forward(tokens, rid, user=user)


def test_ttft_sweep_window_is_abba_with_an_equal_decode_window_after_each_state():
    m, recs = WinModel(), []
    out = entry.ttft_sweep(m, WinDriver(m), None, [4, 8], window=8, rec=lambda **k: recs.append(k))
    assert recs == out and [r["n"] for r in out] == [4, 8] and all(r["reset_s"] >= 0 for r in out)
    assert m.windows == [
        ("feed", 8, 8),
        ("sp4", 8, 8),
        ("sp4", 8, 8),
        ("feed", 8, 8),
    ]  # n = 4 cannot pipeline: no window ran; n = 8: A B B A at the same position
    a, b = out
    assert (
        a["win_feed_ms"] == [None, None] and a["win_sp4_ms"] == [None, None] and "win_delta_pct" not in a
    )  # n = 4: reported as not measured, never as 0
    assert b["win_feed_ms"] == [12.0, 12.0] and b["win_sp4_ms"] == [13.2, 13.2] and b["win_delta_pct"] == 10.0
    assert all(k in b for k in ("feed_s", "feed_s2", "sp4_s", "sp4_s2", "window")) and "feed_cold_s" in a
    assert (
        b["rep_feed_us"] == [14000.0, 14000.0]
        and b["rep_sp4_us"] == [14100.0, 14100.0]
        and a["rep_feed_us"] == [None, None]
    )  # device-only replay after each window
    m2, plain = WinModel(), []
    entry.ttft_sweep(m2, WinDriver(m2), None, [8], rec=lambda **k: plain.append(k))
    assert (
        m2.windows == [] and "win_feed_ms" not in plain[0] and "feed_s2" not in plain[0]
    )  # window = 0: the old sweep, unchanged


def test_ttft_sweep_dup_runs_a_random_control_then_lane_u_gets_prompt_u_mod_k():
    m, seen = WinModel(), []
    drv = WinDriver(m)
    orig = drv.prefill_forward
    drv.prefill_forward = lambda tokens, rid, *, user, reserve_rows=None, on_chunk=None: (
        seen.append((user, tuple(tokens))),
        orig(tokens, rid, user=user),
    )[1]
    recs = []
    entry.ttft_sweep(m, drv, None, [8], window=8, dup=2, rec=lambda **k: recs.append(k))
    assert [r["dup"] for r in recs] == [0, 2] and len(
        seen
    ) == 4 * USERS  # control then dup cell, two SP4 arms each, all lanes
    ctrl, dup = seen[: 2 * USERS], seen[2 * USERS :]
    by_lane = lambda s: {u: {t for uu, t in s if uu == u} for u in range(USERS)}  # noqa: E731
    assert len({t for _, t in ctrl}) == USERS  # random prompts: every lane its own
    d = by_lane(dup)
    assert all(len(v) == 1 for v in d.values()) and all(d[u] == d[u % 2] for u in range(USERS)) and d[0] != d[1]


def test_ttft_sweep_diag_adds_the_host_step_window_and_the_trace_identity():
    m, recs = WinModel(), []
    entry.ttft_sweep(m, WinDriver(m), None, [4, 8], window=8, diag=True, rec=lambda **k: recs.append(k))
    a, b = recs
    assert a["sig_same"] is None  # n = 4: nothing measured, never reported as "same"
    assert (
        b["sig_same"] is True and len({d["sig"] for d in b["diag_feed"] + b["diag_sp4"]}) == 1
    )  # the same traces in all four windows
    assert [d["step_host_ms"] for d in b["diag_feed"]] == [2.0, 2.0] and [d["step_host_ms"] for d in b["diag_sp4"]] == [
        2.2,
        2.2,
    ]
    assert [d["step_wall_ms"] for d in b["diag_feed"]] == [15.0, 15.0] and [
        d["step_wall_ms"] for d in b["diag_sp4"]
    ] == [16.5, 16.5]
    assert b["rep_feed_us"] == [14000.0, 14000.0] and b["rep_sp4_us"] == [14100.0, 14100.0]


class StageModel(WinModel):
    """WinModel with the A | P | B stage traces and a driver that records which handle is replayed."""

    def __init__(self):
        super().__init__()
        self.stages = [SimpleNamespace(name=n, key=lambda ctx, n=n: (n,)) for n in "APB"]
        self._traces = {(n,): (f"h{n}", None) for n in "APB"}
        self.replayed = []
        self.driver = SimpleNamespace(sync=lambda: None, replay=lambda h, blocking=False: self.replayed.append(h))


def test_stage_replay_times_each_stage_trace_back_to_back(monkeypatch):
    monkeypatch.setattr(M, "phases", lambda cfg, pos: None)
    m = StageModel()
    out = entry.stage_replay_us(m, 10, reps=3, windows=2)
    assert list(out) == ["A", "P", "B"] and all(v >= 0 for v in out.values())
    assert m.replayed == ["hA"] * 6 + ["hP"] * 6 + ["hB"] * 6  # one stage at a time, reps x windows each
    del m._traces[("P",)]
    assert entry.stage_replay_us(m, 10) is None  # a missing variant: no figure, no partial dict
    assert entry.stage_replay_us(WinModel(), 10) is None  # no stages


def test_ttft_sweep_stages_records_the_stage_replay_per_arm(monkeypatch):
    monkeypatch.setattr(M, "phases", lambda cfg, pos: None)
    m, recs = StageModel(), []
    entry.ttft_sweep(m, WinDriver(m), None, [8], window=8, stages=True, rec=lambda **k: recs.append(k))
    (r,) = recs
    assert len(r["stg_feed"]) == len(r["stg_sp4"]) == 2 and all(
        list(a) == ["A", "P", "B"] for a in r["stg_feed"] + r["stg_sp4"]
    )
    recs.clear()
    entry.ttft_sweep(m, WinDriver(m), None, [8], window=8, rec=lambda **k: recs.append(k))
    assert "stg_feed" not in recs[0]  # off by default


def test_attach_lanes_plain_binds_all_carrier_rows_and_v2_binds_the_live_users(expect_error):
    """Plain model at B < 32: pair 0 holds pool slots 0..15 (decode rows 0..B-1), so the SlotTable must have 32 lanes (lane l -> pair l // 16); a B-lane table would put lane 2 of a B=4 batch on pair 1.  B=1 cannot even build a 1-lane table (users % dp)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as drv

    plain = SimpleNamespace(opts=SimpleNamespace(live=4, users=32))
    v2 = SimpleNamespace(opts=SimpleNamespace(live=4, users=32), feed_prompts=lambda *a, **k: None)
    assert entry.attach_lanes(plain) == 32 and entry.attach_lanes(v2) == 4
    b = drv.SlotTable(entry.attach_lanes(plain), 1024, 2).bind("r", 2)
    assert (b.dp_pair, b.qslot) == (0, 2)  # the plain decode reads lane 2 of a B = 4 batch from pair 0, slot 2
    b = drv.SlotTable(entry.attach_lanes(v2), 1024, 2).bind("r", 2)
    assert (b.dp_pair, b.qslot) == (1, 0)  # V2 balanced packing: B / 2 users per pair
    with expect_error(ValueError, "do not split"):
        drv.SlotTable(1, 1024, 2)
