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
    def __init__(self, model, fail_at=None):
        self.model, self.fail_at, self.rids, self.calls = model, fail_at, {}, []

    @property
    def slots(self):
        return SimpleNamespace(bound=dict(self.rids))

    def prefill_forward(self, tokens, rid, *, user):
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
