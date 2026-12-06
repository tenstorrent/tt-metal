# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: B7 H5b, traced forced prompt rounds of ``MtpV2Model.generate_mtp(prefill="forced_traced")``: the round schedule, the host-fed draft row, the trace-variant key and the
eager bypass, on the toy language model of test_mtp_v2_no_device.py (the device is replaced; the traced-vs-eager token identity is the chip check)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as model_mod
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import RoundOut
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model

V = 1000


def toy(hist):
    return (7 * hist[-1] + 3 * hist[-2] + len(hist)) % V if len(hist) > 1 else (7 * hist[-1] + 1) % V


class Fake(MtpV2Model):
    """The device replaced by the toy model; records how every round was run."""

    def __init__(self, B, traced=True):
        self.B, self.h, self.chip, self.uses_ple = B, B // 2, 0, False
        self.opts = SimpleNamespace(use_trace=traced, context=100000, live=B, users=32)
        self.calls = []
        self._override = None

    def reset_state(self):
        self.hist = [[] for _ in range(self.B)]

    def round(self, x, d, pos, forced=None, eager=False):
        B = self.B
        assert [len(h) for h in self.hist] == [int(p) for p in pos]
        y0, y1, d0, d1 = [], [], [], []
        for u in range(B):
            h = self.hist[u] + [int(x[u])]
            a, b = toy(h), toy(h + [int(d[u])])
            y0.append(a), y1.append(b), d0.append(a), d1.append(b)
        self.last = (x.clone(), d.clone())
        self.calls.append(
            dict(
                t=int(pos[0]),
                forced=None if forced is None else tuple(f.clone() for f in forced),
                eager=eager,
                override=self._override,
                use_trace=self.opts.use_trace,
            )
        )
        t = lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
        return RoundOut(t(y0), t(y1), t(d0), t(d1), 0.0, False), None

    def commit(self, pos, acc):
        x, d = self.last
        for u in range(self.B):
            self.hist[u] += [int(x[u])] + ([int(d[u])] if acc[u] else [])


def plain(prompt, n):
    h, out = list(prompt), []
    for _ in range(n):
        h.append(toy(h))
        out.append(h[-1])
    return out


@pytest.mark.parametrize("P", [1, 2, 3, 7, 8])
def test_schedule_and_tokens(P):
    B = 4
    prompts = np.random.default_rng(P).integers(0, V, (B, P)).tolist()
    m = Fake(B)
    res = m.generate_mtp(prompts, 20, prefill="forced_traced")
    assert res.tokens == [plain(p, 20) for p in prompts]  # same emitted ids as plain greedy (and as the legacy prefill)
    assert res.tokens == Fake(B).generate_mtp(prompts, 20).tokens
    pr = torch.tensor(prompts)
    forced = [c for c in m.calls if c["forced"] is not None]
    # pair rounds t = 0, 2, ..: forced iff t + 2 < P; the last pair of an even P is an eager override round with no t + 2
    want_forced = [t for t in range(0, P - 1, 2) if t + 2 < P]
    assert [c["t"] for c in forced] == want_forced
    for c in forced:
        t = c["t"]
        assert (
            torch.equal(c["forced"][0], pr[:, t + 1])
            and torch.equal(c["forced"][1], pr[:, t + 2])
            and not c["eager"]
            and c["override"] is None
        )
    eager = [c for c in m.calls if c["eager"]]
    assert len(eager) == (1 if P >= 2 and P % 2 == 0 else 0)  # only the final pair of an even prompt
    for c in eager:
        assert (
            c["override"] is not None and c["override"][1] is None and torch.equal(c["override"][0], pr[:, c["t"] + 1])
        )
    assert m.opts.use_trace is True and m._override is None


def test_untraced_model_or_eager_request_keeps_the_legacy_prefill():
    B, P = 4, 8
    prompts = np.random.default_rng(1).integers(0, V, (B, P)).tolist()
    for m, kw in ((Fake(B, traced=False), dict(prefill="forced_traced")), (Fake(B, traced=True), {})):
        m.generate_mtp(prompts, 10, **kw)
        assert all(
            c["forced"] is None and not c["eager"] for c in m.calls
        )  # legacy: override rounds, no forced / bypass flags
        assert [c["use_trace"] for c in m.calls[: P // 2]] == [False] * (
            P // 2
        )  # the legacy prefill runs with use_trace off


def test_bad_prefill_mode(expect_error):
    with expect_error(ValueError):
        Fake(2).generate_mtp([[1, 2], [3, 4]], 4, prefill="nope")


def test_feed_forced_row_layout_and_stage_key(monkeypatch, expect_error):
    m = Fake(4)
    rows = []
    m.parts, m.forced_row = SimpleNamespace(upload_token_row=lambda row, buf: rows.append((row.clone(), buf))), "forced"
    m._feed_forced(torch.tensor([11, 12, 13, 14]), torch.tensor([21, 22, 23, 24]))
    row, buf = rows[0]
    assert (
        buf == "forced"
        and row.shape == (32,)
        and row[:8].tolist() == [11, 12, 13, 14, 21, 22, 23, 24]
        and not row[8:].any()
    )
    # stage variant: B -> Bf only in a forced round; its key differs from B; a bypass round never calls the base _run_stage
    seen = []
    monkeypatch.setattr(
        model_mod.Qwen4Model, "_run_stage", lambda self, st, ctx: (seen.append(st.name), (st.key(ctx), True))[1]
    )
    ctx = model_mod.StepCtx(0, 0, 0)
    B_, A_ = model_mod.Stage("B", (5,), False, False, True, True), model_mod.Stage("A", (0,), True, False, False, True)
    m._forced = m._bypass = False
    assert m._run_stage(B_, ctx)[0] == ("B", 0, None)
    m._forced = True
    assert m._run_stage(B_, ctx)[0] == ("Bf", 0, None) and m._run_stage(A_, ctx)[0] == ("A", 0, None)
    with expect_error(NotImplementedError):
        m._run_stage(model_mod.Stage("ALL", (0,), True, True, True, True), ctx)
    assert seen == ["B", "Bf", "A"]
    m._forced, m._bypass, m.stats = False, True, dict(eager=0)
    m._drive, m._stage_body = lambda g: seen.append("drive"), lambda st, ctx: st.name
    assert m._run_stage(B_, ctx) == (("B", 0, None), False) and seen[-1] == "drive" and m.stats["eager"] == 1


@pytest.mark.parametrize("P", [2, 3, 8])
def test_eager_bypass_is_the_legacy_override_prefill_without_trace_replay(P):
    B = 4
    prompts = np.random.default_rng(P).integers(0, V, (B, P)).tolist()
    m = Fake(B)
    res = m.generate_mtp(prompts, 12, prefill="eager_bypass")
    assert res.tokens == Fake(B).generate_mtp(prompts, 12).tokens == [plain(p, 12) for p in prompts]
    pair = [c for c in m.calls if c["override"] is not None]
    assert len(pair) == len(range(0, P - 1, 2)) and all(c["eager"] and c["forced"] is None for c in pair)
    assert all(not c["use_trace"] for c in pair) and m.opts.use_trace is True


@pytest.mark.parametrize("prefill", ["eager", "forced_traced", "eager_bypass"])
@pytest.mark.parametrize("P", [1, 2, 5, 8])
def test_feed_prompts_returns_the_first_round_state(P, prefill):
    B = 4
    prompts = np.random.default_rng(P).integers(0, V, (B, P)).tolist()
    m = Fake(B)
    x, d, pos, secs = m.feed_prompts(prompts, prefill=prefill)
    assert pos.tolist() == [P] * B and x.tolist() == [plain(p, 1)[0] for p in prompts] and secs >= 0
    assert m.opts.use_trace is True and m._override is None
    assert m.generate_mtp(prompts, 6, prefill=prefill).tokens == [plain(p, 6) for p in prompts]
