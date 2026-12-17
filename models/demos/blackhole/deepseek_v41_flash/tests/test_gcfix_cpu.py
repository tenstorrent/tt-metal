# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks: a DSV41_HOST1_GC_FREEZE pause must not reach the adaptive verification length's round-time table.

The one-time freeze (~87 ms at ~1.45 M objects) used to run in ``GcCtl.round_begin`` inside the round the vLLM adapter times; the EMA of that k
then jumped by ~17 ms and ``AdaptiveVerify.choose`` ran the other k until its 128-round probe (served replays: 128-132 extra k=3 rounds at
B=4 / 8 / 16). With ``pre_round`` (freeze before the round clock starts) and ``round_ms`` (round time without the pause ``round_begin`` spent)
the chooser keeps the k it would pick without GC; with the flags off nothing changes."""

import os
import re
from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.deepseek_v41_flash.tt import host1
from models.demos.blackhole.deepseek_v41_flash.tt.spec_adapt import AdaptiveVerify

FREEZE_S = 0.087  # the served freeze pause (HOST1_GC: froze ... (85.7-87.9 ms))
TRUE_MS = {3: 23.2, 5: 27.2}  # the B=8 boot round-time table of r10s8
E_TOK = {3: 3.44, 5: 4.69}  # E[tokens] at draft confidence 0.9: k=5 wins (4.69 / 27.2 > 3.44 / 23.2)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakeGc:
    """gc stand-in: the first full collection (the freeze's) costs FREEZE_S of the fake clock."""

    def __init__(self, clock):
        self.clock, self.callbacks, self.frozen, self.enabled, self.full = clock, [], 0, True, 0

    def collect(self, g=2):
        if g == 2 and self.full == 0:
            self.clock.t += FREEZE_S
        self.full += g == 2

    def freeze(self):
        self.frozen = 1_450_000

    def disable(self):
        self.enabled = False

    def get_threshold(self):
        return (700, 10, 10)

    def get_freeze_count(self):
        return self.frozen

    def get_count(self):
        return (0, 0, 0)


def _ctl(freeze=True, freeze_at=64):
    clk = Clock()
    return host1.GcCtl(freeze=freeze, freeze_at=freeze_at, gcmod=FakeGc(clk), clock=clk, log=lambda s: None), clk


def _chooser():
    ad = NS(
        runners={3: NS(), 5: NS()},
        times=dict(TRUE_MS),
        policy="adapt",
        hyst=0.0,
        expected_tokens=lambda conf, active: dict(E_TOK),
    )
    return AdaptiveVerify(ad, log=lambda s: None)


def _simulate(fixed, rounds=256, gc_on=True):
    """the adapter's timing of ``rounds`` rounds: old = 1e3 (t1 - t0) around round_begin + device; fixed = pre_round, then round_ms"""
    gc_, clk = _ctl(freeze=gc_on)
    av = _chooser()
    ks = []
    for _ in range(rounds):
        k = av.choose(_Conf())
        if fixed and gc_.active:
            gc_.pre_round()
        t0 = clk()
        gc_.round_begin()
        clk.t += TRUE_MS[k] / 1e3
        t1 = clk()
        av.note_round(k, gc_.round_ms(t0, t1) if fixed else 1e3 * (t1 - t0))
        ks.append(k)
    return ks, gc_


class _Conf:
    """conf [R, 5] stand-in: ``choose`` reads only ``shape[0]`` (all rows active) before ``expected_tokens``"""

    shape = (8, 5)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("DSV41_SPEC_TIME_EMA", "DSV41_SPEC_PROBE_EVERY", "DSV41_VLLM_SPEC_KFILE", "DSV41_VLLM_SPEC_FORCED_K"):
        monkeypatch.delenv(k, raising=False)


def test_old_timing_pins_the_other_k_for_a_probe_period():
    ks, g = _simulate(fixed=False)
    assert g.frozen
    k3 = [i for i, k in enumerate(ks) if k == 3]
    # the freeze lands in round 64 (index 63, a k=5 round): k=5's EMA +17 ms -> k=3 until the k=5 probe 128 rounds later
    assert ks[63] == 5 and all(k == 3 for k in ks[64 : 64 + 128])
    assert len(k3) >= 128


def test_fixed_timing_keeps_the_gc_free_k_mix():
    ref, _ = _simulate(fixed=True, gc_on=False)  # no GC lever at all
    ks, g = _simulate(fixed=True)
    assert g.frozen and ks == ref
    assert sum(k == 3 for k in ks) <= 2  # only the 128-round probes of k=3 (rel9 replays: 4-11 of 256)


def test_round_ms_without_pre_round_still_excludes_the_freeze():
    """a caller that does not call pre_round: the freeze runs in round_begin and round_ms subtracts it"""
    g, clk = _ctl(freeze_at=3)
    ms = []
    for _ in range(4):
        t0 = clk()
        g.round_begin()
        clk.t += 0.025
        ms.append((g.round_ms(t0, clk()), 1e3 * (clk() - t0)))
    assert g.frozen
    assert [round(a, 6) for a, _ in ms] == [25.0] * 4
    assert round(ms[2][1], 6) == 25.0 + 1e3 * FREEZE_S


def test_pre_round_moves_the_freeze_before_the_round():
    g, clk = _ctl(freeze_at=3)
    for i in range(3):
        g.pre_round()
        assert g.frozen == (i == 2)  # the third round would freeze: pre_round does it first
        t0 = clk()
        g.round_begin()
        assert g.excl == 0.0
        clk.t += 0.025
        assert round(g.round_ms(t0, clk()), 6) == 25.0
    assert g.rounds == 3


def test_flags_off_unchanged():
    g, clk = _ctl(freeze=False)
    assert not g.active
    for _ in range(100):
        g.pre_round()
        t0 = clk()
        g.round_begin()
        clk.t += 0.0231
        t1 = clk()
        assert g.round_ms(t0, t1) == 1e3 * (t1 - t0)  # bit for bit the old expression
    assert not g.frozen and g.gc.full == 0


def test_adapter_uses_pre_round_and_round_ms():
    src = open(os.path.join(os.path.dirname(host1.__file__), "generator_vllm.py")).read()
    assert re.search(r"host1\.GC\.pre_round\(\)[^\n]*\n\s*t0 = time\.perf_counter\(\)", src)
    assert "self.spec.note_round(kv, host1.GC.round_ms(t0, t1)" in src
    assert "ms=host1.GC.round_ms(t0, t1)" in src and 'ms = pend["ms"] +' in src
    assert "1e3 * (t1 - t0), bucket" not in src and '1e3 * (pend["t1"] - pend["t0"])' not in src
