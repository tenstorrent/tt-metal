# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU check of DSV41_HOSTLOOP_TL (tt/hostloop_tl.py): per gap between two verify rounds it times the wrapped methods (outermost call
only), leaves gaps with a prefill out of the statistics, counts an unchanged batch only for the same rows / users with no remap and no
prefill, and logs a summary every EVERY gaps."""

import time
import types

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import hostloop_tl as HL


class _Gen:
    def __init__(self):
        self.slots = types.SimpleNamespace(phys=list(range(4)))
        self._st = {"pre": 0.0}

    def _sstat_dict(self):
        return self._st

    def _spec_verify(self, tokens, start_pos, slot_remap=None):
        self._st["pre"] += 0.0001
        return "v"

    def prefill_forward(self, *a, **k):
        return "p"

    def decode_forward(self, *a, **k):
        time.sleep(0.002)
        return self.propose_draft_tokens()

    def _resolve_tail(self):
        return None

    def propose_draft_tokens(self):
        time.sleep(0.001)
        return None

    def _flush_keys(self, why):
        return None

    def step(self, sp):
        """spans a verify, like the executor's execute_model: 2 ms before it, 1 ms after it"""
        time.sleep(0.002)
        out = self._spec_verify(None, sp)
        time.sleep(0.001)
        return out


def test_gaps_methods_and_batch_signature(monkeypatch):
    logs = []
    monkeypatch.setattr(HL, "ON", True)
    monkeypatch.setattr(HL, "EVERY", 4)
    monkeypatch.setattr(
        HL, "_S", dict(open=None, cur={}, depth={}, frames={}, pf=0, sig=None, recs=[], n=0, unch=0, all=0, tid=None)
    )
    g = _Gen()
    assert HL.install(g, log=logs.append)
    sp = torch.tensor([[5], [7], [-1], [9]])
    g._spec_verify(None, sp)  # first round: opens the first gap
    for i in range(4):
        g.decode_forward()  # 3 ms in the gap: decode_forward 3 ms inclusive, propose 1 ms (nested, counted under its own name)
        if i == 1:
            g.prefill_forward()  # a prefill in this gap: out of the statistics, batch not unchanged
        g._spec_verify(None, sp if i != 2 else torch.tensor([[5], [-1], [-1], [9]]))
    line = [l for l in logs if l.startswith("HOSTLOOP_TL over")][-1]
    assert "over 4 gaps (3 without prefill)" in line
    assert (
        "batch unchanged 25.0 %" in line
    )  # gap 0 same rows; gap 1 prefill; gap 2 a row left; gap 3 differs from gap 2's signature
    dec = float(line.split("a.decode_forward ")[1].split("/")[0])
    prop = float(line.split("a.propose_draft_tokens ")[1].split("/")[0])
    assert 2.9 < dec < 6.0 and 0.9 < prop < 3.0
    assert "v_pre" in line
    assert any(l.startswith("HOSTLOOP_TL prefill gaps 1:") for l in logs)


def test_call_spanning_the_verify(monkeypatch):
    logs = []
    monkeypatch.setattr(HL, "ON", True)
    monkeypatch.setattr(HL, "EVERY", 3)
    monkeypatch.setattr(
        HL, "_S", dict(open=None, cur={}, depth={}, frames={}, pf=0, sig=None, recs=[], n=0, unch=0, all=0, tid=None)
    )
    g = _Gen()
    assert HL.install(g, log=logs.append)
    HL._wrap(_Gen, "step", "x.step")
    sp = torch.tensor([[5], [7]])
    g._spec_verify(None, sp)
    for _ in range(4):
        g.step(sp)  # each gap: 1 ms after the previous verify + 2 ms before the next one
    line = [l for l in logs if l.startswith("HOSTLOOP_TL over")][-1]
    st = float(line.split("x.step ")[1].split("/")[1].split(",")[0])
    assert 2.7 < st < 4.5, line
    gap = float(line.split("gap mean ")[1].split()[0])
    assert 2.7 < gap < 5.0, line


def test_post_drafter_chain(monkeypatch):
    """The chain B2 event -> part 0 enqueued: closed only when every step was marked after a drafter wait; a prefill drops an open chain;
    a short wait counts as "not waited"; the report gives the exposed idle and each step."""
    logs = []
    monkeypatch.setattr(HL, "ON", True)
    monkeypatch.setattr(HL, "_S", dict(HL._S, log=logs.append))
    HL._TR.clear()
    HL._T.clear()

    def chain(wait_s, step_s=0.0002, skip=None):
        HL.mark("tw")
        time.sleep(wait_s)
        for k in ("ev", "rt", "sv", "r0", "eu", "p0", "p0x"):
            if k != skip:
                if k != "ev":
                    time.sleep(step_s)
                HL.mark(k)

    chain(0.002)
    chain(0.002)
    chain(0.0)  # B2 was done before the host got there
    chain(0.002, skip="sv")  # incomplete: not recorded
    HL.mark("tw")
    HL.mark("ev")
    HL._T.clear()  # (what prefill_forward does)
    HL.mark("p0x")
    assert len(HL._TR) == 3
    assert [r["waited"] for r in HL._TR] == [True, True, False]
    for r in HL._TR:
        assert 0.0011 < r["exposed"] < 0.01
    HL._report_tail()
    line = logs[-1]
    assert line.startswith("HOSTLOOP_TL tail over 3 drafter waits: host waited for B2 in 66.7 %"), line
    assert "device idle after B2" in line and "ens_use" in line and "not waited (1)" in line
    assert HL._TR == []
