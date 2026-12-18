# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_SPECSO_MASKUP (default off) and DSV41_SPECSO_RTL (instrumentation), CPU only.

* ``SpecDecoder.set_mask`` with ``cq1``: the same bytes written (whole buffer or changed shards) on command queue 1 plus an event there, taken once by
  the round; an unchanged mask writes nothing and records no event; one hardware queue, or the flag off / switched off, keeps the stock CQ 0 write.
* ``SpecRunner._round``: CQ 0 waits for that event after trace A and the mask, right before the masked sampler (trace S), and nowhere else; without an
  event the call log is the stock one.
"""


import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests import test_host1_cpu as H
from models.demos.blackhole.deepseek_v41_flash.tests import test_specso_cpu as TS
from models.demos.blackhole.deepseek_v41_flash.tt import spec_decoder as SD
from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM

ROWS, COLS, U, N, WORDS = 4, 8, 2, 6, 4040


class _MD:
    """(the real MeshDevice has no num_hw_cqs in Python: the decoder probes the queue count with an event on CQ 1)"""

    shape = (ROWS, COLS)

    def __init__(self, cqs):
        self.cqs = cqs


def _decoder(monkeypatch, log, cqs=2):
    d = SD.SpecDecoder.__new__(SD.SpecDecoder)
    d.md, d.U, d.n, d.mask_words = _MD(cqs), U, N, WORDS
    d.mask_stats = dict(calls=0, skipped=0, partial=0, full=0, shards=0, ms=0.0)
    d._mask_last, d._mask_map, d.mask_buf = None, "map", "buf"
    d._mask_devs = [f"dev{i}" for i in range(ROWS * COLS)]
    tt = SD.ttnn
    monkeypatch.setattr(tt, "from_torch", lambda t, **k: ("host", t.clone()), raising=False)

    def copy(h, dst, cq_id=None):
        log.append(("copy", dst, cq_id, h[1]))

    monkeypatch.setattr(tt, "copy_host_to_device_tensor", copy, raising=False)

    def record_event(md, cq):
        if cq >= md.cqs:
            raise RuntimeError("no such command queue")
        if "probed" not in d.__dict__:  # (the one-time queue probe is not part of the write's log)
            d.probed = True
            return "probe"
        log.append(("event", cq))
        return f"ev{cq}"

    monkeypatch.setattr(tt, "record_event", record_event, raising=False)
    return d


def _mask(seed, rows_changed=None, base=None):
    g = torch.Generator().manual_seed(seed)
    m = torch.full((ROWS * U * N, WORDS), -1, dtype=torch.int32) if base is None else base.clone()
    for r in rows_changed if rows_changed is not None else range(ROWS * U * N):
        m[r] = torch.randint(-(2**31), 2**31 - 1, (WORDS,), generator=g, dtype=torch.int64).to(torch.int32)
    return m


@pytest.mark.parametrize("upload", ["diff", "full", "part"])
def test_cq1_writes_the_same_bytes_on_queue_1(monkeypatch, upload):
    monkeypatch.setenv("DSV41_MASK_UPLOAD", upload)
    masks = [_mask(1), _mask(2, rows_changed=[0, 1]), None]
    masks[2] = masks[1].clone()  # unchanged: nothing written (diff / part)
    logs = {}
    for flag in ("0", "cq1"):
        monkeypatch.setenv("DSV41_SPECSO_MASKUP", flag)
        log = []
        d = _decoder(monkeypatch, log)
        evs = []
        for m in masks:
            d.set_mask(m)
            evs.append(d.take_mask_event())
            assert d.take_mask_event() is None  # (taken once)
        writes = [(e[1], e[3]) for e in log if e[0] == "copy"]
        cqs = {e[2] for e in log if e[0] == "copy"}
        logs[flag] = writes
        if flag == "0":
            assert cqs == {None} and evs == [None, None, None] and not any(e[0] == "event" for e in log)
        else:
            assert cqs == {1}
            assert evs[0] == "ev1" and evs[1] == "ev1"
            assert evs[2] == ("ev1" if upload == "full" else None)  # an unchanged mask writes nothing outside "full"
    assert len(logs["0"]) == len(logs["cq1"]) and all(
        a[0] == b[0] and torch.equal(a[1], b[1]) for a, b in zip(logs["0"], logs["cq1"])
    )


def test_one_queue_or_switch_off_keeps_cq0(monkeypatch, tmp_path):
    monkeypatch.setenv("DSV41_SPECSO_MASKUP", "cq1")
    log = []
    d = _decoder(monkeypatch, log, cqs=1)
    d.set_mask(_mask(3))
    assert {e[2] for e in log if e[0] == "copy"} == {None} and d.take_mask_event() is None
    sw = tmp_path / "sw"
    sw.write_text("0\n")
    monkeypatch.setenv("DSV41_SPECSO_MASKUP_SWITCH", str(sw))
    log2 = []
    d2 = _decoder(monkeypatch, log2, cqs=2)
    d2.set_mask(_mask(4))
    assert {e[2] for e in log2 if e[0] == "copy"} == {None} and d2.take_mask_event() is None
    monkeypatch.setenv("DSV41_SPECSO_MASKUP", "0")
    sw.write_text("cq1\n")
    log3 = []
    d3 = _decoder(monkeypatch, log3, cqs=2)
    d3.set_mask(_mask(5))
    assert {e[2] for e in log3 if e[0] == "copy"} == {1} and d3.take_mask_event() == "ev1"


@pytest.mark.parametrize("late", ["0", "1"])
@pytest.mark.parametrize("ev", [None, "EV"])
def test_round_waits_for_the_mask_event_before_the_sampler(monkeypatch, late, ev):
    monkeypatch.setenv("DSV41_SPLIT_LATE_PARAMS", late)
    log = []
    r = TS._masked_runner(monkeypatch, log)
    state = {"ev": ev}

    def take():
        e, state["ev"] = state["ev"], None
        return e

    r.dec.take_mask_event = take
    monkeypatch.setattr(SM.ttnn, "wait_for_event", lambda cq, e: log.append(("cqwait", cq, e)), raising=False)
    X, base = H._blocks(8, 6, 11)
    r.accept_cap = torch.tensor([99.0] * 8)
    r.grammar_packed = lambda: "packed"
    r._round(X, base, None, lazy_tail=True)
    names = [e[0] if e[0] != "exec" else f"exec:{e[1]}" for e in log]
    if ev is None:
        assert "cqwait" not in names
    else:
        assert names.count("cqwait") == 1 and log[names.index("cqwait")] == ("cqwait", 0, "EV")
        i = names.index("cqwait")
        assert names.index("exec:A") < i < names.index("SM") < names.index("exec:B1"), names
        assert names.index("mask") < i, names


def test_rtl_counts_masked_rounds(monkeypatch):
    monkeypatch.setenv("DSV41_SPLIT_LATE_PARAMS", "1")
    monkeypatch.setattr(SM, "_RTL_ON", True)
    before = SM._RTL["n"]
    log = []
    r = TS._masked_runner(monkeypatch, log)
    X, base = H._blocks(8, 6, 13)
    r.accept_cap = torch.tensor([99.0] * 8)
    r.grammar_packed = lambda: "packed"
    r._round(X, base, None, lazy_tail=True)
    assert SM._RTL["n"] == before + 1 and SM._RTL["tot"] >= SM._RTL["build"] >= 0.0
