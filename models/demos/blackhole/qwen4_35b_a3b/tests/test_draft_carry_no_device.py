# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""No-device tests of the draft-ring record carry: ``draft.carry.DraftCarry``, the ``draft=`` hook of ``prefill.records.DeviceRecordStore`` and ``prefill.draft_hook.DraftPrefillHook`` (fake drafter, torch twins).

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -q <this file>
"""

from types import SimpleNamespace

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.carry import DraftCarry
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import draft_hook as dh
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import Binding, Chunk, ChunkInputs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.records import DeviceRecordStore

H = 4


def raises(fn, exc, match=""):
    try:
        fn()
    except exc as e:
        assert match in str(e), (match, str(e))
        return
    raise AssertionError(f"expected {exc.__name__}")


class FakeDrafter:
    """4 lanes; a lane's 'ring' = {position: row} (positions >= dlen are garbage and dropped, like the real ring's invisible tail)."""

    def __init__(self, B=4):
        self.B, self.dlen, self.lo = B, np.zeros(B, np.int64), np.zeros(B, np.int64)
        self.ring = [dict() for _ in range(B)]
        self.log = []

    def alloc_record(self):
        return SimpleNamespace(dlen=0, lo=0, tensors={0: {}})

    def snapshot_lane(self, u, into=None):
        into.tensors[0] = dict(self.ring[u])
        into.dlen, into.lo = int(self.dlen[u]), int(self.lo[u])
        self.log.append(("snap", u))
        return into

    def restore_lane(self, u, rec):
        self.ring[u] = dict(rec.tensors[0])
        self.dlen[u], self.lo[u] = rec.dlen, rec.lo
        self.log.append(("restore", u))

    def start_lane(self, u, p0, record=None):
        if record is None:
            self.dlen[u] = self.lo[u] = p0
            self.ring[u] = {}
            self.log.append(("cold", u, p0))
        else:
            self.restore_lane(u, record)

    def prefill_rows(self, taps, u, p0, n_real):
        assert p0 == self.dlen[u], (p0, self.dlen[u])
        for j in range(n_real):
            self.ring[u][p0 + j] = taps[:, 0, j].clone()
        self.dlen[u] = p0 + n_real


def test_carry_roundtrip_and_cold():
    dr = FakeDrafter()
    dr.ring[1] = {i: torch.full((5, H), float(i)) for i in range(40)}
    dr.dlen[1], dr.lo[1] = 40, 0
    c = DraftCarry(dr)
    raises(lambda: c.snapshot(Binding("r", 1, 0, 0), 0), RuntimeError, "prepare")
    c.prepare(3)
    c.snapshot(Binding("r", 1, 0, 0), 2)
    raises(lambda: c.restore(Binding("r", 3, 0, 0), 1), KeyError, "slot 1")
    dr.start_lane(3, 0)
    c.restore(Binding("r", 3, 0, 0), 2)
    assert dr.dlen[3] == 40 and dr.lo[3] == 0 and sorted(dr.ring[3]) == list(range(40))
    c.cold(Binding("r", 3, 0, 0), 64)
    assert dr.dlen[3] == dr.lo[3] == 64 and not dr.ring[3]
    c.drop(2)
    raises(lambda: c.restore(Binding("r", 3, 0, 0), 2), KeyError)


def test_record_store_forwards_to_the_draft_and_is_off_by_default():
    t = lambda: SimpleNamespace(states=[SimpleNamespace(carries=[torch.zeros(2)], ple_carry=None)])  # noqa: E731
    copy = lambda s, d: d.copy_(s)  # noqa: E731
    clone = lambda x: torch.zeros_like(x)  # noqa: E731
    be = t()
    st = DeviceRecordStore(be, 2, copy=copy, clone=clone, free=lambda x: None)
    st.prepare()
    st.snapshot(Binding("r", 0, 0, 0), 1)  # no draft: nothing else happens
    dr = FakeDrafter()
    be2 = t()
    st2 = DeviceRecordStore(be2, 2, copy=copy, clone=clone, free=lambda x: None, draft=DraftCarry(dr))
    st2.prepare()
    assert ("snap", 0) in dr.log and ("restore", 0) in dr.log  # the warm-up round trip of DraftCarry.prepare
    n0 = len(dr.log)
    dr.ring[2], dr.dlen[2] = {7: torch.ones(5, H)}, 8
    st2.snapshot(Binding("r", 2, 0, 0), 1)
    dr.start_lane(0, 0)
    st2.restore(Binding("r", 0, 0, 0), 1)
    assert dr.dlen[0] == 8 and 7 in dr.ring[0] and len(dr.log) > n0


def _chunks(n, w=128):
    out, s = [], 0
    while s < n:
        nr = min(w, n - s)
        out.append(Chunk(len(out), s, nr, -(-nr // 128) * 128, s + nr >= n))
        s += nr
    return out


def _run(hook, user, n, start=0, w=128, rows=None):
    """Drive the three hook calls for a request over rows ``rows`` [5, n, H]; taps at layers 20, 24, 28, 32, 36."""
    b = Binding("r", user, 0, 0)
    for ch in _chunks(n, w):
        if ch.start < start:
            continue
        ci = ChunkInputs(ch, np.zeros(ch.n_pad, np.int64), None)
        hook.begin(ci, b)
        for k, li in enumerate((20, 24, 28, 32, 36)):
            blk = torch.zeros(1, 1, ch.n_pad, H, dtype=torch.bfloat16)
            blk[0, 0, : ch.n_real] = rows[k, ch.start : ch.end]
            hook.a(li, blk)
        hook.b(36, None)
        hook.end_chunk()


def mk(dr):
    return dh.DraftPrefillHook(dr, read_all=lambda t: t, to_device=lambda x: x, log=lambda s: None)


def test_short_prompt_fills_from_zero():
    dr = FakeDrafter()
    dr.start_lane(0, 0)
    n = 300
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    _run(mk(dr), 0, n, rows=rows)
    assert dr.dlen[0] == n and sorted(dr.ring[0]) == list(range(n))
    assert all(torch.equal(dr.ring[0][p], rows[:, p]) for p in range(n))


def test_long_prompt_keeps_the_trailing_window_cold_started():
    dr = FakeDrafter()
    dr.start_lane(1, 0)
    n = 5000
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    _run(mk(dr), 1, n, rows=rows)
    f = n - 2048
    assert ("cold", 1, f) in dr.log
    assert dr.dlen[1] == n and dr.lo[1] == f and sorted(dr.ring[1]) == list(range(f, n))
    assert all(torch.equal(dr.ring[1][p], rows[:, p]) for p in range(f, n))


def test_resume_from_a_restored_record_continues_without_cold_start():
    dr = FakeDrafter()
    n, start = 1000, 512
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    dr.ring[2] = {p: rows[:, p] for p in range(start)}  # the restored record's ring image
    dr.dlen[2] = start
    _run(mk(dr), 2, n, start=start, rows=rows)
    assert not any(e[0] == "cold" for e in dr.log)
    assert dr.dlen[2] == n and all(torch.equal(dr.ring[2][p], rows[:, p]) for p in range(n))


def test_stale_record_far_behind_is_cold_started():
    dr = FakeDrafter()
    n, start = 9000, 1024
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    dr.ring[0], dr.dlen[0] = {p: torch.zeros(5, H) for p in range(start)}, start
    _run(mk(dr), 0, n, start=start, rows=rows)
    f = n - 2048
    assert ("cold", 0, f) in dr.log and dr.lo[0] == f and dr.dlen[0] == n
    assert all(torch.equal(dr.ring[0][p], rows[:, p]) for p in range(f, n))


def test_chunk_out_of_order_and_missing_tap_are_errors():
    dr = FakeDrafter()
    h = mk(dr)
    b = Binding("r", 0, 0, 0)
    ch = Chunk(1, 128, 128, 128, False)
    h.begin(ChunkInputs(Chunk(0, 0, 128, 128, False), np.zeros(128, np.int64), None), b)
    raises(h.end_chunk, RuntimeError, "never seen")
    h2 = mk(dr)
    h2.begin(ChunkInputs(Chunk(0, 0, 128, 128, False), np.zeros(128, np.int64), None), b)
    for li in (20, 24, 28, 32, 36):
        h2.a(li, torch.zeros(1, 1, 128, H, dtype=torch.bfloat16))
    h2.end_chunk()
    raises(
        lambda: h2.begin(ChunkInputs(Chunk(2, 256, 128, 128, False), np.zeros(128, np.int64), None), b),
        RuntimeError,
        "starts at 256",
    )
