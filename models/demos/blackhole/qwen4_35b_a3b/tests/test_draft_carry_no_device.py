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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.draft_hook_chunk import DraftChunkHook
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
        self.plan = []  # (kind, p0, n_real, ng): the ring programs a fill launched, in order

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
        self.plan.append(("rows", p0, n_real, 1))

    cfg = SimpleNamespace(ring_slots=160)  # the hook clamps its slab to the ring (32 * ng <= RS)

    def prefill_slab(self, taps, u, p0, n_real, ng):
        """D-797: ``ng`` granules = 32 * ng rows of one lane in one call; the fake's ring is position-keyed, so the slab is the same
        slot writes as ``prefill_rows`` (the hook feeds the five tap slots ``[1, 1, 32 * ng, H]``, the stacked form is ``[5, 1, ., H]``).
        """
        assert p0 == self.dlen[u] and 1 <= ng <= self.cfg.ring_slots // 32, (p0, self.dlen[u], ng)
        x = torch.cat(list(taps), dim=3).reshape(1, 1, 32 * ng, len(taps), H)[0, 0].permute(1, 0, 2)
        for j in range(n_real):
            self.ring[u][p0 + j] = x[:, j].clone()
        self.dlen[u] = p0 + n_real
        self.plan.append(("slab", p0, n_real, ng))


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
            hook.a(li, blk)  # the pre-gather block (one device's rows); ``g`` reads the AG seam's result
            hook.g(li, blk)  # every device holds ALL rows there: the same block for the harness
        hook.b(36, None)
        hook.end_chunk()


def mk(dr):
    return dh.DraftPrefillHook(dr, read_all=lambda t: t, to_device=lambda x: x, log=lambda s: None)


def mk_dev(dr, window=dh.WINDOW):
    """D-800 twin of ``mk``: the taps stay device tensors; ``dev_slice`` is ``ttnn.slice`` on the model (a torch row copy here)."""
    h = DraftChunkHook(
        dr,
        read_all=None,
        to_device=lambda x: x,
        window=window,
        log=lambda s: None,
        dev_slice=lambda t, r0, rows: t[:, :, r0 : r0 + rows].clone(),
        dev_free=lambda t: None,
    )
    h.stack = lambda taps: torch.cat(list(taps), dim=0)  # SLAB=32: the [5, 1, 32, H] form prefill_rows takes
    return h


def mk_chunk(dr, window=dh.WINDOW):
    """The host path of the served hook (per-chunk appends), the reference the device-tap path must match."""
    return DraftChunkHook(dr, read_all=lambda t: t, to_device=lambda x: x, window=window, log=lambda s: None)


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


def test_gathered_tap_read_is_the_pre_gather_concat():
    """D-799: the ``ag`` seam's result holds ALL rows on every device (the K shards concatenated), so ONE device's read is the same block the
    pre-gather path assembles from K reads -- the ring must be identical, at a quarter of the transfer (42 MB -> 10.5 MB per 2048-row chunk).
    """
    K, n = 4, 3000
    rows = torch.randn(5, n, H).to(torch.bfloat16)

    def shards(t):  # what device d's PRE-gather block holds: rows [d*m, (d+1)*m) of the chunk
        m = t.shape[2] // K
        return [t[:, :, d * m : (d + 1) * m] for d in range(K)]

    pre, gat = FakeDrafter(), FakeDrafter()
    pre.start_lane(0, 0)
    gat.start_lane(0, 0)
    host = dh.DraftPrefillHook(
        pre, read_all=lambda t: torch.cat(shards(t), dim=2), to_device=lambda x: x, log=lambda s: None
    )
    one = dh.DraftPrefillHook(gat, read_all=None, to_device=lambda x: x, log=lambda s: None, read_one=lambda t: t)
    assert not host.gathered and one.gathered
    _run(host, 0, n, rows=rows)
    _run(one, 0, n, rows=rows)
    f = n - 2048
    assert sorted(pre.ring[0]) == sorted(gat.ring[0]) == list(range(f, n)), (
        sorted(pre.ring[0])[:3],
        sorted(gat.ring[0])[:3],
    )
    assert all(torch.equal(pre.ring[0][p], gat.ring[0][p]) for p in range(f, n))
    assert pre.dlen[0] == gat.dlen[0] == n and pre.lo[0] == gat.lo[0] == f


def _plan_covers(plan, n):
    """The plan's windows are contiguous and end exactly at ``n``."""
    pos = plan[0][1] if plan else n
    for _, p0, nr, _ng in plan:
        if p0 != pos:
            return False
        pos += nr
    return pos == n


def test_device_taps_fill_the_ring_like_the_host_path(monkeypatch):
    """D-800: the same taps kept on the device (``ttnn.slice`` views of the ``ag`` seam result: no read, no host window, no upload) must write
    the SAME ring rows at the same positions as the served host path, for a short prompt, a long one (the window cuts the chunk), a resumed
    record, a chunk wider than the window and a single chunk whose window start is NOT tile aligned."""
    cases = [
        (300, 0, 128, 2048),
        (5000, 0, 128, 2048),
        (9000, 1024, 128, 2048),
        (4096, 0, 4096, 2048),
        (2100, 0, 4096, 2048),
        (5000, 0, 8192, 2048),
    ]
    for slab in (512, 32):
        monkeypatch.setenv(dh.SLAB_ENV, str(slab))
        for n, start, w, window in cases:
            rows = torch.randn(5, n, H).to(torch.bfloat16)
            host, dev = FakeDrafter(), FakeDrafter()
            if start:
                for d in (host, dev):
                    d.ring[0], d.dlen[0] = {p: rows[:, p] for p in range(start)}, start
            _run(mk_chunk(host, window=window), 0, n, start=start, w=w, rows=rows)
            _run(mk_dev(dev, window=window), 0, n, start=start, w=w, rows=rows)
            tag = (slab, n, start, w)
            assert host.dlen[0] == dev.dlen[0] == n, (tag, host.dlen[0], dev.dlen[0])
            assert dev.lo[0] % 32 == 0 and 0 <= host.lo[0] - dev.lo[0] < 32, (tag, host.lo[0], dev.lo[0])
            assert set(dev.ring[0]) - set(host.ring[0]) <= set(range(int(dev.lo[0]), int(host.lo[0]))), tag
            assert all(torch.equal(dev.ring[0][p], v) for p, v in host.ring[0].items()), tag
            assert all(torch.equal(dev.ring[0][p], rows[:, p]) for p in dev.ring[0]), tag
            assert _plan_covers(host.plan, n) and _plan_covers(dev.plan, n), (tag, host.plan, dev.plan)
            assert len(dev.plan) - len(host.plan) in (0, 1), (tag, host.plan, dev.plan)


def test_device_tap_span_is_cut_to_the_window(monkeypatch):
    """D-800: a chunk wider than the window keeps only ``[round32(n - window), ceil32(n))`` of its taps on the device (the rows the ring can
    still use), and ``lo`` is a FILLED slot: the cold start is the tile row below ``n - window``, never an empty one."""
    monkeypatch.setenv(dh.SLAB_ENV, "512")
    n, window = 5000, 2048
    rows = torch.randn(5, n, H).to(torch.bfloat16)
    dr, spans = FakeDrafter(), []
    h = mk_dev(dr, window=window)
    inner = h.dev_slice
    h.dev_slice = lambda t, r0, cnt: (spans.append((r0, cnt)), inner(t, r0, cnt))[1]
    _run(h, 0, n, w=8192, rows=rows)
    assert spans[:5] == [(2944, 2080)] * 5, spans[
        :6
    ]  # 5000 - 2048 = 2952 -> 2944; ceil32(5000) = 5024: one clone per tap
    assert spans[5:] == [(160 * k, 160) for k in range(13) for _ in range(5)], spans[
        5:
    ]  # the ring's slabs are views of that clone (slab clamped to RS/32 = 5 x 32), one view per tap
    assert dr.lo[0] == 2944 and dr.dlen[0] == n, (dr.lo[0], dr.dlen[0])
    assert sorted(dr.ring[0]) == list(range(2944, n))
    assert all(torch.equal(dr.ring[0][p], rows[:, p]) for p in range(2944, n))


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
