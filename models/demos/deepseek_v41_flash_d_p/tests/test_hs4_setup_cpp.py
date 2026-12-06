# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): HS.4's one-call host setup (HOST_SETUP_CPP=on: tt/model.TtDS41Model._setup_plan ->
tt/ids_read.PendingIds.start_setup -> tt/csrc/engram_host.cpp chunk_setup) makes the old path's bytes: the un-shuffle
map, the natural-order ids, the slots' id history, every engram layer's tail before the chunk and the tail it leaves
(each slot's from now on), and the first engram layer's staged TILE rows. The old path: take_engram_tail / note_tail,
adapter._pending_ids' map (AttentionGeometry.server_rows) or packed_device._nat_from_rows' (desc.model_ids), and
_chain_plan + PendingIds.start. Single chunks (the engine's window, the slot's history; fresh, continued, padded,
resumed starts) and glued chunks (1-8 segments, fresh and continued, short last segments). The read's wait is the
device's (tested on the model); here the chain runs with no wait.

    python_env/bin/python -m pytest --noconftest -q models/demos/deepseek_v41_flash_d_p/tests/test_hs4_setup_cpp.py
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.deepseek_v41_flash_d_p.tests.test_ids_chain_cpp import _setup, _tile_rows

CHUNK, SP, CHIPS, PAD = 8192, 8, 32, 0xFFFFFFFF
W = CHUNK // SP
LAYERS = (1, 15)  # (two engram layers sharing one hasher, as the checkpoint's)


class _Rows:
    def __init__(self, hs, packed, outs):
        self.hasher, self._packed, self.packed, self.outs = hs, packed, packed, outs

    def new_tail(self):
        return self.hasher.new_tail()

    def upload_pieces(self, n, single=False):
        return 1

    def chain_stage(self, n, p):  # (made once, as TtEngramRows.chain_stage's cache)
        if getattr(self, "_tiles", None) is None:
            self._tiles = _tile_rows(self.outs, n // CHIPS)
        return ("host", self._tiles)


def _model(hs, packed, outs):
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model

    m = SimpleNamespace()
    m.engram = {i: _Rows(hs, packed, outs) for i in LAYERS}
    m._engram_full = {i: None for i in LAYERS}
    m._ids_pending = None
    m._hide_threads = 8
    m._chain_plan = lambda *a, **k: TtDS41Model._chain_plan(m, *a, **k)
    m._setup_plan = lambda *a, **k: TtDS41Model._setup_plan(m, *a, **k)
    return m


def _state(m, seed, max_seq=1 << 20):
    from models.demos.deepseek_v41_flash_d_p.tt.model import DS41DeviceState

    st = DS41DeviceState.__new__(DS41DeviceState)
    st.model, st.max_seq, st.history = m, max_seq, None
    g = torch.Generator().manual_seed(seed)
    st.ensure_history()[:] = torch.randint(0, 129_280, (max_seq,), generator=g)
    st.tail = {i: torch.randint(0, 1000, (3,), generator=g) for i in LAYERS}  # (a stale tail: must be replaced)
    return st


def _pending(rows_addr, src, keep):
    from models.demos.deepseek_v41_flash_d_p.tt.ids_read import PendingIds

    p = PendingIds.__new__(PendingIds)
    p._hs, p._ev, p._bufs = keep, None, []
    p.rows, p.w, p.pad, p._sp = rows_addr, W, PAD, SP
    p.src_ready = src is not None
    p.src = src if src is not None else torch.empty(CHUNK, dtype=torch.int64)
    p.nat = torch.empty(CHUNK, dtype=torch.int64)
    p._wait, p._chain, p._lock = (0, 0), None, threading.Lock()
    return p


def _server_rows(start):
    """AttentionGeometry.server_rows (tt/attention.py)."""
    intra, c_start = start % W, (start // W) % SP
    j = torch.arange(W)
    out = []
    for r in range(SP):
        k = (r - c_start) % SP
        out.append(torch.where(j < W - intra, j, CHUNK - W + j) if k == 0 else k * W - intra + j)
    return torch.stack(out)


def _engine_rows(flat):
    """Column 0's read buffers (uint32, W ids + 4 header words a row) holding the engine's flat order."""
    rows = [np.zeros(W + 4, dtype=np.uint32) for _ in range(SP)]
    for r in range(SP):
        rows[r][:W] = flat[r * W : (r + 1) * W].numpy().astype(np.uint32)
        rows[r][W:] = 0xDEADBEEF
    return rows, np.array([x.ctypes.data for x in rows], dtype=np.uint64)


def _outs():
    return tuple(np.full((CHUNK // CHIPS) * 6528, 0xCD, dtype=np.uint8) for _ in range(CHIPS))


def _compare(m_off, m_on, plan_off, plan_on, p_off, p_on, states_off, states_on, outs_off, outs_on):
    t_off, t_on = p_off.wait(), p_on.wait()
    assert set(t_on) == set(t_off)
    assert torch.equal(p_on.src, p_off.src), "map"
    assert torch.equal(p_on.nat, p_off.nat), "ids"
    assert set(plan_on["tails"]) == set(plan_off["tails"])
    for key, (o, n) in plan_off["tails"].items():
        o2, n2 = plan_on["tails"][key]
        assert torch.equal(o, o2) and torch.equal(n, n2), (key, o, o2, n, n2)
        assert o2.is_contiguous() and n2.is_contiguous() and o2.dtype == n2.dtype == torch.int64
    for a, b in zip(states_off, states_on):
        assert torch.equal(a.history, b.history), "history"
        for i in LAYERS:
            assert torch.equal(a.tail[i], b.tail[i]), ("slot tail", i)
    for k in ("first", "host", "pieces"):
        assert plan_on[k] == plan_off[k], k
    assert plan_on["ids"] is p_on.nat
    assert all(np.array_equal(a, b) for a, b in zip(outs_off, outs_on)), "staged rows"
    assert m_on._ids_pending is p_on and m_off._ids_pending is p_off


@pytest.mark.parametrize("window", [True, False])
@pytest.mark.parametrize("start,valid", [(0, CHUNK), (8192, CHUNK), (131072 + 1536, CHUNK - 333), (524288 + 32, 2)])
def test_single_setup_equals_python(window, start, valid):
    hs, _ids, packed, _tails, _buf = _setup(11)
    outs_off, outs_on = _outs(), _outs()
    m_off, m_on = _model(hs, packed, outs_off), _model(hs, packed, outs_on)
    st_off, st_on = _state(m_off, 5), _state(m_on, 5)
    g = torch.Generator().manual_seed(start + valid)
    nat_want = torch.full((CHUNK,), PAD, dtype=torch.int64)
    nat_want[:valid] = torch.randint(0, 129_280, (valid,), generator=g)
    flat = nat_want[_server_rows(start).reshape(-1)]  # (the engine's order: read r W + j holds natural row d)
    rows, addr = _engine_rows(flat)
    prev = None
    if window:
        prev = [int(st_off.history[p]) if p >= 0 else PAD for p in range(start - 3, start)]
        prev[0] = PAD if start == 8192 else prev[0]  # (a window with a pad id in it)
    # old path (adapter._run, IDS_READ_ASYNC=on, HOST_SETUP_CPP=off)
    src = torch.empty(CHUNK, dtype=torch.int64)
    src[_server_rows(start).reshape(-1)] = torch.arange(SP * W, dtype=torch.int64)
    src[valid:] = -1
    p_off = _pending(addr, src, [rows])
    notes = ()
    if prev is not None:
        st_off.take_engram_tail(prev)
    else:
        st_off.note_tail(start)
        notes = [(st_off, 0, valid, start)]
    plan_off = m_off._chain_plan(p_off, [(0, 0, None, st_off, start)], notes, single=True)
    # new path (one C++ call)
    p_on = _pending(addr, None, [rows])
    mode, note = ("window", 0) if prev is not None else ("history", 1)
    plan_on = m_on._setup_plan(
        p_on, [(0, 0, valid, -1, mode, st_on, start, prev, note, 0)], single=True, src_geo=(0, start, valid)
    )
    _compare(m_off, m_on, plan_off, plan_on, p_off, p_on, [st_off], [st_on], outs_off, outs_on)
    if prev is None:
        assert torch.equal(st_on.history[start : start + valid], nat_want[:valid])


@pytest.mark.parametrize(
    "segs",
    [
        [(0, 8192, 8192)],
        [(0, 2048, 2048), (8192, 2048, 2000), (64, 2048, 2048), (131072, 2048, 32)],
        [(1024 * k * 7, 1024, 1024 - 96 * (k == 7)) for k in range(8)],
        [(256, 1792, 1792), (0, 1792, 1700), (524288, 1792, 1792), (2048, 1792, 1)],
    ],
)
def test_glued_setup_equals_python(segs):
    """segs: (start, chip-aligned rows, computed rows) per segment, each its own slot."""
    hs, _ids, packed, _tails, _buf = _setup(12)
    outs_off, outs_on = _outs(), _outs()
    m_off, m_on = _model(hs, packed, outs_off), _model(hs, packed, outs_on)
    sts_off = [_state(m_off, 100 + k) for k in range(len(segs))]
    sts_on = [_state(m_on, 100 + k) for k in range(len(segs))]
    align = CHUNK // CHIPS
    offs, off = [], 0
    for _start, n, _v in segs:
        offs.append(off)
        off += -(-n // align) * align
    assert off <= CHUNK
    g = torch.Generator().manual_seed(len(segs))
    flat = torch.full((CHUNK,), PAD, dtype=torch.int64)  # (engine row = model row on chip-aligned lanes)
    for (start, n, v), o in zip(segs, offs):
        flat[o : o + v] = torch.randint(0, 129_280, (v,), generator=g)
    rows, addr = _engine_rows(flat)
    # old path (begin_packed, HOST_SETUP_CPP=off): desc.model_ids of the reads' flat indices, note_tail, _chain_plan
    src = torch.full((CHUNK,), -1, dtype=torch.int64)
    for (start, n, v), o in zip(segs, offs):
        src[o : o + v] = torch.arange(o, o + v)
    p_off = _pending(addr, src, [rows])
    items, hist = [], []
    for k, ((start, n, v), o) in enumerate(zip(segs, offs)):
        sts_off[k].note_tail(start)
        hist.append((sts_off[k], o, v, start))
        items.append((k, o, v, sts_off[k], start))
    plan_off = m_off._chain_plan(p_off, items, hist, single=False)
    # new path
    p_on = _pending(addr, None, [rows])
    items_on = [
        (k, o, v, v, "history", sts_on[k], start, None, 1, o) for k, ((start, n, v), o) in enumerate(zip(segs, offs))
    ]
    plan_on = m_on._setup_plan(p_on, items_on, single=False, src_geo=(1, 0, 0))
    _compare(m_off, m_on, plan_off, plan_on, p_off, p_on, sts_off, sts_on, outs_off, outs_on)


def test_bad_window_id_refused():
    hs, _ids, packed, _tails, _buf = _setup(13)
    m = _model(hs, packed, _outs())
    st = _state(m, 1)
    rows, addr = _engine_rows(torch.zeros(CHUNK, dtype=torch.int64))
    p = _pending(addr, None, [rows])
    try:  # (CPU, --noconftest: no expect_error fixture here)
        m._setup_plan(
            p, [(0, 0, CHUNK, -1, "window", st, 8192, [5, 6, 10**7], 0, 0)], single=True, src_geo=(0, 8192, CHUNK)
        )
        raised = None
    except AssertionError as e:
        raised = str(e)
    assert raised is not None and "outside the vocabulary" in raised, raised
    p.src_ready = True  # (nothing started: let __del__ pass)


def test_setup_cost_vs_python():
    """(informative) host us of the setup a chunk: Python (the old calls) vs the one C++ call, 8 segments."""
    import time

    hs, _ids, packed, _tails, _buf = _setup(14)
    outs = _outs()
    m = _model(hs, packed, outs)
    segs = [(8192 * (k + 1), 1024, 1024) for k in range(8)]
    sts = [_state(m, 200 + k) for k in range(8)]
    rows, addr = _engine_rows(torch.zeros(CHUNK, dtype=torch.int64))
    t_py, t_cpp = [], []
    for _ in range(30):
        p = _pending(addr, torch.arange(CHUNK, dtype=torch.int64), [rows])
        t0 = time.perf_counter()
        items, hist = [], []
        for k, (start, n, v) in enumerate(segs):
            sts[k].note_tail(start)
            hist.append((sts[k], 1024 * k, v, start))
            items.append((k, 1024 * k, v, sts[k], start))
        m._chain_plan(p, items, hist, single=False)
        t_py.append(time.perf_counter() - t0)
        p.wait()
        p = _pending(addr, None, [rows])
        t0 = time.perf_counter()
        m._setup_plan(
            p,
            [(k, 1024 * k, v, v, "history", sts[k], start, None, 1, 1024 * k) for k, (start, n, v) in enumerate(segs)],
            single=False,
            src_geo=(1, 0, 0),
        )
        t_cpp.append(time.perf_counter() - t0)
        p.wait()
    print(f"HS4 setup 8 segments: python {np.median(t_py) * 1e6:.0f} us, cpp {np.median(t_cpp) * 1e6:.0f} us")
