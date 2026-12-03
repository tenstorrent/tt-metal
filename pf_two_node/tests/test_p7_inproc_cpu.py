"""CPU test of pf_two_node/p7_inproc.PInProc.prefill's sequencing with a fake runtime / reader (no device): the REAL ZcExporter's frames, fed to the D
side's tt/p7_handoff.LocalSink, give a complete, digest-verified state at cap whose pages / key columns / halos are the fake slabs' rows.
    PYTHONPATH=<tree> pytest --noconftest pf_two_node/tests/test_p7_inproc_cpu.py"""
import sys
import types

import numpy as np
import pytest
import torch


class _FakeWin:
    def __init__(self, L):
        self.L = L

    def ring_host(self, n):
        # slot p % 128 holds a value derived from (layer, position)
        r = torch.zeros(128, 512)
        for p in range(max(0, n - 128), n):
            r[p % 128] = (self.L + 1) * 0.001 * ((p % 97) + 1)
        return r


class _FakeRuntime:
    def __init__(self):
        self.calls = []

    def prefill_chunk(self, inp, kv, slot_id, actual_start, actual_end, request_id, last, global_write_start, req_ids):
        self.calls.append((actual_start, actual_end, last))

    def state(self, kv, slot):
        return types.SimpleNamespace(window={L: _FakeWin(L) for L in range(40)})


def _rows(L, lo, hi, r, w, seed):
    g = torch.Generator().manual_seed(seed * 1000 + L * 7 + lo)
    return torch.randn((hi - lo) // r, w, generator=g)


class _FakeReader:
    """finalize -> {cfg: bytes}: latents bf16 [rows, 512] and keys uint8 [rows, 192] of rows [lo, ce) // ratio (the serve loop's TtnnReader format)"""

    RATIO = {2: 2, 8: 2, 14: 2, 20: 1}
    LAT = {2: 1, 8: 1, 14: 1, 20: 3}
    KEY = {2: 2, 8: 2, 14: 2, 20: 4}

    def start_layer(self, L, lo, ce, lbc, chunk, snap, defer_read=False):
        return (L, lo, ce)

    def finalize(self, h, chunk, free=True):
        L, lo, ce = h
        r = self.RATIO[L]
        lat = _rows(L, lo, ce, r, 512, 1).to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
        key = (_rows(L, lo, ce, r, 192, 2).abs() * 10).clamp(0, 120).to(torch.uint8).numpy().tobytes()
        return {self.LAT[L]: lat, self.KEY[L]: key}

    def release(self, h):
        pass

    def issue_reads(self, h, cq):
        pass


@pytest.fixture
def fakes(monkeypatch):
    ttnn = types.ModuleType("ttnn")
    ttnn.deallocate = lambda t: None
    ttnn.synchronize_device = lambda md: None
    ttnn.record_event = lambda md, cq: object()
    ttnn.wait_for_event = lambda cq, ev: None
    ttnn.event_synchronize = lambda ev: None
    C = types.ModuleType("caches")
    C.payload_tensor = lambda md, p: p
    R = types.ModuleType("server_rules")
    R.server_payload = lambda ids, lo, hi, chunk, sp: (lo, hi)
    base = "models.demos.deepseek_v41_flash_d_p.tests.bringup.contract"
    contract = types.ModuleType(base)
    contract.caches, contract.server_rules = C, R
    monkeypatch.setitem(sys.modules, base, contract)
    monkeypatch.setitem(sys.modules, base + ".caches", C)
    monkeypatch.setitem(sys.modules, base + ".server_rules", R)
    return ttnn


@pytest.mark.parametrize("n_ids, cap", [(15785 + 1, 12800), (5121, 5120), (30000, 26624)])
def test_prefill_state_complete(fakes, n_ids, cap):
    from models.demos.blackhole.deepseek_v41_flash.tt import p7_handoff as H
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC
    from pf_two_node import p_plan as PL
    from pf_two_node.p7_inproc import PInProc

    P = PInProc.__new__(PInProc)
    P.ttnn, P.md, P.log, P.chunk, P.sp = fakes, None, print, 5120, 8
    P.runtime, P.kv, P.trs, P.n_layers = _FakeRuntime(), None, [_FakeReader()], 40
    P.model = types.SimpleNamespace(
        skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32)
    )  # (DECODER_SKIP=decode's rule: no tail limit)
    geom = ZC.default_geometry(users_per_row=2, cols=8, ring_rows=128)
    sink = H.LocalSink(geom)
    ids = np.arange(n_ids)
    tm = P.prefill(7400, ids, cap, sink.send, geom)
    st = sink.state(7400)
    assert int(st.n_tokens) == cap and st.pages.shape[0] == cap // 128
    # every planned chunk ran, in order, covering [0, cap)
    cov = [(a, b) for a, b, _ in P.runtime.calls]
    assert cov[0][0] == 0 and max(b for _, b in cov) == cap
    assert all(cov[i][1] >= cov[i + 1][0] for i in range(len(cov) - 1))
    # halos = ring_host(cap) in position order
    for L in (0, 19, 39):
        h = torch.from_numpy(st.halo[L].astype(np.int16)).view(torch.bfloat16).float()
        want = _FakeWin(L).ring_host(cap).to(torch.bfloat16).float()
        for i, p in enumerate(range(cap - 128, cap)):
            assert torch.equal(h[i], want[p % 128])
    assert tm["chunks"] == len(cov)


@pytest.mark.parametrize("cap", [512, 5120, 12800, 11776, 25088, 186368, 1044480 - 512])
def test_plan_is_gapfree_and_64_aligned(cap):
    """device bug (pdec1, 12-02): decode's last_start = cap - 32 made a boundary at 32 mod 64; the runtime then skipped [cap - 64, cap - 32)"""
    from pf_two_node.p7_inproc import PInProc

    P = PInProc.__new__(PInProc)
    P.chunk = 5120
    for mode, ls in (
        ("decode", lambda e, *a: max(0, (e - 1) // 32 * 32)),
        ("exact", lambda e, *a: max(0, min(e - 2688, e - 2668) // 32 * 32)),
        ("other", lambda e, *a: max(0, (e - 1) // 32 * 32)),
    ):
        P.model = types.SimpleNamespace(last_start=ls, skip_mode=mode)
        ch = P.plan(cap)
        assert ch[0][0] == 0 and ch[-1][1] == cap
        assert all(a[1] == b[0] for a, b in zip(ch, ch[1:]))
        assert all(lo % 64 == 0 for lo, _, _ in ch) and all(hi - lo <= 5120 for lo, hi, _ in ch)


def test_decode_21_layers_windows(fakes, monkeypatch):
    """P-in-rel7 builds layers 0-20 only (DECODER_SKIP=decode): halos of layers 0-19 come from P, 20-39 are zero, the state stays complete"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p7_handoff as H
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC
    from pf_two_node.p7_inproc import PInProc

    monkeypatch.setenv("DS41_DECODER_SKIP", "decode")
    P = PInProc.__new__(PInProc)
    P.ttnn, P.md, P.log, P.chunk, P.sp = fakes, None, print, 5120, 4
    P.runtime, P.kv, P.trs, P.n_layers = _FakeRuntime(), None, [_FakeReader()], 21
    P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
    geom = ZC.default_geometry(users_per_row=2, cols=8, ring_rows=128)
    sink = H.LocalSink(geom)
    P.prefill(7401, np.arange(12801), 12800, sink.send, geom)
    st = sink.state(7401)
    assert all(st.halo[L].any() for L in range(20)) and not any(st.halo[L].any() for L in range(20, 40))


@pytest.mark.parametrize("n_ids, cap", [(15785 + 1, 12800), (30000, 26624)])
def test_async_equals_sync(fakes, monkeypatch, n_ids, cap):
    """P7_P_ASYNC=1 (worker-thread export) gives the same verified state as the synchronous path"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p7_handoff as H
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC
    from pf_two_node.p7_inproc import PInProc

    geom = ZC.default_geometry(users_per_row=2, cols=8, ring_rows=128)
    states = []
    for mode in ("0", "1"):
        monkeypatch.setenv("P7_P_ASYNC", mode)
        P = PInProc.__new__(PInProc)
        P.ttnn, P.md, P.log, P.chunk, P.sp = fakes, None, print, 5120, 8
        P.runtime, P.kv, P.trs, P.n_layers = _FakeRuntime(), None, [_FakeReader()], 40
        P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
        sink = H.LocalSink(geom)
        P.prefill(7400, np.arange(n_ids), cap, sink.send, geom)
        states.append(sink.state(7400))
    a, b = states
    assert np.array_equal(a.pages, b.pages) and all(np.array_equal(a.halo[L], b.halo[L]) for L in a.halo)
    assert all(all(np.array_equal(x, y) for x, y in zip(a.keys[L], b.keys[L])) for L in a.keys)


class _FakeDev:
    """P1D S1 stand-in for p7_devhandoff.DevPages: records the chunk ranges it was asked to scatter"""

    def __init__(self, windows_on=False, keys_on=False):
        self.calls = []
        self.windows_on = windows_on
        self.keys_on = keys_on
        self.win = None
        self.built = 0

    def build_keys(self):
        self.built += 1

    def take_windows(self, carries, tables=None):
        self.win = carries

    def chunk_rows(self, lo, ce):
        self.calls.append((lo, ce))


@pytest.mark.parametrize("n_ids, cap", [(15785 + 1, 12800), (5121, 5120)])
def test_dev_pages_state(fakes, n_ids, cap):
    """P7_DEVPAGES (P1D S1): with a device page writer the exporter sends no PAGE records, D's assembler expects none (begin dev_pages), the verified state
    has zero pages, and its key columns / halos / rings equal the ZC path's; the writer saw every chunk once, in order, ending at cap
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p7_handoff as H
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC
    from pf_two_node.p7_inproc import PInProc

    geom = ZC.default_geometry(users_per_row=2, cols=8, ring_rows=128)
    out = {}
    for mode in ("zc", "dev"):
        P = PInProc.__new__(PInProc)
        P.ttnn, P.md, P.log, P.chunk, P.sp = fakes, None, print, 5120, 8
        P.runtime, P.kv, P.trs, P.n_layers = _FakeRuntime(), None, [_FakeReader()], 40
        P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
        sink = H.LocalSink(geom)
        dev = _FakeDev() if mode == "dev" else None
        P.prefill(7402, np.arange(n_ids), cap, sink.send, geom, dev=dev)
        out[mode] = (sink.state(7402), dev)
    zc, (dv, fd) = out["zc"][0], out["dev"]
    assert zc.pages.shape[0] == cap // 128 and dv.pages.shape[0] == 0
    assert fd.calls[0][0] == 0 and fd.calls[-1][1] == cap and all(a[1] == b[0] for a, b in zip(fd.calls, fd.calls[1:]))
    for L in range(40):
        assert np.array_equal(zc.halo[L], dv.halo[L]) and np.array_equal(zc.ring[L], dv.ring[L])
    assert set(zc.keys) == set(dv.keys) and all(np.array_equal(zc.keys[k], dv.keys[k]) for k in zc.keys)


class _FakeWinCarry(_FakeWin):
    def carry(self, start):
        return ("carry", self.L, start)


def test_dev_windows_state(fakes):
    """P7_DEVWIN (P1D S1c): with device windows the exporter sends no HALO / RING records, the assembler expects none, and the writer receives P's
    carry(cap) of layers 0..19 (decode skip) for D's halos + rings"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p7_handoff as H
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC
    from pf_two_node.p7_inproc import PInProc

    import os

    os.environ["DS41_DECODER_SKIP"] = "decode"
    try:
        geom = ZC.default_geometry(users_per_row=2, cols=8, ring_rows=128)
        P = PInProc.__new__(PInProc)
        P.ttnn, P.md, P.log, P.chunk, P.sp = fakes, None, print, 5120, 8
        rt = _FakeRuntime()
        rt.state = lambda kv, slot: types.SimpleNamespace(window={L: _FakeWinCarry(L) for L in range(40)})
        P.runtime, P.kv, P.trs, P.n_layers = rt, None, [_FakeReader()], 21
        P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
        sink = H.LocalSink(geom)
        dev = _FakeDev(windows_on=True)
        P.prefill(7403, np.arange(12801), 12800, sink.send, geom, dev=dev)
        st = sink.state(7403)
    finally:
        del os.environ["DS41_DECODER_SKIP"]
    assert st.pages.shape[0] == 0 and not st.halo and not st.ring and st.keys
    assert sorted(dev.win) == list(range(20)) and all(dev.win[L] == ("carry", L, 12800) for L in range(20))


def test_dev_keys_state(fakes):
    """P7_DEVKEYS (P1D S1b): no per-chunk read-backs at all, no KEYCOL records, the assembler expects none, and the writer builds the key slabs once
    after the last chunk"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p7_handoff as H
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC
    from pf_two_node.p7_inproc import PInProc

    class _NoRead(_FakeReader):
        def start_layer(self, *a, **k):
            raise AssertionError("P7_DEVKEYS: no read-back expected")

    geom = ZC.default_geometry(users_per_row=2, cols=8, ring_rows=128)
    P = PInProc.__new__(PInProc)
    P.ttnn, P.md, P.log, P.chunk, P.sp = fakes, None, print, 5120, 8
    P.runtime, P.kv, P.trs, P.n_layers = _FakeRuntime(), None, [_NoRead()], 40
    P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
    sink = H.LocalSink(geom)
    dev = _FakeDev(keys_on=True)
    P.prefill(7404, np.arange(15786), 12800, sink.send, geom, dev=dev)
    st = sink.state(7404)
    assert st.pages.shape[0] == 0 and not st.keys and dev.built == 1 and dev.calls[-1][1] == 12800


def test_t1_zone_chunks(fakes):
    """P7_T1 (P1D T1): P computes to n (not 512-aligned), the chunks reaching past the zone start p0 run last=True with the adapter's t1 flags set and
    hand their layer-20 output to the writer (t1_take); the earlier chunks stay not-last"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p7_handoff as H
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC
    from pf_two_node.p7_inproc import PInProc

    class _RT(_FakeRuntime):
        def prefill_chunk(
            self, inp, kv, slot_id, actual_start, actual_end, request_id, last, global_write_start, req_ids
        ):
            super().prefill_chunk(
                inp, kv, slot_id, actual_start, actual_end, request_id, last, global_write_start, req_ids
            )
            if getattr(self, "keep_last_out", False):
                assert getattr(self, "t1_last", False)
                self.last_out = ("h", actual_start, actual_end)

    class _Dev(_FakeDev):
        def __init__(self):
            super().__init__(keys_on=True)
            self.t1_p0, self.taken = None, []

        def t1_take(self, lo, hi, h):
            self.taken.append((lo, hi, h))

    geom = ZC.default_geometry(users_per_row=2, cols=8, ring_rows=128)
    P = PInProc.__new__(PInProc)
    P.ttnn, P.md, P.log, P.chunk, P.sp = fakes, None, print, 5120, 4
    rt = _RT()
    P.runtime, P.kv, P.trs, P.n_layers = rt, None, [_FakeReader()], 21
    P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
    sink = H.LocalSink(geom)
    dev = _Dev()
    n = 12345
    dev.t1_p0 = (n - 2560) // 512 * 512  # 9728: inside the 2nd chunk [5120, 10240)
    P.prefill(7405, np.arange(n), n, sink.send, geom, dev=dev)
    sink.state(7405)
    assert [(a, b) for a, b, _ in rt.calls] == [(0, 5120), (5120, 10240), (10240, n)]
    assert [c[2] for c in rt.calls] == [False, True, True]
    assert [(lo, hi) for lo, hi, _ in dev.taken] == [(5120, 10240), (10240, n)] and dev.taken[0][2] == (
        "h",
        5120,
        10240,
    )
    assert not rt.t1_last and not rt.keep_last_out
