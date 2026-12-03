# SPDX-License-Identifier: Apache-2.0
"""CPU-only control, writer and restore tests (run with --noconftest)."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
import torch
from dnij_t0_common import CHUNK, D28, L30, M29, WIN, golden, stub, ttnn
from dnij_two_turn import two_turn
from test_dnij_port_t0 import FakeWindow, make_shim

RING = 192  # tt/attention.RING (the window ring's rows)


def ring_host(rows, p0, dtype=torch.float32):
    """tt/attention.TtWindowCache.ring_upload_rows' arrangement (the oracle for the bulk restore's window pieces)."""
    n = rows.shape[0]
    b = -(-(p0 + n) // 32) * 32
    lo, hi = max(p0, b - RING), b
    host = torch.zeros(RING, 512, dtype=dtype)
    for q in range(lo, hi, 32):
        m = max(0, min(32, p0 + n - q))
        host[q % RING : q % RING + m] = rows[q - p0 : q - p0 + m].to(dtype)
    return host


@pytest.fixture(autouse=True, params=["1", "0"], ids=["bulk", "per_piece"])
def restore_path(request, monkeypatch):
    """Every test on the bulk restore (DS41F-0183, one batch + slices) and on the old per-piece upload."""
    monkeypatch.setenv("DNIJ_RESTORE_BULK", request.param)
    return request.param


def build(monkeypatch, budget=64):
    monkeypatch.setenv("DNIJ_HOST_PREFIX_MIB", str(budget))
    shim, inner, kv, acks = make_shim(users=1)
    inner._host_ids = lambda inp, start, end: inp.t.flatten().long()

    # FakeWindow's cold model generates deterministic rows. Validate the *values and positions* restored into
    # the private ring; the base stub's exported golden does not by itself depend on those restored rows.
    def ring(self, lo, hi):
        assert self.held[lo:hi].all()
        return golden(WIN, self.layer, torch.arange(lo, hi), 512)

    def load(self, rows, lo, up=None):
        assert torch.equal(rows, golden(WIN, self.layer, torch.arange(lo, lo + 192), 512))
        if up is not None:  # the bulk restore: the device copy of the ring arrangement, handed over (consumed)
            got = ttnn.to_torch(up)
            assert tuple(got.shape) == (1, 1, RING, 512), tuple(got.shape)
            assert torch.equal(got.reshape(RING, 512).float(), ring_host(rows, lo).to(torch.bfloat16).float())
            ttnn.deallocate(up)
        self.held.zero_()
        self.write_rows(lo, lo + 192)

    monkeypatch.setattr(FakeWindow, "_ring_natural", ring, raising=False)
    monkeypatch.setattr(FakeWindow, "load_host", load, raising=False)
    monkeypatch.setattr(FakeWindow, "ring_upload_rows", staticmethod(ring_host), raising=False)
    monkeypatch.setattr(FakeWindow, "truncate", lambda self, pos: None, raising=False)
    st = inner.state(kv.their, 0)
    for c in st.window.values():
        c.ring = SimpleNamespace(holds=lambda a, b, c=c: bool(c.held[a:b].all()))
    st.load_tokens = lambda ids: setattr(st, "history", ids.clone())
    reports = []
    shim.set_reuse_table(SimpleNamespace(set=lambda slot, n: reports.append((slot, n))))
    return shim, kv, acks, reports


def send(shim, kv, ids, start, flags):
    inp = stub.FakeTensor(torch.tensor(ids).reshape(1, 1, -1))  # keep all 32 token bits
    shim.prefill_chunk(inp, kv, slot_id=M29 | flags, actual_start=start, actual_end=start + len(ids))
    ttnn.deallocate(inp)


def test_full_two_turn_host_replay(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.v41.decoder_cone import is_decoder_chunk

    rt, kv, acks, reports = build(monkeypatch, budget=128)
    a, b = two_turn()
    for ids in (a, [v ^ 1 for v in a], b):
        for start in range(0, len(ids), CHUNK):
            end = min(start + CHUNK, len(ids))
            flags = (D28 if is_decoder_chunk(end, len(ids)) else 0) | (L30 if end == len(ids) else 0)
            send(rt, kv, ids[start:end], start, flags)
    assert [n for _, n in reports] == [0] * 6 + [CHUNK, 2 * CHUNK, 2 * CHUNK, 2 * CHUNK]
    assert rt.inner.state(kv.their, 0).history.tolist() == b[: 2 * CHUNK]
    assert rt.chunks == {"computed": 8, "restored": 2, "empty": 0}
    assert len(acks) == 10 * 40 and all(v[-1] for v in rt.cone_checks)


def test_cross_5120_partial_match_and_engram(monkeypatch):
    rt, kv, acks, reports = build(monkeypatch)
    a, b = two_turn()
    # Cache two full encoder boundaries. Turn B agrees through the first and all but one ID in the second.
    for start in (0, CHUNK):
        send(rt, kv, a[start : start + CHUNK], start, 0)
    b[2 * CHUNK - 1] ^= 1
    send(rt, kv, b[:CHUNK], 0, 0)
    assert rt.chunks["restored"] == 1
    assert rt.inner.state(kv.their, 0).history.tolist() == b[:CHUNK]
    send(rt, kv, b[CHUNK : 2 * CHUNK], CHUNK, 0)
    send(rt, kv, b[2 * CHUNK : 2 * CHUNK + 2688], 2 * CHUNK, D28 | L30)
    assert len(rt.inner.chunks) == 4 and len(acks) == 5 * 40
    assert [n for _, n in reports] == [0, 0, CHUNK, CHUNK, CHUNK]
    assert rt.cone_checks[-1][-1]


def test_chain_identity_eviction_allocation_miss(monkeypatch):
    rt, kv, _, reports = build(monkeypatch, budget=24)  # one ~20 MiB record, no room for a second
    a, _ = two_turn()
    b = a[:CHUNK]
    b[-1] += 1
    for ids in (a[:CHUNK], b, a[:CHUNK], a[:CHUNK]):
        send(rt, kv, ids, 0, 0)
    assert rt.host_prefix.store.stats.evicted == 2
    assert [n for _, n in reports] == [0, 0, 0, CHUNK]
    # Different allocation (same runtime and token IDs) must not inherit the previous address-space identity.
    from dataclasses import replace

    send(rt, replace(kv), a[:CHUNK], 0, 0)
    assert reports[-1] == (0, 0)
    send(rt, kv, a[:CHUNK], 0, D28 | L30)
    assert reports[-1] == (0, 0)


def test_failed_restore_no_ack(monkeypatch):
    rt, kv, acks, reports = build(monkeypatch)
    a, _ = two_turn()
    send(rt, kv, a[:CHUNK], 0, 0)

    def fail(*_):
        raise RuntimeError("H2D failure")

    cache = rt.inner.state(kv.their, 0).compress[8].ckv
    writer = cache.write
    monkeypatch.setattr(cache, "write", fail)
    with pytest.raises(RuntimeError, match="H2D failure"):  # allow-pytest.raises: CPU stub uses --noconftest
        send(rt, kv, a[:CHUNK], 0, 0)
    assert len(acks) == 40 and reports == [(0, 0)]
    with pytest.raises(RuntimeError, match="restart request"):  # allow-pytest.raises: CPU stub uses --noconftest
        send(rt, kv, a[CHUNK : 2 * CHUNK], CHUNK, 0)
    monkeypatch.setattr(cache, "write", writer)
    send(rt, kv, a[:CHUNK], 0, 0)
    assert len(acks) == 80 and reports[-1] == (0, 0)  # cache flushed: retry starts cold
    send(rt, kv, a[:CHUNK], 0, 0)
    assert len(acks) == 120 and reports[-1] == (0, CHUNK)


def test_under_budget_computes_without_reporting_reuse(monkeypatch):
    rt, kv, acks, reports = build(monkeypatch, budget=1)
    a, _ = two_turn()
    for _ in range(2):
        send(rt, kv, a[:CHUNK], 0, 0)
    assert rt.host_prefix.store.no_chunks
    assert rt.chunks == {"computed": 2, "restored": 0, "empty": 0}
    assert reports == [(0, 0), (0, 0)] and len(acks) == 80


def test_window_cache_methods_are_unique():
    """CPU guard (DS41F-0183, 12-03 18:38): a method added to tt/attention.py's TtWindowCache / WindowRing under a name the
    class already defines is silently replaced by the later definition -- the bulk restore's first device check died on
    exactly that (a static ``ring_host`` shadowed by the reference's ``ring_host(length, window)``; the CPU fakes stub both).
    The real module needs ttnn, so its source is parsed here instead."""
    import ast

    src = Path(__file__).resolve().parents[3] / "deepseek_v41_flash_d_p" / "tt" / "attention.py"
    tree = ast.parse(src.read_text())
    seen = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("TtWindowCache", "WindowRing"):
            names = [f.name for f in node.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
            dups = sorted({n for n in names if names.count(n) > 1})
            assert not dups, f"{node.name} defines {dups} more than once"
            seen[node.name] = names
    assert set(seen) == {"TtWindowCache", "WindowRing"}
    assert "ring_upload_rows" in seen["TtWindowCache"] and "ring_host" in seen["TtWindowCache"]


def test_deferred_window_work(monkeypatch):
    """DS41F-0183 deferral: a restored chunk's ring loads / window export wait; the next contiguous restore drops them (it
    rewrites the same rows), the next computed chunk materializes the last one first -- once per layer, from the LAST
    restored chunk's rows. DNIJ_RESTORE_DEFER=0 loads every restored chunk's rings."""
    from dnij_two_turn import two_turn

    for defer, loads_per_layer in (("1", 1), ("0", 2)):
        monkeypatch.setenv("DNIJ_RESTORE_DEFER", defer)
        rt, kv, acks, reports = build(monkeypatch, budget=128)
        loads = []
        orig = FakeWindow.load_host

        def counting(self, rows, lo, up=None, _orig=orig):
            loads.append((self.layer, lo))
            return _orig(self, rows, lo, up) if up is not None else _orig(self, rows, lo)

        monkeypatch.setattr(FakeWindow, "load_host", counting, raising=False)
        a, b = two_turn()
        for ids in (a, b):
            for start in range(0, 2 * CHUNK, CHUNK):  # two full chunks, then a computed tail
                send(rt, kv, ids[start : start + CHUNK], start, 0)
            send(rt, kv, ids[2 * CHUNK : 2 * CHUNK + 2688], 2 * CHUNK, D28 | L30)
        hp = rt.host_prefix
        assert rt.chunks["restored"] == 2 and not hp.pending
        layers = {layer for layer, _ in loads}
        assert layers and all(sum(1 for x, _ in loads if x == layer) == loads_per_layer for layer in layers)
        if defer == "1":
            assert hp.deferred == {"dropped": 1, "materialized": 1}
            assert {lo for _, lo in loads} == {2 * CHUNK - 192}  # the last restored chunk's ring, loaded once
