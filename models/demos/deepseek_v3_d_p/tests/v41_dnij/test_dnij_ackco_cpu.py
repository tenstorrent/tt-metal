# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests of DNIJ_ACK_COALESCE (DS41F-0178, 12-15; run with --noconftest): restored chunks' sync + layer acks held
only while the engine's host-ids ring already shows the next pushed chunk, at most N in a row, then acked in arrival order;
everything the runner computes, restores, publishes and acks is the same as without coalescing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import torch
from dnij_t0_common import CHUNK, D28, L30, M29
from test_dnij_host_prefix import build, send

LONG = 6 * CHUNK + 1920  # six full chunks + a short final one


class FakeRing:
    """The read side of common/prefill/runners/host_ids.HostIdsReader over a known push order. ``visible(n)`` = how many
    chunks the engine has written when the runner is on chunk ``n`` (default: all of them)."""

    def __init__(self, pushes, visible=None):
        self.p, self.cursor, self.now, self.visible = list(pushes), 0, -1, visible

    def match(self, word, start, end):
        for i in range(self.cursor, len(self.p)):
            if self.p[i] == (int(word) & 0xFFFFFFFF, int(start), int(end)):
                self.cursor, self.now = i + 1, i
                return i
        return None

    def entry(self, n):
        w, a, b = self.p[n]
        return w, a, b, np.zeros(0, dtype="<u4")

    def written(self, n):
        seen = len(self.p) if self.visible is None else self.visible(self.now)
        return n < seen


def turns():
    a = [1 + (97 * i + i // 7) % 120000 for i in range(LONG)]
    b = a[: 6 * CHUNK] + [58001 + i for i in range(128)] + [1 + (37 * i) % 65000 for i in range(2944)]
    return a, b


def plan(ids):
    """(ids slice, start, flags) per chunk of one turn, as the engine pushes them (policy M: the decoder chunk flags)."""
    from models.demos.deepseek_v3_d_p.tt.v41.decoder_cone import is_decoder_chunk

    out = []
    for start in range(0, len(ids), CHUNK):
        end = min(start + CHUNK, len(ids))
        flags = (D28 if is_decoder_chunk(end, len(ids)) else 0) | (L30 if end == len(ids) else 0)
        out.append((ids[start:end], start, flags))
    return out


def run(monkeypatch, coalesce, visible=None, chunks=None):
    rt, kv, acks, reports = build(monkeypatch, budget=256, max_seq=8 * CHUNK)
    a, b = turns()
    chunks = chunks or plan(a) + plan(b)
    if coalesce:
        rt._ring = FakeRing([(M29 | f, s, s + len(ids)) for ids, s, f in chunks], visible)
        rt._coalesce = coalesce
    trace = []
    for ids, s, f in chunks:
        send(rt, kv, ids, s, f)
        trace.append(len(acks))
    return rt, kv, acks, reports, trace


def final(rt, kv, acks, reports):
    st = rt.inner.state(kv.their, 0)
    return (
        list(acks),
        reports[-1],
        dict(rt.chunks),
        st.history.tolist(),
        rt.host_prefix.store.stats.evicted,
        [tuple(c) for c in rt.cone_checks],
    )


@pytest.mark.parametrize("n", [2, 3, 6])
def test_coalesced_acks_same_result_in_order(monkeypatch, n):
    base = run(monkeypatch, 0)
    got = run(monkeypatch, n)
    assert final(*got[:4]) == final(*base[:4])  # same acks (order and content), reuse, history, counters
    rt, trace, btrace = got[0], got[4], base[4]
    # turn 2 restores chunks 0-4, and chunk 5 too when turn 1's decoder (cone) chunk was captured (DNIJ_CAPTURE_CONE=1)
    import os

    assert rt.chunks["restored"] == (6 if os.environ.get("DNIJ_CAPTURE_CONE") == "1" else 5) and not rt._owed
    # without coalescing every chunk acks at once
    first2 = len(plan(turns()[0]))
    assert btrace[first2:] == [btrace[first2 - 1] + 40 * (k + 1) for k in range(len(btrace) - first2)]
    # with it: acks land only at a settle (every n-th restored chunk, or the compute that follows), never early or lost
    held = [i for i in range(first2, len(trace)) if trace[i] == trace[i - 1]]
    assert held and all(trace[i] <= btrace[i] for i in range(len(trace)))
    assert trace[-1] == btrace[-1] and rt.ackco["max_owed"] <= n
    assert rt.ackco["held"] == len(held)


def test_no_hold_without_the_next_chunk(monkeypatch):
    # the engine has written only up to the chunk the runner is on: nothing may be held (the next read could need the acks)
    base = run(monkeypatch, 0)
    got = run(monkeypatch, 6, visible=lambda now: now + 1)
    assert got[4] == base[4] and got[0].ackco["held"] == 0
    assert final(*got[:4]) == final(*base[:4])


def test_failure_mid_run_acks_only_finished_chunks(monkeypatch):
    rt, kv, acks, reports = build(monkeypatch, budget=256, max_seq=8 * CHUNK)
    a, b = turns()
    for ids, s, f in plan(a):
        send(rt, kv, ids, s, f)
    two = plan(b)
    rt._ring = FakeRing([(M29 | f, s, s + len(ids)) for ids, s, f in two])
    rt._coalesce = 6
    n0 = len(acks)
    send(rt, kv, *two[0])  # restored, held
    send(rt, kv, *two[1])  # restored, held
    assert len(acks) == n0 and len(rt._owed) == 2

    def fail(*_):
        raise RuntimeError("H2D failure")

    cache = rt.inner.state(kv.their, 0).compress[8].ckv
    monkeypatch.setattr(cache, "write", fail)
    with pytest.raises(RuntimeError, match="H2D failure"):  # allow-pytest.raises: CPU stub uses --noconftest
        send(rt, kv, *two[2])
    assert len(acks) == n0 + 2 * 40 and not rt._owed  # the two finished chunks acked (a sync proved them), not the third
    assert [l for l, _ in acks[n0:]] == [l for l, _ in acks[n0 - 40 : n0]] * 2  # 40 layers each, in layer order


def test_ring_miss_falls_back(monkeypatch):
    # chunks the ring does not hold (another session, overwritten) are acked at once, as without coalescing
    base = run(monkeypatch, 0)
    got = run(monkeypatch, 6)
    got[0]._ring.p = []  # (after the run: only checks that a lookup on an empty ring is a miss)
    assert got[0]._ring.match(M29, 0, CHUNK) is None
    a, b = turns()
    rt, kv, acks, reports = build(monkeypatch, budget=256, max_seq=8 * CHUNK)
    rt._ring, rt._coalesce = FakeRing([]), 6
    for ids, s, f in plan(a) + plan(b):
        send(rt, kv, ids, s, f)
    assert rt.ackco["ring_miss"] == len(plan(a) + plan(b)) and rt.ackco["held"] == 0
    assert list(acks) == list(base[2])


def test_coalesce_needs_ring(monkeypatch):
    monkeypatch.setenv("DNIJ_ACK_COALESCE", "6")
    monkeypatch.delenv("DNIJ_RING_IDS", raising=False)
    with pytest.raises(ValueError, match="needs DNIJ_RING_IDS"):  # allow-pytest.raises: CPU stub uses --noconftest
        build(monkeypatch)


def test_reader_layout_round_trip(tmp_path):
    from models.demos.common.prefill.runners.host_ids import HostIdsReader, HostIdsWriter

    path = str(tmp_path / "tt_prefill_ids_t")
    w = HostIdsWriter(path, 64, n_entries=4)
    r = HostIdsReader(path)
    assert not r.written(0) and r.match(1, 0, 64) is None
    ids = [np.arange(64, dtype="<u4") + 1000 * k for k in range(6)]
    for k in range(3):
        w.write(M29 | k, 64 * k, 64 * k + 64, ids[k])
    assert r.written(2) and not r.written(3)
    n = r.match(M29 | 1, 64, 128)
    assert n == 1 and np.array_equal(r.entry(n)[3], ids[1])
    for k in range(3, 6):
        w.write(M29 | k, 64 * k, 64 * k + 64, ids[k])
    assert r.entry(0) is None  # overwritten (4 entries)
    assert torch.equal(torch.from_numpy(r.entry(5)[3].astype("int64")), torch.from_numpy(ids[5].astype("int64")))
    w.close()
    r.close()
