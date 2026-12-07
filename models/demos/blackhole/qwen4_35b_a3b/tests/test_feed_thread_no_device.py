# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_V2_FEED_THREAD`` (D-184) host checks (no device): c1 = the GDN commit's address check moves into the verdict wait; c2 / c3 = the next round's PLE rows, lane tables and one-hot
masks are built by a worker thread (bytes identical to the serial feeds, the worker never runs while the commit is launched, a worker failure / timeout aborts); c4 = loop glue.

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest tests/test_feed_thread_no_device.py
"""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model


def test_flag_parse(monkeypatch):
    monkeypatch.delenv("QWEN4_V2_FEED_THREAD", raising=False)
    assert mtp_v2.feed_levels() == frozenset()
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "0")
    assert mtp_v2.feed_levels() == frozenset()
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "c1")
    assert mtp_v2.feed_levels() == {"c1"}
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "1")
    assert mtp_v2.feed_levels() == {"c1", "c2", "c3", "c4"}
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "c2,c3")
    assert mtp_v2.feed_levels() == {"c2", "c3"}
    for bad in ("2", "c9", "c1,x", ""):
        monkeypatch.setenv("QWEN4_V2_FEED_THREAD", bad)
        with pytest.raises(ValueError, match="FEED_THREAD"):  # allow-pytest.raises: run with --noconftest
            mtp_v2.feed_levels()


class _Committer:
    def __init__(self, order):
        self.order, self.moved = order, False

    def check_addresses(self):
        self.order.append("check")
        if self.moved:
            raise RuntimeError("gdn_commit: layer 0 buffers moved")

    def set_accept(self, acc, check=True):
        self.order.append(("accept", check))

    def run(self):
        self.order.append("run")


def _model(order, B=2):
    """An ``MtpV2Model`` whose device is cut out: ``round`` records the order of launch / check / verdict read, ``commit`` the committer calls."""
    m = MtpV2Model.__new__(MtpV2Model)
    m.B, m.h, m.uses_ple, m._override = B, 1, False, None
    m.stats, m.opts = {"steps": 5}, SimpleNamespace(users=32, context=1000, use_trace=False)
    m.parts, m.ids4, m.stages = SimpleNamespace(upload_ids=lambda ids, buf: None), None, ["A"]
    m._feed_positions = lambda pos: None
    m._run_stage = lambda st, ctx: order.append("launch") or (None, True)
    m._read_verdict_rows = lambda: order.append("read") or (torch.zeros(2 * B, dtype=torch.int64),) * 2
    m.committer, m.ple_lane, m.driver, m.v2 = _Committer(order), None, None, SimpleNamespace(mutate_ring=False)
    m.layers = []
    return m


def _round_commit(m):
    m.round(torch.zeros(m.B, dtype=torch.int64), torch.zeros(m.B, dtype=torch.int64), np.zeros(m.B, dtype=np.int64))
    m.commit(np.zeros(m.B, dtype=np.int64), np.zeros(m.B, dtype=bool))


def test_c1_off_checks_in_set_accept(monkeypatch):
    monkeypatch.delenv("QWEN4_V2_FEED_THREAD", raising=False)
    order = []
    _round_commit(_model(order))
    assert order == [
        "launch",
        "read",
        ("accept", True),
        "run",
    ]  # the shipped order: the check sits between verdict and commit


def test_c1_checks_after_the_launches_before_the_verdict_read(monkeypatch):
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "c1")
    order = []
    m = _model(order)
    _round_commit(m)
    assert order == ["launch", "check", "read", ("accept", False), "run"]  # once per round, never twice
    assert not m._addr_checked
    order.clear()
    _round_commit(m)
    assert order == ["launch", "check", "read", ("accept", False), "run"]  # every round


def test_c1_a_moved_buffer_still_fails_the_round_loudly(monkeypatch):
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "c1")
    order = []
    m = _model(order)
    m.committer.moved = True
    with pytest.raises(RuntimeError, match="moved"):  # allow-pytest.raises: run with --noconftest
        _round_commit(m)
    assert "read" not in order and ("accept", False) not in order  # nothing is committed on a moved buffer


# ---- c3: the QSA lane tables built by a worker are the tables the inline feed builds -----------------------------------------------------------------
CTX = 4224


def _shard(created=True, canonical=True):
    """A ``QsaShard`` without a device: only what ``set_lane_pos`` / ``lane_pos_hosts`` read; ``_feed_devices`` records what the devices would be fed."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

    sh = QsaShard.__new__(QsaShard)
    sh.shape, sh.row0, sh.live, sh.rpu, sh.block = (
        qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, 16, CTX),
        0,
        2,
        2,
        16,
    )
    sh.perm_in = object() if canonical else None
    sh._tables_created = created
    sh.chain = SimpleNamespace(fused=True, idx_tail=True, idx_fast=True, kv_mode="row", seg_mask=True, mask_out=False)
    sh.fed = []
    sh._feed_devices = lambda hosts, pd: sh.fed.append(hosts)
    return sh


def _cos_sin():
    g = torch.Generator().manual_seed(3)
    return torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)


def _same_hosts(a, b):
    assert len(a) == len(b)
    for ha, hb in zip(a, b):
        assert set(ha) == set(hb)
        for k in ha:
            (ta, dta, la), (tb, dtb, lb) = ha[k], hb[k]
            assert (dta, la) == (dtb, lb) and torch.equal(
                ta.view(torch.int16) if ta.dtype == torch.bfloat16 else ta,
                tb.view(torch.int16) if tb.dtype == torch.bfloat16 else tb,
            ), k


@pytest.mark.parametrize("seed", range(4))
def test_lane_hosts_from_a_worker_equal_the_inline_feed(seed):
    cos, sin = _cos_sin()
    pairs = [0, 0, 1, 1]  # 1x4 mesh: device d = QSA pair d // 2
    rng = np.random.default_rng(seed)
    inline, thread = _shard(), _shard()
    for _ in range(20):
        pos = rng.integers(0, CTX - 4, size=4)
        lp = mtp_v2.lane_positions(pos, 4, 2)
        inline.set_lane_pos(lp, cos, sin, object(), pairs)
        hosts = thread.lane_pos_hosts(lp, cos, sin, pairs)  # what the worker builds
        thread.set_lane_pos(lp, cos, sin, object(), pairs, hosts=hosts)  # what the main thread feeds
        _same_hosts(inline.fed[-1], thread.fed[-1])
        assert (
            inline.fed[-1][0] is inline.fed[-1][1] and inline.fed[-1][2] is inline.fed[-1][3]
        )  # devices of a pair share one dict
        assert thread.fed[-1][0] is thread.fed[-1][1] and thread.fed[-1][2] is thread.fed[-1][3]


def test_lane_pos_hosts_is_none_before_the_first_feed_and_off_the_canonical_chain():
    cos, sin = _cos_sin()
    lp = mtp_v2.lane_positions(np.array([5, 9, 6, 100]), 4, 2)
    assert _shard(created=False).lane_pos_hosts(lp, cos, sin, [0, 0, 1, 1]) is None
    assert _shard(canonical=False).lane_pos_hosts(lp, cos, sin, [0, 0, 1, 1]) is None


# ---- c3: the PLE one-hot masks ---------------------------------------------------------------------------------------------------------------------
def _ring(monkeypatch, uploads):
    ring = mtp_v2.PleLaneRing.__new__(mtp_v2.PleLaneRing)
    ring.tap_masks = [[f"tap{c}{j}" for j in range(3)] for c in range(2)]
    ring.write_masks, ring.slot_offset = ["w0", "w1"], 0
    monkeypatch.setattr(mtp_v2, "_upload", lambda t, buf: uploads.append((buf, t.clone())))
    return ring


def test_ple_masks_from_hosts_equal_the_inline_feed(monkeypatch):
    rng = np.random.default_rng(1)
    for _ in range(10):
        pos = rng.integers(0, 5000, size=6)
        a, b = [], []
        _ring(monkeypatch, a)
        ra = _ring(monkeypatch, a)
        ra.set_taps(pos)
        ra.set_write0(pos)
        rb = _ring(monkeypatch, b)
        taps, w0 = rb.tap_hosts(pos), rb.write0_host(pos)  # worker
        rb.set_taps(pos, taps)
        rb.set_write0(pos, w0)
        assert [x[0] for x in a] == [x[0] for x in b] and len(a) == 7
        assert all(torch.equal(x[1], y[1]) for x, y in zip(a, b))


# ---- c2: the PLE rows -----------------------------------------------------------------------------------------------------------------------------
K, HEADS, WIDTH, V = 2, 2, 4, 50


class _Table:
    """A deterministic stand-in for ``PleTable.lookup_tokens_lanes``: rows are a function of (token, the two tokens before it)."""

    def __init__(self, events):
        self.events = events

    def lookup_tokens_lanes(self, tokens, contexts):
        self.events.append(("job", "ple", threading.get_ident()))
        time.sleep(0.002)
        lanes, steps = tokens.shape
        hist = np.concatenate([contexts, tokens], axis=1)
        rows = np.empty((lanes, steps, HEADS * WIDTH), dtype=np.int16)
        for r in range(steps):
            for h in range(HEADS * WIDTH):
                rows[:, r, h] = (hist[:, r + K] * 31 + hist[:, r + K - 1] * 7 + hist[:, r + K - 2] * 3 + h) % 30011
        return rows, np.stack([hist[:, r : r + K] for r in range(steps + 1)], axis=1)


def test_ple_rows_from_a_worker_equal_the_inline_feed():
    ups = []
    m = MtpV2Model.__new__(MtpV2Model)
    host = SimpleNamespace(table=_Table([]), contexts=np.random.default_rng(0).integers(0, V, (32, K)).astype(np.int64))
    m.parts = SimpleNamespace(
        ple_host=host, upload_ple_rows=lambda st, buf: ups.append((buf, st.view(torch.int16).clone()))
    )
    m.opts, m.ple_rows, m.ple_rows2 = SimpleNamespace(users=32), "r1", "r2"
    x, d = torch.arange(4) + 3, torch.arange(4) + 9
    a = m._feed_ple_round(x, d)
    toks = torch.stack([x, d], dim=1).numpy().astype(np.int64)
    b = m._feed_ple_round(x, d, MtpV2Model._ple_lookup(host, toks, host.contexts[:4].copy()))
    assert np.array_equal(a, b) and len(ups) == 4
    assert [u[0] for u in ups[:2]] == [u[0] for u in ups[2:]] == ["r1", "r2"]  # the order of the two row buffers
    assert all(torch.equal(u[1], v[1]) for u, v in zip(ups[:2], ups[2:]))
    assert ups[0][1][4:].abs().sum() == 0  # the lanes without a user stay zero


# ---- the whole loop: flag off == every flag, byte for byte -------------------------------------------------------------------------------------------
class _Layer:
    def __init__(self, i, log):
        self.i, self.log = i, log

    def lane_pos_hosts(self, lp, pd, pairs):
        self.log.append(("job", "lanes", threading.get_ident()))
        time.sleep(0.001)
        return ("hosts", self.i, tuple(lp))

    def set_lane_pos(self, lp, pd, pairs, hosts=None):
        if hosts is not None:
            assert hosts == ("hosts", self.i, tuple(lp)), "tables of another round"
        self.log.append(("lanes", self.i, tuple(lp)))

    def commit_v2(self):
        pass


def toy(h):
    return (7 * h[-1] + 3 * h[-2] + len(h)) % V if len(h) > 1 else (7 * h[-1] + 1) % V


class _Sim(MtpV2Model):
    """The real ``round`` / ``commit`` / ``generate_mtp`` / feed code on a toy model: the device is the history per user, every upload is logged."""

    def __init__(self, B, log, commit_s=0.0):
        self.B, self.h, self.chip, self.uses_ple, self._override = B, B // 2, 0, True, None
        self.log, self.commit_s, self.hist, self.ids = log, commit_s, [[] for _ in range(B)], None
        self.stats, self.opts = {"steps": 5}, SimpleNamespace(users=32, context=100000, use_trace=False, live=B)
        self.ple_rows, self.ple_rows2, self.ids4, self.stages = "r1", "r2", None, ["A"]
        self.parts = SimpleNamespace(
            upload_ids=lambda ids, buf: setattr(self, "ids", ids.clone()),
            upload_ple_rows=lambda st, buf: log.append(("ple", buf, st.view(torch.int16).numpy().tobytes())),
            ple_host=SimpleNamespace(table=_Table(log), contexts=np.zeros((32, K), dtype=np.int64)),
        )
        self.v2, self.pairs, self.feed_pairs, self.lane_mutation = (
            SimpleNamespace(pd=None, mutate_ring=False, set_accept=lambda acc: None),
            None,
            None,
            0,
        )
        self.layers, self.draft = [_Layer(0, log)], SimpleNamespace(layer=_Layer(1, log))
        self.committer, self.driver, self._cm, self._pending = None, None, None, False
        self.ple_lane = mtp_v2.PleLaneRing.__new__(mtp_v2.PleLaneRing)
        self.ple_lane.tap_masks = [[f"tap{c}{j}" for j in range(3)] for c in range(2)]
        self.ple_lane.write_masks, self.ple_lane.slot_offset = ["w0", "w1"], 0

    def reset_state(self):
        self._drop_prefetch()
        self.hist, self._pending = [[] for _ in range(self.B)], False
        self.parts.ple_host.contexts[:] = 0

    def close(self):  # (the device half of ``close`` is not part of the sim)
        self._drop_prefetch()
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def _run_stage(self, st, ctx):
        return None, True

    def _read_verdict_rows(self):
        B, x, d = self.B, self.ids[: self.B], self.ids[self.B : 2 * self.B]
        y0, y1, d0, d1 = [], [], [], []
        for u in range(B):
            h = self.hist[u] + [int(x[u])]
            a, b = toy(h), toy(h + [int(d[u])])
            y0.append(a), y1.append(b)
            d0.append(a if (u + len(h)) % 3 else (a + 1) % V), d1.append(b if (u + len(h)) % 4 else (b + 1) % V)
        self._last = (x.clone(), d.clone())
        t = lambda v: torch.tensor(v + [0] * (32 - B), dtype=torch.int64)  # noqa: E731
        return t(y0 + y1), t(d0 + d1)

    def _commit_body(self):
        self.log.append(("commit_start",))
        time.sleep(self.commit_s)
        x, d = self._last
        for u in range(self.B):
            self.hist[u] += [int(x[u])] + ([int(d[u])] if self._acc[u] else [])
        self.log.append(("commit_end",))

    def commit(self, pos, acc):
        self._acc = np.asarray(acc)
        self.log.append(("flags", tuple(int(a) for a in acc)))
        super().commit(pos, acc)


@pytest.fixture
def uploads(monkeypatch):
    log = []
    monkeypatch.setattr(mtp_v2, "_upload", lambda t, buf: log.append(("mask", buf, t.clone().numpy().tobytes())))
    return log


def _hook(rnd, emitted, d):  # per-user random forced drafts, deterministic in (round, d): the G1' variants of the ring
    g = np.random.default_rng(rnd)
    out = d.clone()
    for u in range(len(d)):
        if g.random() < 0.5:
            out[u] = (int(d[u]) + 1 + int(g.integers(0, 3))) % V
    return out


def _run(monkeypatch, uploads, flag, B=4, commit_s=0.0, rounds=24, hook=None):
    if flag is None:
        monkeypatch.delenv("QWEN4_V2_FEED_THREAD", raising=False)
    else:
        monkeypatch.setenv("QWEN4_V2_FEED_THREAD", flag)
    uploads.clear()
    m = _Sim(B, uploads, commit_s)
    prompts = np.random.default_rng(B).integers(0, V, (B, 6)).tolist()
    try:
        res = m.generate_mtp(prompts, rounds, draft_hook=hook)
    finally:
        m.close()
    return res, [e for e in uploads if e[0] != "job"], list(uploads)


@pytest.mark.parametrize("B", [2, 4])
def test_every_flag_uploads_exactly_the_serial_bytes(monkeypatch, uploads, B):
    ref, ref_up, _ = _run(monkeypatch, uploads, None, B)
    assert (
        any(e[0] == "ple" for e in ref_up)
        and any(e[0] == "mask" for e in ref_up)
        and any(e[0] == "lanes" for e in ref_up)
    )
    assert len({r["acc"].count(True) for r in ref.rounds}) > 1 or B == 2  # mixed accepts
    for flag in ("c1", "c2", "c3", "c4", "c2,c3", "1"):
        res, up, _ = _run(monkeypatch, uploads, flag, B)
        assert res.tokens == ref.tokens and res.rounds == ref.rounds, flag
        assert up == ref_up, flag  # every table / mask / PLE row buffer, in the same order


def _worker_jobs_inside_the_commit(log):
    """Worker-thread jobs (not the main thread's serial feeds) that started between a commit's start and end, and how many worker jobs there were."""
    main, inside, bad, n = threading.get_ident(), False, [], 0
    for e in log:
        if e[0] == "commit_start":
            inside = True
        elif e[0] == "commit_end":
            inside = False
        elif e[0] == "job" and e[2] != main:
            n += 1
            bad += [e] * inside
    return bad, n


@pytest.mark.parametrize("B", [2, 4])
def test_forced_drafts_hook_runs_once_per_round_and_the_bytes_are_serial(monkeypatch, uploads, B):
    """The G1' variants force the drafts through ``draft_hook``: the hook now runs at the end of the previous round (same arguments, same count), the prefetch follows it."""
    calls = []
    hook = lambda rnd, emitted, d: calls.append((rnd, [len(e) for e in emitted], d.tolist())) or _hook(
        rnd, emitted, d
    )  # noqa: E731
    ref, ref_up, _ = _run(monkeypatch, uploads, None, B, hook=hook)
    ref_calls = list(calls)
    assert [c[0] for c in ref_calls] == list(range(len(ref_calls))) and len(ref_calls) == len(ref.rounds)
    for flag in ("c4", "c2,c3", "1"):
        calls.clear()
        res, up, log = _run(monkeypatch, uploads, flag, B, hook=hook)
        assert res.tokens == ref.tokens and res.rounds == ref.rounds and up == ref_up, flag
        assert calls == ref_calls, flag  # the hook saw the same (round, emitted lengths, d) in the same order
    bad, n = _worker_jobs_inside_the_commit(log)
    assert n >= 10 and not bad


def test_the_worker_never_runs_while_the_commit_is_launched(monkeypatch, uploads):
    _, _, log = _run(monkeypatch, uploads, "1", commit_s=0.01)
    bad, n = _worker_jobs_inside_the_commit(log)
    assert n >= 20 and not bad, (
        n,
        bad,
    )  # the lane / PLE jobs of every traced round ran on the worker, none inside a commit


def test_the_commit_window_check_sees_an_early_submit(monkeypatch, uploads):
    """Negative control: a job submitted BEFORE the commit starts inside its window, so the check above would fail an implementation that prefetches early."""

    class Early(_Sim):
        def commit(self, pos, acc):
            self._worker = self._worker or mtp_v2.FeedWorker()
            self._worker.submit(lambda: (time.sleep(0.005), self.log.append(("job", "early", threading.get_ident()))))
            super().commit(pos, acc)  # (the job logs 5 ms after the submit, the commit window is 10 ms)

    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "0")
    m = Early(2, uploads, commit_s=0.01)
    m.generate_mtp(np.random.default_rng(0).integers(0, V, (2, 6)).tolist(), 6)
    m.close()
    bad, _ = _worker_jobs_inside_the_commit(uploads)
    assert bad


def test_a_prefetch_for_another_round_is_refused(monkeypatch, uploads):
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "1")
    m = _Sim(2, uploads)
    pos = np.array([4, 4])
    m.prefetch_feeds(torch.tensor([1, 2]), torch.tensor([3, 4]), pos)
    with pytest.raises(RuntimeError, match="another round"):  # allow-pytest.raises: run with --noconftest
        m.round(torch.tensor([1, 2]), torch.tensor([3, 5]), pos)  # d differs
    m.prefetch_feeds(torch.tensor([1, 2]), torch.tensor([3, 4]), pos)
    m.parts.ple_host.contexts[0, 0] += 1  # the PLE context moved after the prefetch
    with pytest.raises(RuntimeError, match="another round"):  # allow-pytest.raises: run with --noconftest
        m.round(torch.tensor([1, 2]), torch.tensor([3, 4]), pos)
    m.close()


def test_a_worker_failure_aborts_the_round(monkeypatch, uploads):
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "1")
    m = _Sim(2, uploads)

    def boom(*a):
        raise OSError("truncated PLE table row")

    m.parts.ple_host.table.lookup_tokens_lanes = boom
    m.prefetch_feeds(torch.tensor([1, 2]), torch.tensor([3, 4]), np.array([4, 4]))
    with pytest.raises(OSError, match="truncated"):  # allow-pytest.raises: run with --noconftest
        m.round(torch.tensor([1, 2]), torch.tensor([3, 4]), np.array([4, 4]))
    m.close()


def test_a_join_timeout_is_a_loud_failure(monkeypatch, uploads):
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "1")
    monkeypatch.setattr(mtp_v2, "FEED_JOIN_TIMEOUT_S", 0.05)
    m = _Sim(2, uploads)
    gate = threading.Event()
    m.parts.ple_host.table.lookup_tokens_lanes = lambda t, c: gate.wait(5) or (_ for _ in ()).throw(
        AssertionError("late")
    )
    m.prefetch_feeds(torch.tensor([1, 2]), torch.tensor([3, 4]), np.array([4, 4]))
    with pytest.raises(RuntimeError, match="not finished"):  # allow-pytest.raises: run with --noconftest
        m.round(torch.tensor([1, 2]), torch.tensor([3, 4]), np.array([4, 4]))
    gate.set()
    m.close()
