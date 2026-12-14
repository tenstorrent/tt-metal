# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of the host1 levers (tt/host1.py), no device.

DSV41_HOST1_SPLIT_A:
  (1) the parted verify body (``SpecDecoder.verify_staged`` / ``forward_staged``) runs the same ops as the stock body, in the same order, except that
      the slice + tilize of a layer's Engram rows moves from the top to right before that layer; it yields exactly before each Engram layer, and gives
      the same values (fake ttnn on torch tensors);
  (2) the per-layer rows the parted feed uploads are bit for bit the columns of the stock packed rows, on the LUT path, the torch path and the
      shipped (``rows_all``) path; the control rows are the stock ones;
  (3) ``SpecRunner._round`` with parted traces issues: ctrl upload, part 0, rows of layer 1, part 1, rows of layer 14, part 2, then the stock tail
      (late params, S, B1, B2, safe point, wait); the hash runs after part 0 is enqueued.
DSV41_HOST1_GC_*: the probe's per-round accounting, the freeze policy (CPython's thresholds at the safe point, the guard's cap), and a real-gc run in a
subprocess (gc.freeze / gc.disable are process-wide)."""

import os
import subprocess
import sys
import textwrap
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

try:  # (the CPU-only python env has a ttnn without ``ttnn.comparison``; spec_model's import chain only needs the names)
    import ttnn.comparison  # noqa: F401
except ModuleNotFoundError:
    _m = types.ModuleType("ttnn.comparison")
    _m.comp_pcc = _m.comp_ulp = _m.ulp = lambda *a, **k: None
    sys.modules["ttnn.comparison"] = _m

from models.demos.blackhole.deepseek_v41_flash.tt import host1 as H1
from models.demos.blackhole.deepseek_v41_flash.tt import hostopt as HO
from models.demos.blackhole.deepseek_v41_flash.tt import spec_decoder as SD
from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# fake ttnn on torch tensors (records every op)
# ---------------------------------------------------------------------------------------------------------------------------------------------------
class FakeTT:
    uint32, int32, float32, bfloat16 = torch.int64, torch.int32, torch.float32, torch.bfloat16
    TILE_LAYOUT, ROW_MAJOR_LAYOUT = "tile", "rm"

    def __init__(self):
        self.log = []

    def _rec(self, name, *shapes):
        self.log.append((name,) + tuple(tuple(s) for s in shapes))

    def slice(self, t, a, b):
        out = t[tuple(slice(x, y) for x, y in zip(a, b))].clone()
        self._rec("slice", t.shape, out.shape)
        return out

    def typecast(self, t, dt):
        self._rec("typecast", t.shape)
        return t.to(dt)

    def reshape(self, t, shape):
        self._rec("reshape", t.shape, shape)
        return t.reshape(shape)

    def to_layout(self, t, lay):
        self._rec("to_layout", t.shape)
        return t.clone()

    def mean(self, t, dim, keepdim=False):
        self._rec("mean", t.shape)
        return t.float().mean(dim=dim, keepdim=keepdim)

    def concat(self, ts, dim):
        self._rec("concat", *[t.shape for t in ts])
        return torch.cat(ts, dim=dim)

    def copy(self, src, dst):
        self._rec("copy", src.shape)
        dst.copy_(src.to(dst.dtype))


class _Emb:
    def __init__(self, tt):
        self.tt = tt

    def forward(self, tokens):
        self.tt._rec("embedding", tokens.shape)
        T = tokens.shape[0]
        x = (
            (tokens.float().reshape(T, 1, 1, 1) * 0.001 + torch.arange(4.0).reshape(1, 1, 4, 1))
            .expand(T, 1, 4, 8)
            .clone()
        )
        return x, torch.ones(T, 1, 1, 4)


class _Layer:
    def __init__(self, tt, lid):
        self.tt, self.lid = tt, lid

    def forward(self, x, pre, st, profile=None):
        self.tt._rec(f"layer{self.lid}", x.shape)
        return x * 1.01 + 0.1 * self.lid, pre


class _Eng:
    def __init__(self, tt, lid, kin):
        self.tt, self.lid, self.kin = tt, lid, kin

    def forward_v2(self, x, rows):
        self.tt._rec(f"engram{self.lid}", x.shape, rows.shape)
        return x + rows.float().reshape(rows.shape[2], -1).sum(-1).reshape(-1, 1, 1, 1) * 1e-3


class _Head:
    def __init__(self, tt):
        self.tt = tt

    def forward(self, x, pre):
        self.tt._rec("head", x.shape)
        return x.sum(dim=(1, 2)).reshape(1, 1, x.shape[0], -1)


LAYERS = [0, 1, 2, 13, 14, 15, 37, 38, 39]
ENG = (1, 14)
KIN = 64


def _decoder(tt, U=2, n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    T = U * n
    d = SD.SpecDecoder.__new__(SD.SpecDecoder)
    d.U, d.n = U, n
    d.layers = [(lid, _Layer(tt, lid), 0) for lid in LAYERS]
    d.engram = {l: _Eng(tt, l, KIN) for l in ENG}
    d.embedding, d.head = _Emb(tt), _Head(tt)
    d.step_states = {0: NS(build=lambda pos: ("st", pos.shape))}
    ctrl = torch.zeros(T, 32, dtype=torch.int32)
    ctrl[:, 0] = torch.randint(0, 129280, (T,), generator=g, dtype=torch.int32)
    ctrl[:, 1] = torch.arange(T, dtype=torch.int32) + 1000
    d.ctrl = ctrl
    rows = {l: torch.randn(T, 1, 1, KIN, generator=g).to(torch.bfloat16) for l in ENG}
    d.rows_cat = torch.cat([rows[l] for l in ENG], dim=-1)  # stock packed buffer (layer order)
    d.rows_l = {l: rows[l].clone() for l in ENG}  # parted buffers
    d.engram_order = sorted(ENG)
    d.hidden_buf = torch.zeros(1, 1, T, 3 * 8, dtype=torch.bfloat16)
    d.rows_shard = False
    return d


@pytest.mark.parametrize("U,n", [(2, 4), (2, 6), (4, 4), (1, 6)])
def test_staged_verify_same_ops_and_values(monkeypatch, U, n):
    for v in (
        "DSV41_CTRL_SPLIT",
        "DSV41_SPEC_TAPMEAN",
        "DSV41_SPEC_TAPCAT",
        "DSV41_ENGRAM_V2",
        "DSV41_DEBUG_LAYERS",
        "DSV41_SPEC_ROWS",
    ):
        monkeypatch.delenv(v, raising=False)
    tt = FakeTT()
    monkeypatch.setattr(SD, "ttnn", tt)
    T = U * n
    ref = _decoder(tt, U, n)
    tt.log.clear()
    lg_ref = ref.forward_verify()
    log_ref = list(tt.log)
    h_ref = ref.hidden_buf.clone()

    par = _decoder(tt, U, n)
    par.split_a = True
    tt.log.clear()
    g = par.verify_staged()
    cuts, marks = [], []
    while True:
        try:
            lid = next(g)
        except StopIteration as e:
            lg_par = e.value
            break
        cuts.append(lid)
        marks.append(len(tt.log))
    log_par = list(tt.log)

    assert cuts == list(ENG), cuts
    # values: same logits, same hidden
    assert torch.equal(lg_ref, lg_par) and torch.equal(h_ref, par.hidden_buf)
    # each cut sits right before that layer's rows ops and its Engram op, after the previous layer
    for lid, at in zip(cuts, marks):
        prev = LAYERS[LAYERS.index(lid) - 1] if LAYERS.index(lid) > 0 else None
        assert prev is None or log_par[at - 1][0] == f"layer{prev}"
        names = [e[0] for e in log_par[at : at + 4]]
        assert names == ["reshape", "slice", "to_layout", f"engram{lid}"], names
    # ops: removing the rows ops of both logs leaves the same sequence
    kt = KIN * len(ENG)

    def strip(log, stock):
        out, i = [], 0
        while i < len(log):
            e = log[i]
            if (
                stock and e[0] == "reshape" and e[1][-1] == kt
            ):  # stock: one reshape of the packed buffer, then slice + to_layout per layer
                i += 1
                continue
            if not stock and e[0] == "reshape" and e[1][-1] == KIN and len(e[1]) == 4 and e[1][0] == T:
                i += 1
                continue
            if e[0] == "slice" and e[1][-1] in (KIN, kt) and len(e[1]) == 4:
                i += 1
                continue
            if e[0] == "to_layout" and e[1][-1] == KIN:
                i += 1
                continue
            out.append(e)
            i += 1
        return out

    assert strip(log_ref, True) == strip(log_par, False)
    # the rows ops themselves: the same slice outputs and tilizes, one per layer
    s_ref = [e[2] for e in log_ref if e[0] == "slice" and e[1][-1] == kt]
    s_par = [e[2] for e in log_par if e[0] == "slice" and e[1][-1] == KIN and len(e[1]) == 4]
    assert s_ref == s_par == [(1, 1, T, KIN)] * len(ENG)


def test_staged_mono_same_tail_args(monkeypatch):
    for v in (
        "DSV41_CTRL_SPLIT",
        "DSV41_SPEC_TAPMEAN",
        "DSV41_SPEC_TAPCAT",
        "DSV41_ENGRAM_V2",
        "DSV41_DEBUG_LAYERS",
        "DSV41_SPEC_ROWS",
    ):
        monkeypatch.delenv(v, raising=False)
    tt = FakeTT()
    monkeypatch.setattr(SD, "ttnn", tt)
    got = {}
    for name, split in (("ref", False), ("par", True)):
        d = _decoder(tt)
        d.split_a = split
        d._mono_tail = lambda logits, taps, x, xs, tokens, _n=name: got.setdefault(_n, (logits, taps, x, xs, tokens))
        d.forward()
    (l0, t0, x0, xs0, k0), (l1, t1, x1, xs1, k1) = got["ref"], got["par"]
    assert torch.equal(l0, l1) and torch.equal(x0, x1) and torch.equal(k0, k1) and xs0 is None and xs1 is None
    assert len(t0) == len(t1) == 3 and all(torch.equal(a, b) for a, b in zip(t0, t1))


def test_split_ok_predicate(monkeypatch):
    monkeypatch.delenv("DSV41_ENGRAM_V2", raising=False)
    monkeypatch.delenv("DSV41_SPEC_ROWS", raising=False)
    d = _decoder(FakeTT())
    assert d.split_ok()
    monkeypatch.setenv("DSV41_ENGRAM_V2", "0")
    assert not d.split_ok()
    monkeypatch.delenv("DSV41_ENGRAM_V2")
    d.dev_rows = object()
    assert not d.split_ok()
    d.dev_rows = None
    d.rows_shard = True
    assert not d.split_ok()


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# feed bytes: parted rows == columns of the stock packed rows
# ---------------------------------------------------------------------------------------------------------------------------------------------------
NG, HEADS, NROWS = 3, 8, 16000


def _hash_state(maxB=16, maxL=8192, V=129280, seed=0):
    r = np.random.default_rng(seed)
    nl = len(ENG)
    primes = r.integers(500, 1000, (nl, NG - 1, HEADS))
    offs = np.zeros((nl, (NG - 1) * HEADS), np.int64)
    for l in range(nl):
        offs[l] = np.concatenate([[0], np.cumsum(primes[l].reshape(-1))[:-1]])
    return NS(
        token_map=torch.from_numpy(r.integers(0, 50000, V)),
        multipliers=torch.from_numpy(r.integers(1, 1 << 20, (nl, NG))),
        primes=torch.from_numpy(primes),
        offsets=torch.from_numpy(offs),
        pad_id=2,
        DEAD=-7,
        layout=NS(max_ngram_size=NG),
        cache=torch.zeros(maxB, maxL, dtype=torch.int64),
    )


def _host_rows(seed=0):
    from models.demos.blackhole.deepseek_v41_flash.tt.engram import HostEngramRows, _MappedTable

    class _Tab(_MappedTable):
        def __init__(self, s):
            g = torch.Generator().manual_seed(s)
            self.w = torch.randint(0, 256, (NROWS, 256), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
            self.s = torch.randint(100, 150, (NROWS, 8), dtype=torch.uint8, generator=g).view(torch.float8_e8m0fnu)
            self.in_ram = True

    hr = HostEngramRows.__new__(HostEngramRows)
    hr.engram = NS(hash=_hash_state(seed=seed), mods={l: NS(layer_hash_index=i) for i, l in enumerate(ENG)})
    hr.tables = {l: _Tab(seed + 1 + i) for i, l in enumerate(ENG)}
    return hr


class _RecDec:
    """records what the runner uploads"""

    def __init__(self, log):
        self.log = log
        self.split_a = False
        self.layers = [(l, None, 0) for l in LAYERS]
        self.engram = {l: None for l in ENG}

    def upload_ctrl(self, tok, pos):
        self.log.append(("ctrl", tok.clone(), pos.clone()))

    def upload_layer_rows(self, lid, rows_t):
        self.log.append(("rows", lid, rows_t.clone()))

    def set_packed_inputs(self, tok, rows_d, pos):
        self.log.append(("packed", tok.clone(), {l: r.clone() for l, r in rows_d.items()}, pos.clone()))

    def prepare_packed_cat(self, tok, cat, order, pos):
        return ("cat", tok.clone(), cat.clone(), list(order), pos.clone())

    def upload_packed_inputs(self, prepared):
        self.log.append(prepared)

    def set_force(self, v):
        self.log.append(("force",))

    def set_cap(self, v):
        self.log.append(("cap",))

    def set_mask(self, v):
        self.log.append(("mask",))


def _runner(hr, B, n, log):
    r = SM.SpecRunner.__new__(SM.SpecRunner)
    r.B, r.n, r.k, r.U, r.rows, r.cols = B, n, n - 1, B // 4 if B >= 4 else 1, 4, 8
    r.phys = None
    r.dec = _RecDec(log)
    r.cut_ids = list(ENG)
    r._pend = None
    r.parts_st = dict(n=0, ctrl=0.0, rows=0.0)
    r.m = NS(
        host_rows=hr,
        engram_ids=list(ENG),
        hasher=lambda X, base, rows=None: torch.from_numpy(HO.FastNgramHash(hr.engram.hash)(X, base, rows=rows)),
    )
    return r


def _blocks(B, n, seed):
    r = np.random.default_rng(seed)
    X = torch.from_numpy(r.integers(0, 129280, (B, n)))
    base = torch.from_numpy(r.integers(0, 3000, (B,)))
    if seed % 3 == 0:
        base[: min(B, 3)] = torch.tensor([0, 1, 2])[: min(B, 3)]
    return X, base


@pytest.mark.parametrize("B,n", [(2, 4), (8, 4), (8, 6), (16, 6)])
@pytest.mark.parametrize("fast", [True, False])
def test_parted_feed_bytes_equal_stock(monkeypatch, B, n, fast):
    monkeypatch.setitem(HO.ACTIVE, "ENGRAM", fast)
    monkeypatch.setitem(HO.ACTIVE, "PACK", fast)
    monkeypatch.setitem(HO.ACTIVE, "PREFETCH", False)
    hr = _host_rows(seed=B * 10 + n)
    for it in range(6):
        X, base = _blocks(B, n, 100 * B + 10 * n + it)
        log_s, log_p = [], []
        rs, rp = _runner(hr, B, n, log_s), _runner(hr, B, n, log_p)
        rs._feed(X, base)  # stock (dec.split_a False)
        rp.dec.split_a = True
        rp._feed(X, base)  # parted: ctrl, then the rows of each layer
        assert [e[0] for e in log_p] == ["ctrl", "rows", "rows"] and [e[1] for e in log_p[1:]] == list(ENG)
        if fast:
            (kind, tok, cat, order, pos) = log_s[0]
            assert kind == "cat" and order == list(ENG)
            kin = cat.shape[-1] // len(ENG)
            for j, l in enumerate(ENG):
                want = cat[..., j * kin : (j + 1) * kin]
                got = log_p[1 + j][2]
                assert got.shape == want.shape and torch.equal(got.view(torch.int16), want.view(torch.int16)), (it, l)
        else:
            (kind, tok, rows_d, pos) = log_s[0]
            assert kind == "packed"
            for j, l in enumerate(ENG):
                want = (
                    rows_d[l].reshape(B * n, 1, 1, -1).to(torch.bfloat16)
                )  # what prepare_packed_inputs concatenates for layer l
                got = log_p[1 + j][2]
                assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (it, l)
        assert torch.equal(log_p[0][1], tok.reshape(-1)) and torch.equal(log_p[0][2], pos), it


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# round order with parted traces
# ---------------------------------------------------------------------------------------------------------------------------------------------------
class _H:
    def __init__(self, t):
        self.t = t

    def to_torch(self):
        return self.t


def _round_runner(monkeypatch, log, B=8, n=4, parts=True):
    hr = _host_rows(seed=3)
    r = _runner(hr, B, n, log)
    U = B // 4
    r.U = U
    r._tail = None
    r.sample_cfg = dict(temperature=[0.6] * B, top_k=[0] * B, top_p=[0.95] * B, gens=torch.Generator().manual_seed(0))
    r.grammar_packed = None
    r.accept_cap = None
    r.sampled = r.split_tail = r.draft = True
    r.mask_on = False
    r.sample_stats = {"rows": 0}
    r.md = "md"
    r.pos_buckets, r.idx_views = [], []
    tid = ["A0", "A1", "A2"] if parts else "A"
    mono = ["M0", "M1", "M2"] if parts else "M"
    r.tr = {
        None: dict(
            tid=mono,
            tid_a=tid,
            tid_s=NS(replay=lambda: log.append(("S",))),
            tid_sm=None,
            tid_b=None,
            tid_b1="B1",
            tid_b2="B2",
            pack_mono=None,
            pack_b=None,
            pack_b1="p1",
            pack_b2="p2",
        )
    }
    r.m.pool = NS(ensure=lambda *a, **k: log.append(("ensure",)))
    r._set_sample_params = lambda: log.append(("params",))
    T = U * n

    def rb_issue(pack=None):
        log.append(("rb", pack))
        if pack == "p1":
            return [_H(torch.zeros(1, T + U, dtype=torch.long)) for _ in range(4)]
        return [_H(torch.zeros(1, 10 * U, dtype=torch.long)) for _ in range(4)]

    r._rb_issue = rb_issue
    tt = SM.ttnn
    monkeypatch.setattr(
        tt, "execute_trace", lambda md, t, cq_id=0, blocking=False: log.append(("exec", t)), raising=False
    )
    monkeypatch.setattr(tt, "record_event", lambda md, cq: log.append(("event",)) or object(), raising=False)
    monkeypatch.setattr(tt, "event_synchronize", lambda ev: log.append(("wait",)), raising=False)
    orig_hash = HO.FastNgramHash.__call__

    def hash_rec(self, *a, **k):
        log.append(("hash",))
        return orig_hash(self, *a, **k)

    monkeypatch.setattr(HO.FastNgramHash, "__call__", hash_rec)
    gc_rec = NS(
        active=True,
        round_begin=lambda: log.append(("gc_round",)),
        safe_point=lambda: log.append(("gc_safe",)),
        set_phase=lambda p: log.append(("gc_phase", p)),
    )
    monkeypatch.setattr(H1, "GC", gc_rec)
    return r


@pytest.mark.parametrize("late", ["0", "1"])
def test_round_order_parted(monkeypatch, late):
    monkeypatch.setenv("DSV41_SPLIT_LATE_PARAMS", late)
    monkeypatch.setitem(HO.ACTIVE, "ENGRAM", True)
    monkeypatch.setitem(HO.ACTIVE, "PACK", True)
    monkeypatch.setitem(HO.ACTIVE, "WARM", False)
    log = []
    r = _round_runner(monkeypatch, log)
    X, base = _blocks(8, 4, 7)
    a, mm, d = r._round(X, base, None, lazy_tail=True)
    names = [e[0] if e[0] not in ("exec", "rows", "rb", "gc_phase") else f"{e[0]}:{e[1]}" for e in log]
    pre = ["gc_round", "ensure"] + ([] if late == "1" else ["force", "cap"])
    mid = ["ctrl"] + (["params"] if late == "0" else [])
    parted = ["exec:A0", "hash", "rows:1", "exec:A1", "rows:14", "exec:A2"]
    post = (["params", "force", "cap"] if late == "1" else []) + [
        "S",
        "exec:B1",
        "rb:p1",
        "event",
        "exec:B2",
        "rb:p2",
        "event",
        "gc_safe",
        "wait",
        "gc_phase:post",
    ]
    assert names == pre + mid + parted + post, names
    assert d is None and r._tail is not None


def test_round_order_stock_binding_unchanged(monkeypatch):
    """bound stock traces (not lists): the stock feed and one trace A, whatever DSV41_HOST1_SPLIT_A says"""
    monkeypatch.setenv("DSV41_SPLIT_LATE_PARAMS", "1")
    monkeypatch.setenv("DSV41_HOST1_SPLIT_A", "1")
    monkeypatch.setitem(HO.ACTIVE, "ENGRAM", True)
    monkeypatch.setitem(HO.ACTIVE, "PACK", True)
    monkeypatch.setitem(HO.ACTIVE, "WARM", False)
    log = []
    r = _round_runner(monkeypatch, log, parts=False)
    X, base = _blocks(8, 4, 8)
    r._round(X, base, None, lazy_tail=True)
    names = [e[0] if e[0] not in ("exec",) else f"exec:{e[1]}" for e in log]
    assert names[:6] == ["gc_round", "ensure", "hash", "cat", "exec:A", "params"], names


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# GC control
# ---------------------------------------------------------------------------------------------------------------------------------------------------
class FakeGC:
    def __init__(self, thr=(700, 10, 10)):
        self.thr, self.count, self.callbacks = thr, [0, 0, 0], []
        self.enabled, self.frozen, self.collected = True, 0, []

    def get_threshold(self):
        return self.thr

    def get_count(self):
        return tuple(self.count)

    def collect(self, g=2):
        for cb in self.callbacks:
            cb("start", {"generation": g})
        self.collected.append(g)
        for i in range(g + 1):
            self.count[i] = 0
        if g < 2:
            self.count[g + 1] += 1
        for cb in self.callbacks:
            cb("stop", {"generation": g, "collected": 0, "uncollectable": 0})

    def freeze(self):
        self.frozen = 1234

    def get_freeze_count(self):
        return self.frozen

    def disable(self):
        self.enabled = False


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.001
        return self.t


def test_gc_probe_accounting(tmp_path):
    fg, lines = FakeGC(), []
    c = H1.GcCtl(probe=True, every=4, dump=str(tmp_path / "gc.jsonl"), log=lines.append, gcmod=fg, clock=Clock())
    c.install()
    assert fg.callbacks == [c._cb]
    c.round_begin()
    fg.collect(0)  # phase 'pre'
    c.safe_point()  # not frozen: only marks the wait phase
    fg.collect(1)  # phase 'wait'
    c.set_phase("post")
    c.round_begin()
    c.round_begin()
    c.round_begin()  # 4th round: summary of the window
    assert (
        len(lines) == 1 and "HOST1_GC over 3 rounds" in lines[0] and "gen0 1 x" in lines[0] and "gen1 1 x" in lines[0]
    ), lines
    assert "pre " in lines[0] and "wait " in lines[0]
    recs = (tmp_path / "gc.jsonl").read_text().splitlines()
    assert len(recs) == 1 and '"r": 1' in recs[0]
    c.uninstall()
    assert fg.callbacks == []


def test_gc_freeze_policy():
    fg, lines = FakeGC(thr=(700, 10, 10)), []
    c = H1.GcCtl(freeze=True, freeze_at=3, cap=20, log=lines.append, gcmod=fg, clock=Clock())
    for _ in range(2):
        c.round_begin()
    assert not c.frozen and fg.enabled
    c.round_begin()
    assert c.frozen and not fg.enabled and fg.frozen and fg.collected == [2] and c.thr == (700, 10, 10)
    fg.collected.clear()
    fg.count = [500, 0, 0]
    c.safe_point()
    assert fg.collected == []  # below threshold0
    fg.count = [701, 3, 0]
    c.safe_point()
    assert fg.collected == [0]
    fg.count = [701, 11, 2]
    c.safe_point()
    assert fg.collected == [0, 1]
    fg.count = [10, 0, 11]
    c.safe_point()
    assert fg.collected == [0, 1, 2]
    # guard: only past cap x threshold0
    fg.collected.clear()
    fg.count = [700 * 20, 0, 0]
    c.guard()
    assert fg.collected == []
    fg.count = [700 * 20 + 1, 0, 0]
    c.guard()
    assert fg.collected == [0]


def test_gc_off_is_inert():
    fg = FakeGC()
    c = H1.GcCtl(gcmod=fg, clock=Clock())
    c.install()
    assert not c.active and fg.callbacks == []
    for _ in range(100):
        c.round_begin()
        c.safe_point()
        c.guard()
    assert fg.collected == [] and fg.enabled and c.rounds == 0


def test_gc_real_process():
    """the real gc module in a fresh interpreter: probe sees explicit and automatic collections; freeze disables automatic collection, the safe
    point runs the young collection once its threshold is passed"""
    code = textwrap.dedent(
        """
        import gc, sys
        from models.demos.blackhole.deepseek_v41_flash.tt import host1 as H1
        lines = []
        c = H1.GcCtl(probe=True, freeze=True, freeze_at=2, every=0, log=lines.append)
        c.install()
        c.round_begin()
        junk = [[i] for i in range(20000)]  # container allocations: automatic gen-0 collections while enabled
        c.round_begin()  # freezes
        assert c.frozen and not gc.isenabled() and gc.get_freeze_count() > 0
        n_before = len(c._cur)
        junk2 = [[i] for i in range(5000)]  # no automatic collection now
        assert gc.get_count()[0] > c.thr[0]
        assert len(c._cur) == n_before
        c.safe_point()
        assert gc.get_count()[0] < c.thr[0] and len(c._cur) == n_before + 1 and c._cur[-1][2] == "safe"
        c.round_begin()
        w = c.win
        assert w["n"][0] >= 2 and w["by_phase"]["safe"] > 0, w
        print("OK", w["n"], round(w["by_phase"]["safe"], 3))
        """
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("DSV41_HOST1_")}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout + p.stderr
