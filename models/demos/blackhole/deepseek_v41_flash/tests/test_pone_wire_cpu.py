# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""G0 (pone wire, CPU, no device, no ttnn import): tt/pone_wire.py composed under tt/pone_driver.PPrefill.

  * composition of the flags (DSV41_PONE=1: setdefault, explicit values win, contradictions refused; off: nothing);
  * the zone flags of every chunk == tail's p_tail.zone_plan (DECODER_SKIP=exact, R = 3072) for many prompt lengths;
  * the ring hand-off: every layer's window rows [n - 128, n) for ANY n (also n % 64 != 0, n < 128) from the owner chip's copy
    (the other chips hold stale rows) -> the store's put_carry in natural order; a ring that misses a row is refused;
  * per-user lifecycle through PPrefill (one P chunk per prefill step, as the plugin's step unit): store bound once per
    request with the total, the tail bound and finished on the final chunk's start, keep_last_out only on the final chunk,
    the Engram history row == the token map of the prompt, the first token, the slot free again;
  * abort / preempt in every state (BOUND, PREFILL, FINAL, DECODE): the store's and the tail's binding, the P slot and a kept
    last output released; the next request on the user works; a second request while one is in prefill is refused (Phase A);
  * allocation order: everything the backend keeps is made in its constructor; a request leaves no device tensor alive
    (fake ttnn live set back to the constructor's); P's input of every chunk is freed;
  * the APC wrapper: ApcBackend(PoneBackend) with a stand-in APC (bind before the store, publish after each chunk, no hits
    while the store cannot resume), rel7's own PagedApc refused.

    PYTHONPATH=<stub ttnn dir>:<tree> python -m pytest --noconftest -p no:cacheprovider -q tests/test_pone_wire_cpu.py
"""

import os
import types

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW
from models.demos.deepseek_v41_flash_d_p.tt import store_api, tail_api

SP, TP = 4, 8
CHIPS = SP * TP
CH = 5120
OWN = CH // CHIPS  # P's own-rows block (160 rows a chip at 5120 on 4x8)
W = 4  # window row width in the fake (the real rows are 512 wide; nothing here looks inside a row)
NL = 40


# ============================================================================================================ fake ttnn (data per chip)
class _T:
    n = 0

    def __init__(self, ft, d, host=False, dtype=None, layout=None, alias=None):
        _T.n += 1
        self.ft, self.d, self.host, self.dtype, self.layout = ft, d, host, dtype, layout
        self.buf = alias.buf if alias is not None else {"uid": _T.n, "alive": True}
        if not host and alias is None:
            ft.live[self.buf["uid"]] = self

    @property
    def shape(self):
        return tuple(self.d[0].shape)

    def is_allocated(self):
        return self.buf["alive"]

    def buffer_address(self):
        return self.buf["uid"]


class FT:
    ROW_MAJOR_LAYOUT, TILE_LAYOUT, DRAM_MEMORY_CONFIG = "rm", "tile", "dram"
    uint32, bfloat16 = "u32", "bf16"

    def __init__(self):
        self.live = {}
        self.events = 0
        self.h2d = 0

    def ReplicateTensorToMesh(self, md):
        return ("rep",)

    def from_torch(self, x, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        return _T(self, [x.clone() for _ in range(CHIPS)], host=device is None, dtype=dtype, layout=layout)

    def copy_host_to_device_tensor(self, host, dev):
        assert host.host and dev.is_allocated() and host.shape == dev.shape, (host.shape, dev.shape)
        for c in range(CHIPS):
            dev.d[c].copy_(host.d[c])
        self.h2d += 1

    def deallocate(self, t):
        assert t.buf["alive"], "double free"
        t.buf["alive"] = False
        self.live.pop(t.buf["uid"], None)

    def to_layout(self, t, layout, memory_config=None):
        assert t.is_allocated()
        return _T(self, [x.clone() for x in t.d], dtype=t.dtype, layout=layout)

    def reshape(self, t, shape):
        assert t.is_allocated()
        return _T(self, [x.reshape(shape) for x in t.d], dtype=t.dtype, layout=t.layout, alias=t)

    def embedding(self, ids, table, layout=None):
        assert ids.is_allocated() and table.is_allocated()
        return _T(
            self, [table.d[c][ids.d[c].long().reshape(-1)].unsqueeze(0).clone() for c in range(CHIPS)], layout=layout
        )

    def record_event(self, md, cq):
        self.events += 1
        return ("ev", self.events)

    def event_synchronize(self, ev):
        pass

    def synchronize_device(self, md):
        pass


class _MD:
    shape = (SP, TP)


# ============================================================================================================ fake P (runtime, rings)
def wval(L, p):
    """the window row P computes for position p of layer L (a function of both)"""
    return torch.full((W,), float(L * 1_000_000 + p))


class FakeRing:
    """WindowRing's bookkeeping (pos / vend / own per 32-row block, d_p tt/attention.WindowRing.plan / holds) over per-chip data: an owned
    block is written on its owner chip only (the others keep stale rows), an unowned (None) one on every chip"""

    BLOCKS = PW.RING // 32

    def __init__(self, ft):
        self.ft = ft
        self.t = ft.from_torch(torch.full((1, 1, PW.RING, W), -7.0), device=_MD())
        self.reset()

    def reset(self):
        self.pos, self.vend, self.own = [None] * self.BLOCKS, [0] * self.BLOCKS, [None] * self.BLOCKS

    def holds(self, p0, p1):
        for p in range(p0, p1, 32):
            j = (p // 32) % self.BLOCKS
            if self.pos[j] != p or self.vend[j] < min(p + 32, p1):
                return False
        return True

    def write(self, L, p0, n, valid, owner):
        for q in range(p0, p0 + n, 32):
            j = (q // 32) % self.BLOCKS
            self.pos[j], self.vend[j], self.own[j] = q, max(q, min(q + 32, valid)), owner
            rows = torch.stack([wval(L, p) if p < valid else torch.zeros(W) for p in range(q, q + 32)])
            for c in range(CHIPS):
                tgt = self.t.d[c][0, 0, q % PW.RING : q % PW.RING + 32]
                tgt.copy_(rows if owner is None or owner == c else torch.full_like(rows, -1.0))


class FakeWC:
    def __init__(self, ft):
        self.ft = ft
        self.ring = FakeRing(ft)

    def _gather_all(self, t):
        """[1, 1, n, W] per chip -> [1, 1, CHIPS n, W] on every chip, chip-linear (d_p TtWindowCache._gather_all)"""
        cat = torch.cat([t.d[c] for c in range(CHIPS)], dim=-2)
        return _T(self.ft, [cat.clone() for _ in range(CHIPS)], layout=t.layout)


class _Cfg:
    def __init__(self, max_seq, chunk):
        self.max_seq_len, self.chunk_size = max_seq, chunk


class FakeRuntime:
    """d_p DS41PrefillRuntime: prefill_chunk writes every layer's window rows of the chunk (DECODER_SKIP=exact: the decoder layers 20-39
    only on zone chunks, their windows truncated at the zone's first chunk), keeps the last output when asked"""

    def __init__(self, ft, owner, nl=NL, max_seq=1044480, decoder_from=20):
        self.ft, self.config = ft, _Cfg(max_seq, CH)
        self.layer_ids = list(range(nl))
        self.decoder = [L for L in self.layer_ids if L >= decoder_from]
        self.states = {}
        self.calls = []
        self.keep_last_out, self.last_out = False, None
        self.owner = owner  # (L, q - lo) -> owner chip or None
        self.expect_store = self.expect_tail = None
        self.state(None, 0)  # (the slot's window rings: P's load-time buffers)

    def state(self, kv, slot):
        if slot not in self.states:
            st = type("S", (), {})()
            st.window = {L: FakeWC(self.ft) for L in self.layer_ids}
            self.states[slot] = st
        return self.states[slot]

    def prefill_chunk(
        self,
        inp,
        kv,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        last=None,
        global_write_start=None,
        req_ids=None,
        vis=None,
    ):
        assert inp.is_allocated() and global_write_start == actual_start
        assert store_api.active() is self.expect_store, "the store must be installed for the chunk"
        assert tail_api.active() is self.expect_tail, "the tail must be installed for the chunk"
        lo, hi = int(actual_start), int(actual_end)
        self.calls.append(
            dict(slot=slot_id, lo=lo, hi=hi, last=last, keep=self.keep_last_out, ids=req_ids is not None, vis=vis)
        )
        st = self.state(kv, slot_id)
        if lo == 0:  # (a request starts: start class 0 everywhere)
            st.dec_started = False
            for wc in st.window.values():
                wc.ring.reset()
        zone_first = last is None and not getattr(st, "dec_started", False)
        for L in self.layer_ids:
            if L in self.decoder and last is False:
                continue
            wc = st.window[L]
            if L in self.decoder and zone_first:
                wc.ring.reset()  # (the decoder's windows truncated at the zone's first chunk)
            for q in range(lo, hi, 32):
                wc.ring.write(L, q, 32, hi, self.owner(L, q - lo))
        if last is None:
            st.dec_started = True
        if self.keep_last_out:
            self.last_out = self.ft.from_torch(torch.full((1, 4), float(hi)), device=_MD())


class FakeModelP:
    def __init__(self, ft, decoder):
        self.ft, self.decoder = ft, decoder

    def free(self, h):
        self.ft.deallocate(h)


class FakeP:
    def __init__(self, ft, owner, nl=NL, max_seq=1044480):
        self.runtime = FakeRuntime(ft, owner, nl=nl, max_seq=max_seq)
        self.model = FakeModelP(ft, self.runtime.decoder)
        self.kv, self.chunk, self.sp, self.ids_ctx = object(), CH, SP, object()


# ============================================================================================================ fake store / tail / rel7
class FakeStore:
    def __init__(self, ft):
        self.ft, self.binding = ft, None
        self.carry = {}  # (user, layer) -> (end, rows [128, W] of chip 0)
        self.log = []

    def bind(self, user, row, write_from, total, in_zone=False, tag=None):
        assert self.binding is None, f"already bound to {self.binding}"
        self.binding = store_api.Binding(user, user // 2 if row is None else row, write_from, total, in_zone)
        self.log.append(("bind", user, total))
        self.tags = getattr(self, "tags", []) + [(int(user), int(write_from), tag)]
        return self.binding

    def chunk(self, lo, hi, S):
        assert self.binding is not None and hi <= self.binding.total and S == CH
        self.log.append(("chunk", self.binding.user, lo, hi))

    def put_carry(self, L, rows, end, order="natural"):
        assert self.binding is not None and order == "natural" and rows.is_allocated()
        assert rows.shape == (1, 1, 128, W), rows.shape
        for c in range(1, CHIPS):
            assert torch.equal(rows.d[c], rows.d[0]), "the carry must be the same on every chip"
        self.carry[(self.binding.user, L)] = (end, rows.d[0].reshape(128, W).clone())

    def finish(self):
        b, self.binding = self.binding, None
        self.log.append(("finish", b.user))
        return {"user": b.user}


class FakePending:
    """p_tail.PendingFirst's stand-in: holds a device tensor until ``result()`` (the one wait); records when it ran"""

    def __init__(self, tail, res):
        self.tail, self.res, self.waits = tail, res, 0
        self.held = tail.ft.from_torch(torch.zeros(4), device=_MD())

    def result(self):
        if self.waits == 0:
            self.tail.log.append(("wait", self.tail.store.binding is None))
            self.tail.ft.deallocate(self.held)
        self.waits += 1
        return self.res


class FakeTail:
    def __init__(self, ft, defer=False, store=None):
        self.ft, self.req = ft, None
        self.log = []
        self.defer, self.store, self.pending = defer, store, []

    def bind(self, user, n, want_logits=False, chunk=None):
        assert self.req is None, f"PTail: request {self.req} still bound"
        self.req = dict(user=int(user), n=int(n), want_logits=bool(want_logits), chunk=chunk)
        self.log.append(("bind", user, n))

    def unbind(self):
        self.req = None
        self.log.append(("unbind",))

    def finish(self, last_out, last_start):
        r = self.req
        assert r is not None and last_out is not None and last_out.is_allocated()
        n = r["n"]
        assert last_start <= n - 1 < last_start + CH, (last_start, n)
        self.log.append(("finish", r["user"], n, last_start, r["want_logits"]))
        self.req = None
        res = 1000 + n % 997, (torch.full((8,), float(n)) if r["want_logits"] else None)
        if self.defer:
            self.pending.append(FakePending(self, res))
            return self.pending[-1]
        return res


class FakeSt:
    def __init__(self, B, cap):
        self.cache = torch.zeros(B, cap, dtype=torch.long)
        self.token_map = (torch.arange(50000) * 7) % 1013
        self.DEAD = -1


class FakeRel7:
    def __init__(self, ft, B=8):
        self.md, self.B, self.U = _MD(), B, B // SP
        self.host_rows = object()
        self.hasher = type("H", (), {})()
        self.hasher.st = FakeSt(B, 70000)
        self.tap_n = {}
        self.released = []
        self.__dict__["apc_paged"] = None

    def release_user(self, b):
        self.released.append(int(b))

    def log(self, s):
        pass


def own_owner(L, o):
    """P's OWN_ROWS: the chip computing the row at chunk offset o; the decoder layers' rings replicated (variety: both read paths)"""
    return None if L >= 30 else (o // OWN) % CHIPS


@pytest.fixture
def expect_error():
    """Local stand-in of the repo conftest fixture (this hardware-free file runs with ``--noconftest``; the repo conftest opens a device)."""
    import contextlib
    import re

    @contextlib.contextmanager
    def expect_error_(error, message=""):
        try:
            yield
        except error as e:
            assert re.search(message, str(e)), f"{e!r} does not match {message!r}"
        else:
            raise AssertionError(f"{error} not raised")

    return expect_error_


@pytest.fixture
def env(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("DSV41_", "DS41_", "PONE_", "P7_", "BRINGUP_")):
            monkeypatch.delenv(k, raising=False)
    yield monkeypatch


def mk(ft=None, nl=NL, owner=own_owner, defer=False):
    ft = ft or FT()
    m = FakeRel7(ft)
    p = FakeP(ft, owner, nl=nl)
    st = FakeStore(ft)
    tl = FakeTail(ft, defer=defer, store=st)
    p.runtime.expect_store, p.runtime.expect_tail = st, tl

    def payload(ids, lo, hi):
        return ft.from_torch(torch.as_tensor(ids[lo:hi]), device=_MD())

    scratch = ft.from_torch(
        torch.zeros(1, 1, 128, W), device=_MD()
    )  # (the snapshot_n scratch: served.alloc_served on the device)
    be = PW.PoneBackend(
        m, p, st, tl, tt=ft, payload=payload, log=lambda s: None, carry=fake_select_carry(ft), snap_scratch=scratch
    )
    return ft, m, p, st, tl, be


def fake_select_carry(ft):
    """store_api.select_carry's algorithm on the fakes (the store's own G0 checks the real one against the ring at any n): the ring
    gathered over the mesh, ONE embedding through a persistent id table built from store_api.ring_select_ids. -> final_carry's
    (rows, "natural", owned=True)"""
    sel_t = ft.from_torch(torch.zeros(1, 128, dtype=torch.int32), device=_MD())

    def carry(wc, n, store, src, scratch=None, batch=0):
        sel = PW.ring_select_ids(wc.ring, n, CHIPS)
        ft.copy_host_to_device_tensor(ft.from_torch(sel.reshape(1, 128).to(torch.int32)), sel_t)
        tl = ft.to_layout(wc.ring.t, ft.TILE_LAYOUT)
        g = wc._gather_all(tl)
        rm = ft.to_layout(g, ft.ROW_MAJOR_LAYOUT)
        table = ft.reshape(rm, [CHIPS * 192, int(wc.ring.t.shape[-1])])
        rows = ft.embedding(sel_t, table, layout=ft.ROW_MAJOR_LAYOUT)
        out = ft.reshape(rows, [1, 1, 128, int(wc.ring.t.shape[-1])])
        for t in (tl, g, rm, rows):  # (each distinct buffer once: reshapes alias)
            if t.is_allocated() and t.buf["uid"] != out.buf["uid"]:
                ft.deallocate(t)
        return out, "natural", True

    carry.sel_t = sel_t
    return carry


def toks(seed, n):
    return torch.from_numpy(np.random.default_rng(seed).integers(1, 40000, n).astype(np.int64))


def pp_of(be):
    cap = PD.PCapacity(step_tokens=CH, sizes=(CH,), step_users=1, inflight=2)
    return PD.PPrefill(be, cap, release_user=None, log=lambda s: None)


def serve(pp, u, rid, t, start=0, stop_after=None, want_logits=False):
    """the plugin's steps for one request: one piece of <= 5120 per prefill step (non-final pieces exactly 5120)"""
    n = int(t.numel())
    lo, k, out = start, 0, None
    while lo < n:
        if stop_after is not None and k >= stop_after:
            return None
        hi = min(lo + CH, n)
        out = pp.run([(u, t, lo, hi)], {u: n}, {u: hi == n}, {u: rid}, None, want_logits)
        lo, k = hi, k + 1
    return out


# ============================================================================================================ tests
def test_compose_env_off_and_on(env, monkeypatch):
    for g_ in ("DSV41_PONE_TRACE_B", "DSV41_PONE_LANE"):  # (c7 turns these on: this test pins the off composition)
        monkeypatch.setitem(PW.GATES, g_, False)
    e = {}
    assert PW.compose_env(e, log=lambda s: None) == {} and e == {}
    e = {
        "DSV41_PONE": "1",
        "DSV41_ROPE_SHARD": "0",
        "DSV41_APC_PAGED": "1",
        "DS41_HISTORY_GATHER": "full",
        "DSV41_CKPT": "/ckpt",
    }
    got = PW.compose_env(e, log=lambda s: None)
    assert e["DS41_STORE"] == "paged" and e["DS41_DECODER_SKIP"] == "exact" and e["DS41_PREFILL_END"] == "end"
    assert e["DS41_DENSE_SRC"] == "rel7" and e["DS41_EXPERTS_SRC"] == "rel7" and e["DS41_ROPE_SRC"] == "rel7"
    assert (
        e["DSV41_PONE_APC"] == "1"
        and e["P7_P_LAYERS"] == "40"
        and e["DSV41_PONE_SIZES"] == "5120"
        and e["BRINGUP_HF"] == "/ckpt"
        and e["PONE_STORE_CARRY_SRC"] == "auto"
        and e["PONE_STORE_SNAP_AT"] == "n"  # (composed: g3e's device ring gate, rep 4 vs rep 5 bit-exact)
        and e["DS41_TP_Q_CHAIN"] == "on"
        and e["PONE_P_TRACE_RUN"] == "1"
        and e["PONE_P_TRACE"] == "1"
        and e["PONE_P_TRACE_HIST"] == "full"
        and e["PONE_P_IND_FABRIC"] == "1"
        and e["PONE_P_IND_CARRY"] == "1"
        and e["PONE_STORE_KEY_IDS"] == "refresh"
        and e["PONE_STORE_IDS_DATA"] == "1"
        and e["DS41_TP_WO_A_K0"] == "on"
        and e["PONE_TAIL_STAIR"] == "split"
        and e["PONE_WIRE_RING_LOADER"] == "1"
        and e["DS41_TP_OUT_CHAIN"] == "bfp8"
        and e["DSV41_PONE_DEFER_READ"] == "1"
    )
    assert e["DS41_HISTORY_GATHER"] == "full" and "DS41_HISTORY_GATHER" not in got  # (an explicit value wins)
    assert PW.check_env(e)
    e2 = {"DSV41_PONE": "1"}
    PW.compose_env(e2, log=lambda s: None)
    assert (
        e2["DS41_ROPE_SRC"] == "own" and "DSV41_PONE_APC" not in e2
    )  # (rope shard on: P's own tables; no paged APC: no PoneApc)
    # Phase A overrides of rel7-prefill-era catalog values (logged), only under DSV41_PONE=1
    lines = []
    e3 = {"DSV41_PONE": "1", "DSV41_APC_PAGED_XROW": "1", "DSV41_UNI_COPY_LAYERS": "auto"}
    PW.compose_env(e3, log=lines.append)
    assert (
        e3["DSV41_APC_PAGED_XROW"] == "0" and e3["DSV41_UNI_COPY_LAYERS"] == "" and any("overrides" in s for s in lines)
    )
    e4 = {"DSV41_APC_PAGED_XROW": "1", "DSV41_UNI_COPY_LAYERS": "auto"}
    PW.compose_env(e4, log=lines.append)
    assert e4 == {"DSV41_APC_PAGED_XROW": "1", "DSV41_UNI_COPY_LAYERS": "auto"}
    # Phase B (apc 12-03 23:19Z): the XROW=0 force is dropped, cross-row hits composed on with the catalog's bounds (an explicit value wins)
    e5 = {"DSV41_PONE": "1", "PONE_WIRE_RESUME": "1", "DSV41_UNI_COPY_LAYERS": "auto"}
    PW.compose_env(e5, log=lambda s: None)
    assert (e5["DSV41_APC_PAGED_XROW"], e5["DSV41_APC_PAGED_XROW_MIN"], e5["DSV41_APC_PAGED_XROW_MAX"]) == (
        "1",
        "2048",
        "1048576",
    )
    assert e5["DSV41_UNI_COPY_LAYERS"] == ""  # (the other Phase A force stays)
    e6 = {"DSV41_PONE": "1", "PONE_WIRE_RESUME": "1", "DSV41_APC_PAGED_XROW": "1", "DSV41_APC_PAGED_XROW_MAX": "65536"}
    PW.compose_env(e6, log=lambda s: None)
    assert e6["DSV41_APC_PAGED_XROW"] == "1" and e6["DSV41_APC_PAGED_XROW_MAX"] == "65536"


def test_compose_images_on_p(env, expect_error):
    """DSV41_PONE_IMAGES=1 (tail owns vision on P, 12-03): P_VIS=1 composed (vision_install_hook installs VisionP only with it); refused without
    DSV41_VISION=1 or with an explicit P_VIS=0; nothing composed for images without the switch."""
    e = {"DSV41_PONE": "1", "DSV41_VISION": "1"}
    PW.compose_env(e, log=lambda s: None)
    assert "P_VIS" not in e
    e = {"DSV41_PONE": "1", "DSV41_PONE_IMAGES": "1", "DSV41_VISION": "1"}
    got = PW.compose_env(e, log=lambda s: None)
    assert e["P_VIS"] == "1" and got["P_VIS"] == "1"
    assert PW.check_env(e)
    for bad in ({"DSV41_VISION": "0"}, {"P_VIS": "0"}):
        e = {"DSV41_PONE": "1", "DSV41_PONE_IMAGES": "1", "DSV41_VISION": "1", **bad}
        PW.compose_env(e, log=lambda s: None)
        with expect_error(ValueError, "DSV41_PONE_IMAGES=1 needs"):
            PW.check_env(e)


@pytest.mark.parametrize(
    "bad",
    [
        {"DS41_STORE": "slab"},
        {"DS41_DECODER_SKIP": "decode"},
        {"DS41_PREFILL_END": "cap"},
        {"DS41_TRACE_SAFE": "off"},
        {"DS41_ROPE_SRC": "rel7", "DSV41_ROPE_SHARD": "1"},
        {"DSV41_APC_PAGED": "1", "DSV41_PONE_APC": "0"},
        {"PONE_STORE_CARRY_SRC": "ring"},
    ],
)
def test_check_env_refuses_contradictions(env, expect_error, bad):
    e = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0", **bad}
    PW.compose_env(e, log=lambda s: None)
    with expect_error(ValueError, "DSV41_PONE=1"):
        PW.check_env(e)


@pytest.mark.parametrize("n", [100, 2560, 2668, 3072, 5120, 5121, 6000, 8191, 10240, 12017, 17920, 189336, 1044480])
def test_zone_flags_equal_the_tails_zone_plan(env, n):
    plan = PT.zone_plan(n, CH)
    lo = 0
    for zlo, zhi, last in plan:
        assert (lo, min(lo + CH, n)) == (zlo, zhi)
        assert PW.zone_flag(zlo, zhi, n, PT.zone_rows()) is last
        lo = zhi


@pytest.mark.parametrize("n", [1, 64, 127, 128, 129, 1000, 5120, 5121, 5183, 6000, 10239, 12017])
def test_ring_select_owner_rows_for_any_n(env, n):
    ft = FT()
    wc = FakeWC(ft)
    lo = (n - 1) // CH * CH
    if lo:  # (the chunk before: its last rows may be in the window)
        for q in range(lo - CH, lo, 32):
            wc.ring.write(3, q, 32, lo, own_owner(3, q - (lo - CH)))
    for q in range(lo, n, 32):
        wc.ring.write(3, q, 32, n, own_owner(3, q - lo))
    sel = PW.ring_select_ids(wc.ring, n, CHIPS)
    cat = torch.cat([wc.ring.t.d[c][0, 0] for c in range(CHIPS)])
    for i in range(128):
        p = n - 128 + i
        if p >= 0:
            assert torch.equal(cat[int(sel[i])], wval(3, p)), (n, i, p)


def test_ring_select_refuses_missing_rows(env, expect_error):
    ft = FT()
    wc = FakeWC(ft)
    for q in range(5120, 5120 + 64, 32):
        wc.ring.write(0, q, 32, 5120 + 64, 0)
    with expect_error(ValueError, "does not hold"):
        PW.ring_select_ids(wc.ring, 5120 + 200, CHIPS)


@pytest.mark.parametrize("n", [1000, 2560, 5120, 5121, 6000, 12017, 17920, 23000])
def test_request_through_pprefill(env, n):
    ft, m, p, st, tl, be = mk()
    base = set(ft.live)
    pp = pp_of(be)
    t = toks(n, n)
    u, rid = 5, f"r{n}"
    out = serve(pp, u, rid, t, want_logits=(n % 2 == 1))
    assert out[u][0] == 1000 + n % 997 and (out[u][1] is not None) == (n % 2 == 1)
    assert pp.lc.state(u) == "DECODE"
    # one P chunk a step, zone flags = zone_plan, keep_last_out only on the final chunk, ids from the caller
    plan = PT.zone_plan(n, CH)
    calls = p.runtime.calls
    assert [(c["lo"], c["hi"], c["last"]) for c in calls] == plan
    assert [c["keep"] for c in calls] == [False] * (len(plan) - 1) + [True] and all(c["ids"] for c in calls)
    # the store: bound once with the total, every chunk, finished; the tail: bound once, finished on the final chunk's start
    assert (
        st.log[0] == ("bind", u, n)
        and st.log[-1] == ("finish", u)
        and [x for x in st.log if x[0] == "bind"] == [st.log[0]]
    )
    assert [x[2:] for x in st.log if x[0] == "chunk"] == [(lo, hi) for lo, hi, _ in plan]
    assert tl.log == [("bind", u, n), ("finish", u, n, plan[-1][0], n % 2 == 1)]
    # rings: every layer's rows [n - 128, n) exactly (the owner's copy), natural order
    for L in range(NL):
        end, rows = st.carry[(u, L)]
        assert end == n
        for i in range(128):
            pos = n - 128 + i
            if pos >= 0:
                assert torch.equal(rows[i], wval(L, pos)), (L, i, pos)
    # Engram history = rel7's token map of the prompt
    assert torch.equal(m.hasher.st.cache[u, :n], m.hasher.st.token_map[t])
    # nothing left alive, the slot free, the hooks uninstalled
    assert set(ft.live) == base, f"leaked {sorted(set(ft.live) - base)}"
    assert be.free_slots == [0] and not be.req and p.runtime.last_out is None and not p.runtime.keep_last_out
    assert store_api.active() is None and tail_api.active() is None


def test_requests_in_sequence_reuse_the_slot(env):
    ft, m, p, st, tl, be = mk()
    pp = pp_of(be)
    for k, (u, n) in enumerate([(0, 7000), (1, 12345), (0, 300)]):
        if pp.lc.state(u) != "FREE":
            pp.abort(u)
        out = serve(pp, u, f"q{k}", toks(k, n))
        assert out[u][0] == 1000 + n % 997
        assert st.carry[(u, 39)][0] == n
    assert be.stats["requests"] == 3 and be.stats["aborts"] == 0


@pytest.mark.parametrize("stop_after", [0, 1, 2, 3, "final", "decode"])
def test_abort_in_every_state_releases(env, stop_after):
    ft, m, p, st, tl, be = mk()
    base = set(ft.live)
    pp = pp_of(be)
    u, n = 3, 3 * CH + 2560
    t = toks(1, n)
    if stop_after == "decode":
        serve(pp, u, "a", t)
        want = "DECODE"
    elif stop_after == "final":
        # the final step's chunk enqueued and finished on the device side, the first token not taken yet: abort between
        for lo in range(0, n - 2560, CH):
            pp.run([(u, t, lo, lo + CH)], {u: n}, {u: False}, {u: "a"})
        be.chunk(u, t, n - 2560, n, CH, True, None, False)  # (FINAL on the backend: done[u] holds the token)
        pp.lc.enqueue(u, n - 2560, n, True)
        want = "FINAL"
    else:
        if stop_after == 0:
            pp.lc.bind(u, "a", 0, n)
            be.begin(u, "a", 0, n, False)
            want = "BOUND"
        else:
            serve(pp, u, "a", t, stop_after=stop_after)
            want = "PREFILL"
    assert pp.lc.state(u) == want
    assert pp.abort(u) == want
    assert st.binding is None and tl.req is None and be.free_slots == [0] and not be.req and not be.done
    assert p.runtime.last_out is None and not p.runtime.keep_last_out
    assert set(ft.live) == base, f"leaked {sorted(set(ft.live) - base)}"
    # the user takes the next request
    out = serve(pp, u, "b", toks(2, 4000))
    assert out[u][0] == 1000 + 4000 % 997


@pytest.mark.parametrize("want_logits", [False, True])
def test_deferred_read_is_waited_once_at_the_end_of_the_final_step(env, want_logits):
    """DSV41_PONE_DEFER_READ=1 (p_tail.PendingFirst): the final chunk returns with the first token's read pending; the store's finish runs
    before the one wait, which PPrefill's ``first`` does inside the same step; the held device tensors are gone after it
    """
    ft, m, p, st, tl, be = mk(defer=True)
    base = set(ft.live)
    pp = pp_of(be)
    n = 2 * CH + 77
    out = serve(pp, 4, "d", toks(3, n), want_logits=want_logits)
    assert out[4][0] == 1000 + n % 997 and (out[4][1] is not None) == want_logits
    assert len(tl.pending) == 1 and tl.pending[0].waits == 1
    assert tl.log[-1] == ("wait", True)  # (after the store's finish)
    assert pp.lc.state(4) == "DECODE" and not be.done and be.stats["first_wait_ms"] >= 0.0
    assert set(ft.live) == base, f"leaked {sorted(set(ft.live) - base)}"


def test_deferred_read_pending_at_abort_is_waited_and_freed(env):
    ft, m, p, st, tl, be = mk(defer=True)
    base = set(ft.live)
    pp = pp_of(be)
    u, n = 2, CH + 300
    t = toks(4, n)
    pp.run([(u, t, 0, CH)], {u: n}, {u: False}, {u: "x"})
    be.chunk(u, t, CH, n, CH, True, None, False)
    pp.lc.enqueue(u, CH, n, True)
    assert tl.pending and tl.pending[0].waits == 0
    assert pp.abort(u) == "FINAL"
    assert tl.pending[0].waits == 1 and not be.done
    assert set(ft.live) == base, f"leaked {sorted(set(ft.live) - base)}"


def test_carries_go_through_the_stores_final_carry(env, monkeypatch):
    """default (no stand-in): every layer's carry is store_api.final_carry(wc, n, store, carry_source()); a store-owned buffer
    (snapshot order, owned False) is handed to put_carry and never freed, an owned one (natural order) is freed after put_carry
    """
    from models.demos.deepseek_v41_flash_d_p.tt import store_api as SA

    ft, m, p, st, tl, be = mk()
    be._final_carry = None
    fsc = fake_select_carry(ft)
    keep = ft.from_torch(torch.zeros(1, 1, 128, W), device=_MD())  # (the store's carry_buf)
    base = set(ft.live)
    calls, batches = [], []

    def final_carry(wc, n, store, src, scratch=None, batch=0):
        calls.append((n, store is st, src))
        batches.append(batch)
        assert scratch is be.snap_scratch
        if n % 64 == 0:
            return keep, "snapshot", False
        rows, _, owned = fsc(wc, n, store, "auto")
        return rows, "natural", owned

    monkeypatch.setattr(SA, "final_carry", final_carry)
    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.delenv("PONE_STORE_CARRY_SRC", raising=False)
    orders = []
    put = st.put_carry

    def put_carry(L, rows, end, order="natural"):
        orders.append(order)
        if order == "natural":
            return put(L, rows, end, order)
        assert rows is keep and rows.is_allocated()

    st.put_carry = put_carry
    pp = pp_of(be)
    for k, n in enumerate((2 * CH + 64 * 3, 2 * CH + 77)):  # (one request ends on a block, one does not)
        calls.clear()
        orders.clear()
        serve(pp, k, f"c{k}", toks(k, n))
        assert calls == [(n, True, "auto")] * NL and batches == list(range(NL))  # (one scratch batch a layer)
        batches.clear()
        assert orders == (["snapshot"] if n % 64 == 0 else ["natural"]) * NL
    assert keep.is_allocated()
    assert be.stats["carry_snapshot"] == NL and be.stats["carry_natural"] == NL
    for u in (0, 1):
        pp.abort(u)
    assert set(ft.live) == base, f"leaked {sorted(set(ft.live) - base)}"


def test_carries_batched_through_final_carries(env, monkeypatch):
    """PONE_STORE_CARRY_BATCH=1 (composed, store 29223d90bac) and a store with carry_all: the request's final carries are ONE
    store_api.final_carries over P's layers in layer_ids order (block k = layer k), fc = the store's final_carry with this layer's
    scratch batch (snapshot_n), the wire's _free_carry; no per-layer put_carry. Without carry_all: the per-layer loop.
    """
    from models.demos.deepseek_v41_flash_d_p.tt import store_api as SA

    assert ("PONE_STORE_CARRY_BATCH", "1") in [(k, v) for k, v, _ in PW.composed_flags({})]
    assert ("PONE_STORE_LOAD_BATCH", "1") in [(k, v) for k, v, _ in PW.composed_flags({})]
    monkeypatch.setenv("PONE_STORE_CARRY_BATCH", "1")
    ft, m, p, st, tl, be = mk()
    be._final_carry = None
    got = []

    def final_carries(windows, layers, n, store, src=None, fc=None, fc_kw=None, free=None):
        got.append((list(layers), n, store is st, src, fc is SA.final_carry, free == be._free_carry))
        assert [fc_kw(k) for k in range(2)] == [{"scratch": be.snap_scratch, "batch": k} for k in range(2)]
        assert all(int(L) in windows for L in layers)
        return {int(L): "natural" for L in layers}

    monkeypatch.setattr(SA, "final_carries", final_carries)
    puts = []
    st.put_carry = lambda *a, **k: puts.append(a)
    st.carry_all = object()
    pp = pp_of(be)
    n = 2 * CH + 77
    serve(pp, 0, "b", toks(3, n))
    layers = list(p.runtime.layer_ids)
    assert got == [(layers, n, True, SA.carry_source(), True, True)] and puts == []
    assert be.stats["carries"] == NL and be.stats["carry_natural"] == NL
    st.carry_all = None  # (no carry batch attached: the per-layer path)
    be._final_carry = lambda wc, n, store, src, scratch=None, batch=0: ("rows", "natural", False)
    got.clear()
    serve(pp, 1, "c", toks(4, n))
    assert got == [] and len(puts) == NL


def test_apc_halo_hooks_over_the_users_slot(env, monkeypatch, expect_error):
    """apc A-9 row 1 (pb3 [M .32]: without them "halo records 0 taps 0 (missed 8)", every turn-2 lookup missed): PoneBackend's halo_rows /
    free_rows / tap_arm / tap_disarm over the user's P slot's window caches ({layer: cache}), also right after the final chunk released
    the request (ApcBackend commits then). A layer whose ring holds [at - 128, at) (a chunk end) takes the store's fixed-shape
    select_carry (pb5 F-S10: wc.carry's ring slices built a program per offset); any other (the tip tap: the pin) halo_tap's wc.carry.
    Under DSV41_PONE_APC=1 the warm runs them the way ApcBackend._one does (a tap at the tip inside the final chunk, the rows at every
    chunk end on the 512 grid and at the tap, freed, the tap disarmed)."""
    from models.demos.deepseek_v41_flash_d_p.tt import halo_tap, store_api

    ft, m, p, st, tl, be = mk()
    wins = p.runtime.state(p.kv, 0).window
    calls, asked = [], []
    monkeypatch.setattr(
        halo_tap,
        "rows",
        lambda w, at, layers: (asked.extend(("rows", at, L) for L in layers), {int(L): ("r", at) for L in layers})[1],
    )
    monkeypatch.setattr(
        store_api,
        "select_carry",
        lambda wc, at, store: (asked.append(("select", at, wc, wc.ring.holds(at - 128, at))), ("s", at))[1],
    )
    monkeypatch.setattr(
        halo_tap, "free", lambda w, got: calls.append(("free", w is wins, sorted({v[1] for v in got.values()})))
    )
    monkeypatch.setattr(halo_tap, "arm", lambda ws, at: (calls.append(("arm", ws == list(wins.values()), at)), True)[1])
    monkeypatch.setattr(halo_tap, "disarm", lambda ws: calls.append(("disarm", ws == list(wins.values()))))
    with expect_error(RuntimeError, "has no P slot"):
        be.halo_rows(3, 512, [0])
    pp = pp_of(be)
    n = 2 * CH + 700
    serve(pp, 3, "h", toks(5, n))
    assert be.req.get(3) is None  # (released by the final chunk)
    got = be.halo_rows(3, 2 * CH + 512, [0, 21])  # (the tip: no ring holds it -> halo_tap's wc.carry (the pin))
    assert asked == [("rows", 2 * CH + 512, 0), ("rows", 2 * CH + 512, 21)] and sorted(got) == [0, 21]
    be.free_rows(3, got)
    assert be.tap_arm(3, 2 * CH + 512) is True
    be.tap_disarm(3)
    assert calls == [("free", True, [2 * CH + 512]), ("arm", True, 2 * CH + 512), ("disarm", True)]
    calls.clear()
    asked.clear()
    monkeypatch.setenv("DSV41_PONE_APC", "1")
    be.warm(5, sizes=(n,))
    ends = [min(hi, n) for hi in PW.piece_ends(n, be.R, chunk=be.csize)]
    tip = n // 512 * 512
    want_at = [hi for hi in ends if hi % 512 == 0] + [
        tip
    ]  # (the APC asks only on the 512 grid: n itself is not asked, pb4)
    got_at = sorted({a[1] for a in asked})
    assert got_at == sorted(set(want_at)) and n not in got_at
    for (
        at
    ) in want_at:  # (every built layer once at each asked point: select where its ring holds the rows, else wc.carry)
        layers = sorted(int(L) for L in p.runtime.layer_ids)
        rows_l = sorted(a[2] for a in asked if a[0] == "rows" and a[1] == at)
        sel_wc = [a[2] for a in asked if a[0] == "select" and a[1] == at]
        sel_l = sorted(L for L, wc in wins.items() if any(wc is w for w in sel_wc))
        assert sorted(rows_l + sel_l) == layers, (at, rows_l, sel_l)
    assert all(a[3] for a in asked if a[0] == "select")  # (select only where the ring held the rows at the call)
    assert any(a[0] == "select" for a in asked)  # (the chunk ends: the fixed-shape select)
    assert ("arm", True, tip) in calls and calls[-1] == ("disarm", True)
    assert [c[2] for c in calls if c[0] == "free"] == [
        [at] for at in want_at
    ]  # (each asked point's rows freed, in order)
    calls.clear()
    asked.clear()
    monkeypatch.setenv("DSV41_PONE_APC", "0")
    be.warm(5, sizes=(n,))
    assert calls == [] and asked == []


def test_halo_rows_refuses_a_position_without_carry(env, monkeypatch, expect_error):
    """g4e2: an APC record asked the carry at a position no window holds any more (halo_tap's _ring_carry ValueError): halo_rows raises
    HaloRowsRefused (a ValueError the APC skips the record on), counts halo_rows_refused and frees the rows it had already selected
    """
    import types

    from models.demos.deepseek_v41_flash_d_p.tt import halo_tap, store_api

    ft, m, p, st, tl, be = mk()
    freed = []
    wins = {
        0: types.SimpleNamespace(ring=types.SimpleNamespace(holds=lambda a, b: True)),
        1: types.SimpleNamespace(ring=None),
    }
    monkeypatch.setattr(be, "_windows_of", lambda u: wins)
    monkeypatch.setattr(store_api, "select_carry", lambda wc, at, store: "sel0")
    monkeypatch.setattr(halo_tap, "free", lambda w, got: freed.append(dict(got)))

    def boom(w, at, layers):
        raise ValueError(f"carry [{at - 128}, {at}) not kept")

    monkeypatch.setattr(halo_tap, "rows", boom)
    with expect_error(PW.HaloRowsRefused, "refused"):
        be.halo_rows(3, 1536, [0, 1])
    assert be.stats["halo_rows_refused"] == 1 and freed == [{0: "sel0"}]
    monkeypatch.setattr(halo_tap, "rows", lambda w, at, layers: {L: f"tap{L}" for L in layers})
    assert be.halo_rows(3, 1536, [0, 1]) == {0: "sel0", 1: "tap1"}


def test_a_chunk_with_an_armed_tap_runs_eager(env, monkeypatch):
    """coordinator 12-04 ~06:00Z (TRACE_B + the APC tip record): a replayed trace writes the capture's pin rows, so a chunk with an armed
    halo tap (a window pin pointed at the tap position) runs eager (P's trace set off for that chunk, restored after, tap_eager_chunks);
    without a tap the same chunk keeps the trace set"""
    ft, m, p, st, tl, be = mk()
    n = 4 * CH + 1000
    t = toks(41, n)
    be.begin(1, "a", 0, n, False)
    rt = p.runtime
    rt.ptraces = pt = object()
    seen = []
    orig = rt.prefill_chunk
    rt.prefill_chunk = lambda *a, **k: (seen.append(rt.ptraces), orig(*a, **k))[1]
    be.chunk(1, t, 0, CH, CH, False, None, False)
    w0 = next(iter(be._windows_of(1).values()))
    w0._tap_pin_at = 7  # (armed by halo_tap.arm)
    be.chunk(1, t, CH, 2 * CH, CH, False, None, False)
    del w0._tap_pin_at
    be.chunk(1, t, 2 * CH, 3 * CH, CH, False, None, False)
    assert seen == [pt, None, pt] and rt.ptraces is pt and be.stats["tap_eager_chunks"] == 1
    monkeypatch.setenv(
        "PONE_P_TRACE_PIN", "1"
    )  # (c7: the pin's position is device data in the trace: an armed tap replays, no eager)
    w0._tap_pin_at = 7
    be.chunk(1, t, 3 * CH, 4 * CH, CH, False, None, False)
    del w0._tap_pin_at
    assert seen[-1] is pt and be.stats["tap_eager_chunks"] == 1


def test_switch_halos_dropped_at_release_and_after_warm(env):
    """store 17:25Z (latent wrong output): a user's switch halos never outlive its request: _release (finish, abort) and the warm drop them,
    through SwitchHalos.drop when the store has it, else its host bookkeeping held[(user, layer)]"""
    ft, m, p, st, tl, be = mk()

    class Halos:  # (store's bookkeeping only: no drop method)
        def __init__(self):
            self.held = {}

    sh = st.switch_halos = Halos()
    sh.held = {(3, 0): 512, (3, 21): 512, (4, 0): 1024}
    pp = pp_of(be)
    serve(pp, 3, "a", toks(6, CH + 300))
    assert sh.held == {(4, 0): 1024}  # (user 3's halos gone at its final chunk's release; user 4's kept)
    sh.held[(4, 21)] = 1024
    be.begin(4, "b", 0, 2 * CH, False)
    be.drop(4)  # (abort)
    assert sh.held == {}
    dropped = []

    class HalosDrop:
        held = {}

        def drop(self, u):
            dropped.append(u)

    st.switch_halos = HalosDrop()
    be.warm(7, sizes=(2560,))
    assert dropped and set(dropped) == {7}  # (every warm request's release + once after the warm)


def test_compose_env_installs_the_trace_overlap_logger(env, monkeypatch):
    """PONE_TRACE_OVERLAP=log | strict (perf-trace §12): compose_env (before rel7's first capture) installs the scratch-overlap logger on
    the process env only (pb7 [M .46]: nothing installed it); off / an explicit environ dict: never"""
    from models.demos.deepseek_v41_flash_d_p.tt import trace_overlap

    got = []
    monkeypatch.setattr(trace_overlap, "install", lambda log=print: got.append("install") or True)
    for k in [k for k, _, _ in PW.composed_flags({})]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DSV41_PONE", "1")
    monkeypatch.setenv("DSV41_ROPE_SHARD", "0")
    monkeypatch.delenv("PONE_TRACE_OVERLAP", raising=False)
    PW.compose_env(log=lambda s: None)
    assert got == []
    monkeypatch.setenv("PONE_TRACE_OVERLAP", "log")
    PW.compose_env(
        {"DSV41_PONE": "1", "PONE_TRACE_OVERLAP": "log"}, log=lambda s: None
    )  # (an explicit dict: no install)
    assert got == []
    PW.compose_env(log=lambda s: None)
    assert got == ["install"]


def test_split_log_one_line_per_request(env, monkeypatch):
    """PONE_WIRE_SPLIT_LOG=1 (coordinator 12-03 ~22:10Z, the g4b_b8_44g resume cost): one "pone wire split" line per request at its end with
    the bind's host time (and the store's bind stats), the per-chunk parts of the first 3 chunks (ids / store.chunk / input / prefill /
    Engram, eager or not), the totals and the final part (carries / tail / store finish); off: no line"""
    import json

    monkeypatch.setenv("PONE_WIRE_SPLIT_LOG", "1")
    ft, m, p, st, tl, be = mk()
    lines = []
    be.log = lines.append
    pp = pp_of(be)
    n = 3 * CH + 700
    serve(pp, 2, "s", toks(8, n))
    got = [json.loads(x.split("pone wire split: ", 1)[1]) for x in lines if x.startswith("pone wire split: ")]
    assert len(got) == 1, lines
    d = got[0]
    assert d["rid"] == "s" and d["start"] == 0 and d["total"] == n and d["end"] == "final"
    assert d["n_chunks"] == len(PW.piece_ends(n, be.R, chunk=CH)) and len(d["chunks"]) == 3
    assert all(k in d["chunks"][0] for k in ("ids", "store_chunk", "input", "prefill", "engram", "eager"))
    assert d["bind_ms"] >= 0 and "final_carries_ms" in d and "final_tail_ms" in d and "final_store_finish_ms" in d
    monkeypatch.setenv("PONE_WIRE_SPLIT_LOG", "0")
    ft, m, p, st, tl, be = mk()
    lines.clear()
    be.log = lines.append
    serve(pp_of(be), 2, "t", toks(8, n))
    assert not any(x.startswith("pone wire split: ") for x in lines)


def test_busy_slot_hands_the_request_back_to_retry_later(env, monkeypatch, expect_error):
    """rr (coordinator 12-03 ~22:30Z: no RAISE out of a step): when the one P slot's holder cannot park (here an image request), a new
    request's begin raises PD.PBusy; PPrefill ends that request's life (nothing computed), calls the retry hook with its id (the plugin's
    request_retry_later) and reports the row as (0, None) in ``retried``; the holder is untouched. A parked request whose next piece finds no
    slot is handed back the same way (its parked state and halos dropped). Without the hook PBusy stays loud."""
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    ft, m, p, st, tl, be = mk()
    st.resume_ok = lambda: True
    st.switch_halos = type("H", (), {"held": {}})()
    p.seed_history = lambda *a, **k: None
    p.carry_restored = lambda *a, **k: None
    asked = []
    cap = PD.PCapacity(step_tokens=CH, sizes=(CH,), step_users=1, inflight=2)
    pp = PD.PPrefill(be, cap, release_user=None, log=lambda s: None, retry=asked.append)
    nA, nB = 3 * CH + 700, 2 * CH + 300
    tA, tB = toks(1, nA), toks(2, nB)
    pp.run([(1, tA, 0, CH)], {1: nA}, {1: False}, {1: "A"}, None, False)
    be.req[1].img = True  # (the holder cannot park)
    out = pp.run([(2, tB, 0, CH)], {2: nB}, {2: False}, {2: "B"}, None, False)
    assert out[2] == (0, None) and pp.retried == {2} and asked == ["B"]
    assert pp.lc.state(2) == PD.FREE and 2 not in be.req and be.req[1].pos == CH  # (B computed nothing; A untouched)
    # a parked request's piece with the slot held by an unparkable one: handed back too
    be.req[1].img = False
    pp.run([(2, tB, 0, CH)], {2: nB}, {2: False}, {2: "B"}, None, False)  # (parks A)
    assert 1 in be.parked
    be.req[2].img = True
    out = pp.run([(1, tA, CH, 2 * CH)], {1: nA}, {1: False}, {1: "A"}, None, False)
    assert out[1] == (0, None) and pp.retried == {1} and asked == ["B", "A"]
    assert 1 not in be.parked and pp.lc.state(1) == PD.FREE and be.req[2].pos == CH
    # without the hook: loud
    pp.retry = None
    with expect_error(PD.PBusy, "no free P slot"):
        pp.run([(3, tA, 0, CH)], {3: nA}, {3: False}, {3: "C"}, None, False)
    assert pp.lc.state(3) == PD.FREE


def test_park_through_the_apc_for_an_image_holder(env, monkeypatch, expect_error):
    """rr integration (coordinator 12-04, apc e3554cfdba6): ApcBackend registers itself (set_apc); an image request holding the one P slot
    (the switch halos cannot carry it) parks through apc.park(user), called while its request is still bound (P's carry at c in its
    window), and unparks through apc.unpark(user) after the store's bind at c with the request bound again (the record's carry -> put_carry
    + carry_restored(rows=)); a text holder still parks through the switch halos; an APC refusal makes the new request's begin a PBusy
    """
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    ft, m, p, st, tl, be = mk()
    st.resume_ok = lambda: True
    st.switch_halos = type("H", (), {"held": {}})()
    p.seed_history = lambda *a, **k: None
    p.carry_restored = lambda *a, **k: None
    calls = []

    class Apc:
        refuse = None

        def park(self, u):
            calls.append(("park", u, u in be.req, be.req[u].pos if u in be.req else None))
            return self.refuse

        def unpark(self, u):
            calls.append(
                ("unpark", u, u in be.req, st.binding.user if st.binding is not None else None, st.binding.write_from)
            )
            return be.req[u].pos

    apc = Apc()
    be.set_apc(apc)
    pp = pp_of(be)
    nA, nB = 3 * CH + 700, 2 * CH + 300
    tA, tB = toks(1, nA), toks(2, nB)
    pp.run([(1, tA, 0, CH)], {1: nA}, {1: False}, {1: "A"}, None, False)
    be.req[1].img = True  # (an image request: no switch-halo park)
    pp.run([(2, tB, 0, CH)], {2: nB}, {2: False}, {2: "B"}, None, False)
    assert calls == [("park", 1, True, CH)] and be.parked[1].park_mode == "apc" and be.stats["parks_apc"] == 1
    pp.run(
        [(1, tA, CH, 2 * CH)], {1: nA}, {1: False}, {1: "A"}, None, False
    )  # (unparks A through the APC, parks B through the halos)
    assert calls[1] == ("unpark", 1, True, 1, CH) and be.parked[2].park_mode == "halo" and be.stats["parks_halo"] == 1
    assert be.req[1].pos == 2 * CH
    # an APC refusal: no holder can park -> PBusy for the newcomer
    pp.abort(2)
    apc.refuse = "nocommit"
    with expect_error(PD.PBusy, "APC park refused: nocommit"):
        be.begin(3, "C", 0, nB, False)
    assert 1 in be.req and be.req[1].pos == 2 * CH  # (A untouched)
    pp.abort(1)
    assert be.free_slots == [0] and be.parked == {}


def test_rr_schedule_simulation_completes_every_request(env, monkeypatch):
    """rr end to end on the CPU fakes (coordinator 12-04): a plugin-like rr scheduler (one piece a step, round robin over the live requests)
    drives PPrefill over one P slot with 3 text requests and 1 image-like request (unparkable: no APC registered). Text holders park /
    unpark through the switch halos; a newcomer that meets the unparkable holder is handed back (retry hook: back of the queue, restarted
    from 0 as the plugin's preempt does without an APC hit); every request ends with its own first token and nothing is left bound
    """
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    ft, m, p, st, tl, be = mk()
    st.resume_ok = lambda: True
    st.switch_halos = type("H", (), {"held": {}})()
    p.seed_history = lambda *a, **k: None
    p.carry_restored = lambda *a, **k: None
    retried = []
    cap = PD.PCapacity(step_tokens=CH, sizes=(CH,), step_users=1, inflight=2)
    pp = PD.PPrefill(be, cap, release_user=None, log=lambda s: None, retry=retried.append)
    reqs = {
        u: dict(rid=f"r{u}", t=toks(10 + u, n), n=n, lo=0, img=(u == 1))
        for u, n in ((1, 2 * CH + 900), (2, 3 * CH + 100), (3, CH + 700), (4, 2 * CH + 50))
    }
    plans = {u: [min(e, r["n"]) for e in PW.piece_ends(r["n"], be.R, chunk=CH)] for u, r in reqs.items()}
    queue, done, steps = [1, 2, 3, 4], {}, 0
    while queue and steps < 200:
        steps += 1
        u = queue.pop(0)
        r = reqs[u]
        hi = next(e for e in plans[u] if e > r["lo"])
        out = pp.run([(u, r["t"], r["lo"], hi)], {u: r["n"]}, {u: hi == r["n"]}, {u: r["rid"]}, None, False)
        if u in pp.retried:  # (handed back: the plugin preempts it, it restarts from 0 later, behind the others)
            r["lo"] = 0
            queue.append(u)
            continue
        if r["img"] and u in be.req:
            be.req[u].img = True  # (the image-like request: unparkable while it holds the slot)
        r["lo"] = hi
        if hi == r["n"]:
            done[u] = out[u][0]
        else:
            queue.append(u)
    assert set(done) == {1, 2, 3, 4}, (done, steps)
    assert all(done[u] == 1000 + reqs[u]["n"] % 997 for u in done)
    assert retried and be.stats.get("parks", 0) >= 1 and be.req == {} and be.parked == {} and be.free_slots == [0]


def test_park_unpark_round_robin_on_one_slot(env, monkeypatch, expect_error):
    """coordinator 12-03 ~17:45Z (sched's Phase B: rr, quantum, MAX_PARTIAL 0, one P slot): B's begin parks the partial A at its chunk end c
    (A's part-A window carries at c through the store = rel7's rings + the switch halos, the store's binding finished, the tail's empty
    binding dropped, the slot freed); A's next piece unparks it and parks B: the store bound at c (write_from = c: the views rebuilt),
    P's Engram history seeded to c, the part-A carry loaded with rows None (the switch halos: exact), the chunk at c and the next eager.
    Both requests end with their own first tokens; the halos stay through a park and go at the release; an abort of a parked request
    drops them; a request inside the zone or with an image chunk is never parked (no free P slot, with the reason)."""
    from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import part_layers

    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    ft, m, p, st, tl, be = mk()
    st.resume_ok = lambda: True

    class Halos:
        def __init__(self):
            self.held = {}

    sh = st.switch_halos = Halos()
    puts, calls = [], []
    put0 = st.put_carry

    def put_carry(L, rows, end, order="natural"):
        puts.append((st.binding.user, int(L), int(end)))
        sh.held[(st.binding.user, int(L))] = int(end)  # (the store saves the switch halo in put_carry)
        return put0(L, rows, end, order)

    st.put_carry = put_carry
    p.seed_history = lambda slot, tokens, h, *a: calls.append(("seed", slot, int(h)))
    p.carry_restored = lambda store, slot, part, h, layers, rows=None: calls.append(
        ("load", slot, part, int(h), list(layers), rows)
    )
    p.runtime.ptraces = "pt"
    part_a = [L for L in part_layers()["A"] if L in p.runtime.layer_ids]
    pp = pp_of(be)
    nA, nB = 3 * CH + 4000, 2 * CH + 3700
    tA, tB = toks(1, nA), toks(2, nB)
    plan = {u: [min(e, n) for e in PW.piece_ends(n, be.R, chunk=CH)] for u, n in ((1, nA), (2, nB))}
    tok, rid, lo = {1: tA, 2: tB}, {1: "A", 2: "B"}, {1: 0, 2: 0}
    out = {}
    order = [1, 2, 1, 2, 1, 2, 1, 1]  # (rr, quantum 1 piece)
    for u in order:
        if lo[u] >= int(tok[u].numel()):
            continue
        hi = plan[u][[i for i, e in enumerate(plan[u]) if e > lo[u]][0]]
        n = int(tok[u].numel())
        got = pp.run([(u, tok[u], lo[u], hi)], {u: n}, {u: hi == n}, {u: rid[u]}, None, False)
        if hi == n:
            out[u] = got[u]
        lo[u] = hi
    assert out[1][0] == 1000 + nA % 997 and out[2][0] == 1000 + nB % 997
    assert be.stats["parks"] >= 2 and be.stats["unparks"] >= 2 and be.parked == {} and be.free_slots == [0]
    a1 = plan[1][0]  # (A parked at its first piece end, by B's begin)
    assert [(u, L, e) for u, L, e in puts if u == 1 and e == a1] == [
        (1, L, a1) for L in part_a
    ]  # (part A only at the park)
    assert ("seed", 0, a1) in calls and ("load", 0, "A", a1, part_a, None) in calls
    assert (1, 0, "A") in st.tags and (
        1,
        a1,
        "A",
    ) in st.tags  # (store fa884eed7fc: the request id as the halo tag on every bind)
    assert be.stats["resume_eager_chunks"] >= 2 * 2
    assert not any(k[0] in (1, 2) for k in sh.held)  # (released: their halos gone)
    # an abort of a parked request: its halos go, its parked state goes
    pp.run([(1, tA, 0, CH)], {1: nA}, {1: False}, {1: "A2"}, None, False)
    pp.run([(2, tB, 0, CH)], {2: nB}, {2: False}, {2: "B2"}, None, False)
    assert 1 in be.parked and any(k[0] == 1 for k in sh.held)
    pp.abort(1)
    assert 1 not in be.parked and not any(k[0] == 1 for k in sh.held)
    pp.abort(2)
    # never parked: an image request (its VisionP state), with the reason in the error
    pp.run([(1, tA, 0, CH)], {1: nA}, {1: False}, {1: "A3"}, None, False)
    be.req[1].img = True
    with expect_error(RuntimeError, "no free P slot"):
        be.begin(2, "B3", 0, nB, False)
    assert be.can_park(1).startswith("an image request")
    pp.abort(1)
    assert be.free_slots == [0] and be.parked == {}


def test_snapshot_at_n_scratch_and_final_only_snapshots(env, monkeypatch):
    """PONE_STORE_SNAP_AT=n: the backend allocates the scratch at construction (before rel7's captures) and hands it to every final carry;
    PONE_WIRE_SNAP_FINAL=1: a zone chunk that is not the final one runs with P's _snapshot replaced by a no-op, every other chunk with P's own
    """
    monkeypatch.setenv("PONE_STORE_SNAP_AT", "n")
    monkeypatch.setenv("PONE_WIRE_SNAP_FINAL", "1")
    ft, m, p, st, tl, be = mk()
    assert be.snap_scratch is not None and be.snap_scratch.is_allocated() and be.snap_final
    monkeypatch.setattr(
        type(p.model), "_snapshot", lambda self, *a, **k: "p", raising=False
    )  # (P's own: a method of the model's class)
    seen = []
    orig = p.runtime.prefill_chunk

    def chunk(*a, **k):
        seen.append((k["actual_start"], k["last"], p.model.__dict__.get("_snapshot") is PW._no_snapshot))
        return orig(*a, **k)

    p.runtime.prefill_chunk = chunk
    got = []
    fc = be._final_carry
    be._final_carry = lambda wc, n, store, src, scratch=None, batch=0: (
        got.append(scratch is be.snap_scratch),
        fc(wc, n, store, src),
    )[1]
    pp = pp_of(be)
    n = 2 * CH + 2000  # (zone [n - 3072, n) spans the chunks at 5120 and 10240)
    serve(pp, 1, "z", toks(9, n))
    assert [(lo, last) for lo, last, _ in seen] == [(lo, last) for lo, _, last in PT.zone_plan(n, CH)]
    assert [x for _, _, x in seen] == [False, True, False]  # (only the non-final zone chunk skips the snapshots)
    assert p.model._snapshot() == "p" and got == [True] * NL and be.stats["snap_skipped_chunks"] == 1


class FakeTraceSet:
    def __init__(self):
        self.frozen, self.traces = False, {}

    def freeze(self):
        assert not self.frozen
        self.frozen = True


def test_capture_traces_runs_one_junk_request_while_capturing_then_freezes(env):
    """perf-trace's hook (PONE_P_TRACE_RUN): after rel7's last capture, one junk request through ``warm`` with the runtime capturing
    (3 full chunks + half of one: cold [0, c) and continued non-zone chunks keyed; the zone / final chunks eager), then the set frozen;
    a second call does nothing; nothing stays allocated"""
    ft, m, p, st, tl, be = mk()
    base = set(ft.live)
    rt = p.runtime
    rt.ptraces, rt.ptrace_capture, rt.ptrace_why = FakeTraceSet(), False, {"zone": 2}
    seen = []
    orig = rt.prefill_chunk

    def chunk(*a, **k):
        seen.append((k["actual_start"], k["actual_end"], rt.ptrace_capture))
        rt.ptraces.traces[("cold" if k["actual_start"] == 0 else "cont", 5120)] = True
        return orig(*a, **k)

    rt.prefill_chunk = chunk
    out = be.capture_traces(7)
    n = 3 * CH + CH // 2
    assert [(lo, hi) for lo, hi, _ in seen] == [(lo, min(lo + CH, n)) for lo in range(0, n, CH)]
    assert all(cap for _, _, cap in seen) and rt.ptrace_capture is False and rt.ptraces.frozen
    assert (
        out["traces"] and out["why"] == {"zone": 2} and out["new_programs"] is None and be.stats["trace_capture"] is out
    )
    assert be.capture_traces(7) is None  # (frozen: once a process)
    assert set(ft.live) == base and m.released == [7]


def test_store_rebuild_traces_captured_after_rels_last_capture_once(env):
    """g4e trackgate: store lever 1's pieces warmed eagerly in build_backend (warm_rebuild_trace(capture=False)) are captured by
    capture_traces (after rel7's last capture), once per view (key_block also in key_blocks: once), before P's chunk traces; views warmed
    the old way (no late flag) are not captured again"""
    ft, m, p, st, tl, be = mk()
    calls = []

    class V:
        def __init__(self, name, late):
            self.name, self._late_capture = name, late

        def capture_rebuild_trace(self):
            calls.append(self.name)

    st.kv_cache, st.key_block = V("kv", True), V("kb", True)
    st.key_blocks = {5120: st.key_block, 1024: V("kb1024", True)}
    rt = p.runtime
    rt.ptraces, rt.ptrace_capture, rt.ptrace_why = FakeTraceSet(), False, {}
    order = []
    orig = rt.prefill_chunk
    rt.prefill_chunk = lambda *a, **k: (order.append(len(calls)), orig(*a, **k))[1]
    be.capture_traces(7)
    assert calls == ["kv", "kb", "kb1024"] and order and min(order) == 3  # (the views before any P chunk capture)
    be.capture_traces(7)
    assert be.capture_store_traces() == 0 and calls == ["kv", "kb", "kb1024"]
    ft2, m2, p2, st2, tl2, be2 = mk()
    st2.kv_cache = V("old", False)
    assert be2.capture_store_traces() == 0 and calls == ["kv", "kb", "kb1024"]
    (
        ft3,
        m3,
        p3,
        st3,
        tl3,
        be3,
    ) = mk()  # (store bee5e67b60b: PagedPStore.capture_rebuild_traces covers every attached view, once)
    st3.kv_cache, st3.key_block = V("kv3", True), V("kb3", True)
    st3.capture_rebuild_traces = lambda: (calls.append("store"), 3)[1]
    assert (
        be3.capture_store_traces() == 3
        and be3.capture_store_traces() == 0
        and calls[-1] == "store"
        and calls.count("store") == 1
    )


def test_capture_traces_captures_the_resumed_class_in_phase_b(env, monkeypatch):
    """Phase B (resume_ok, switch halos; PONE_WIRE_RESUME_EAGER_CHUNKS=0 as composed): the capture pass's junk request parks after its
    first chunk and unparks at the next (perf-trace's resumed junk request), so the chunk at the unpark point (its own TraceKey.win class)
    runs while the runtime captures, not eager; out["resumed_class"] says so. Phase A: no park (unchanged)."""
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    monkeypatch.setenv("PONE_WIRE_RESUME_EAGER_CHUNKS", "0")
    monkeypatch.setenv("PONE_WIRE_CAPTURE_RESUME", "1")  # (default off until its device check)
    ft, m, p, st, tl, be = mk()
    st.resume_ok = lambda: True
    st.switch_halos = type("H", (), {"held": {}})()
    p.seed_history = lambda *a, **k: None
    p.carry_restored = lambda *a, **k: None
    rt = p.runtime
    rt.ptraces, rt.ptrace_capture, rt.ptrace_why = FakeTraceSet(), False, {}
    seen = []
    orig = rt.prefill_chunk

    def chunk(*a, **k):
        seen.append((k["actual_start"], rt.ptraces is not None and rt.ptrace_capture))
        return orig(*a, **k)

    rt.prefill_chunk = chunk
    out = be.capture_traces(7)
    assert out["resumed_class"] is True and be.stats["parks"] == 1 and be.stats["unparks"] == 1
    assert seen[1] == (CH, True)  # (the chunk at the unpark point: captured, not eager)
    assert be.parked == {} and be.free_slots == [0]


@pytest.mark.parametrize("n", [10317, 12017, 2 * CH + 77, 17920, 6000, 100])
def test_split_stair_grid_through_pprefill(env, monkeypatch, n):
    """PONE_TAIL_STAIR=split (composed): the pieces cut at the zone plan's ends (piece_ends: the demo; the plugin clips its own) reach P as
    the plan's chunks with the plan's flags (one zone chunk; the chunk before it a partial non-zone one ending at floor512(n - R)); the
    rings at n are exact (tail's zone_flag takes any chunking; the plugin cuts at floor512(n - R) through pone_driver.plan_chunks)
    """
    monkeypatch.setenv("PONE_TAIL_STAIR", "split")
    ft, m, p, st, tl, be = mk()
    base = set(ft.live)
    pp = pp_of(be)
    t = toks(n, n)
    plan = PT.zone_plan(n, CH)
    assert PW.piece_ends(n, PT.zone_rows()) == [b for _, b, _ in plan]
    lo = 0
    for hi in PW.piece_ends(n, PT.zone_rows()):
        out = pp.run([(2, t, lo, hi)], {2: n}, {2: hi == n}, {2: "s"}, None, False)
        lo = hi
    assert out[2][0] == 1000 + n % 997
    assert [(c["lo"], c["hi"], c["last"]) for c in p.runtime.calls] == plan
    assert sum(1 for *_, last in plan if last is None) == 1
    for L in range(NL):
        end, rows = st.carry[(2, L)]
        for i in range(128):
            if n - 128 + i >= 0:
                assert torch.equal(rows[i], wval(L, n - 128 + i)), (L, i)
    pp.abort(2)
    assert set(ft.live) == base


def test_warm_runs_a_split_plan_request_when_split_is_on(env, monkeypatch):
    monkeypatch.setenv("PONE_TAIL_STAIR", "split")
    ft, m, p, st, tl, be = mk()
    be.warm(7)
    got = [(c["lo"], c["hi"], c["last"]) for c in p.runtime.calls]
    want = PT.zone_plan(10317, CH)
    assert want == [(0, CH, False), (CH, 7168, False), (7168, 10317, None)]
    assert got[-3:] == want


def test_resume_hooks_forward_to_p_and_part_b_sets_carry_from(env, monkeypatch, expect_error):
    """store ST-3 / apc rows 4-6, 8: PoneBackend's seed_history / put_carry / carry_restored forward to PInProc with the user's P slot and
    the store; carry_restored(part "B") records carry_from = h, which the next chunk passes to tail's zone_flag"""
    ft, m, p, st, tl, be = mk()
    calls = []
    p.seed_history = lambda slot, tokens, h, spans=None, sent=None: calls.append(("seed", slot, h, spans, sent))
    p.put_carry = lambda store, layer, rows, end: calls.append(("put", store is st, layer, end))
    p.carry_restored = lambda store, slot, part, h, layers, *rows: calls.append(
        ("restored", store is st, slot, part, h, tuple(layers), len(rows))
    )
    seen = []
    monkeypatch.setattr(
        PW,
        "zone_flag",
        lambda lo, hi, total, R, start=0, chunk=5120, carry_from=None: (seen.append((start, carry_from)), False)[1],
    )
    with expect_error(RuntimeError, "holds no request"):
        be.seed_history(3, None, 64)
    be.begin(3, "r", 0, 3 * CH, False)  # (binds the store to user 3)
    be.seed_history(3, "toks", 1024, [(0, 8)], 7)
    be.put_carry(3, 21, "rows", 1024)
    be.carry_restored(3, "A", 1024, [0, 1])
    assert be.req[3].carry_b is None
    be.carry_restored(3, "B", 1024, [20, 21], rows="halo")
    assert be.req[3].carry_b == 1024
    assert calls == [("seed", 0, 1024, [(0, 8)], 7), ("put", True, 21, 1024), ("restored", True, 0, "A", 1024, (0, 1), 0),
                     ("restored", True, 0, "B", 1024, (20, 21), 1)]  # fmt: skip
    be.chunk(3, toks(5, 3 * CH), 0, CH, CH, False, None, False)
    assert seen[-1] == (0, 1024)
    with expect_error(RuntimeError, "bound to user"):
        be.put_carry(2, 21, "rows", 1024)


def test_resume_at_h_keeps_the_start_and_zone_flag_needs_part_b(env, monkeypatch, expect_error):
    """PONE_WIRE_RESUME=1 (Phase B): begin at a hit's h binds the store at h, returns h and the request starts at h; a short suffix
    (< 2668) whose zone starts at h is refused by tail's zone_flag unless the decoder carry (part B) was restored at h (row 6,
    PONE_TAIL_RESUME_B=1); Phase A (default) computes the same request from 0"""
    monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
    n, h = 2 * CH + 1000, 2 * CH
    ft, m, p, st, tl, be = mk()
    assert be.resume_ok() is False and be.begin(1, "a", h, n, False) == 0 and be.req[1].start == 0  # (Phase A: from 0)
    be.drop(1)
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    p.carry_restored = lambda store, slot, part, hh, layers, *rows: None
    t = toks(7, n)
    assert be.resume_ok() is True and be.begin(1, "b", h, n, False) == h
    r = be.req[1]
    assert (r.start, r.pos, st.binding.write_from) == (h, h, h)
    with expect_error(
        ValueError, "not restored"
    ):  # (no part B carry: the zone at the request's start, suffix 1000 < 2668)
        be.chunk(1, t, h, n, CH, True, None, False)
    be.carry_restored(1, "B", h, list(range(20, NL)))
    assert r.carry_b == h
    p.runtime.ptraces = (
        pt
    ) = object()  # (traces on: the resumed request's first chunks run eager, the set restored after)
    seen_pt = []
    orig = p.runtime.prefill_chunk
    p.runtime.prefill_chunk = lambda *a, **k: (seen_pt.append(p.runtime.ptraces), orig(*a, **k))[1]
    be.chunk(1, t, h, n, CH, True, None, False)
    assert p.runtime.calls[-1]["lo"] == h and p.runtime.calls[-1]["last"] is None
    assert seen_pt == [None] and p.runtime.ptraces is pt and be.stats["resume_eager_chunks"] == 1
    assert be.first([1], False)[1][0] == 1000 + n % 997


def _deferring_store(st, pieces):
    """store lever 4 (36985561a19) on the fake: bind(defer_rebuild=True) at h > 0 plans ``pieces`` pieces; rebuild_step(n) runs up to n
    (-> True while some remain); chunk() / finish() drain the rest first; abort() drops the plan. Records every bind's kwargs.
    """
    st.binds, st.ran, st.drained = [], 0, []
    st.plan = 0
    bind0, chunk0, finish0 = st.bind, st.chunk, st.finish

    def bind(user, row, write_from, total, in_zone=False, tag=None, defer_rebuild=False, size=None):
        st.binds.append(dict(write_from=int(write_from), defer_rebuild=bool(defer_rebuild)))
        kw = {} if size is None else {"size": size}  # (FakeLaneStore: per size)
        b = bind0(user, row, write_from, total, in_zone, tag, **kw)
        if int(write_from) > 0:
            if defer_rebuild:
                st.plan = pieces
            else:
                st.ran += pieces
        return b

    def rebuild_step(n=1):
        k = min(int(n), st.plan)
        st.plan -= k
        st.ran += k
        return st.plan > 0

    def drain(where):
        if st.plan:
            st.drained.append((where, st.plan))
            st.ran += st.plan
            st.plan = 0

    def abort():
        st.plan = 0
        st.log.append(("abort", st.binding.user))
        return finish0()

    st.bind, st.rebuild_step, st.rebuild_pending, st.abort = bind, rebuild_step, lambda: st.plan > 0, abort
    st.chunk = lambda lo, hi, S: (drain("chunk"), chunk0(lo, hi, S))[1]
    st.finish = lambda: (drain("finish"), finish0())[1]
    return st


def test_deferred_rebuild_steps_between_decode_replays(env, monkeypatch, expect_error):
    """store lever 4 under PONE_WIRE_DEFER_REBUILD=1: a resume's bind (h > 0) passes defer_rebuild=True; PPrefill.rebuild_tick (after each of
    D's decode replays) enqueues PONE_WIRE_REBUILD_K pieces until none remain, then is a no-op; pieces still left at P's first chunk are
    drained by the store's chunk(); an abort drops the plan through store.abort(); a cold bind (h 0) and the flag off never defer.
    check_env refuses the flag without lever 1 (REBUILD_TRACE + REBUILD_BATCH) and Phase B."""
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    monkeypatch.setenv("PONE_WIRE_DEFER_REBUILD", "1")
    n, h = 3 * CH + 3000, 2 * CH  # (suffix CH + 3000 > 2668: the request's first chunk is outside the zone)
    ft, m, p, st, tl, be = mk()
    _deferring_store(st, pieces=5)
    pp = pp_of(be)
    t = toks(11, n)
    # (1) bind defers; ticks step 2 a time until done, then no-ops; the chunk finds nothing left
    assert be.begin(1, "a", h, n, False) == h
    assert st.binds[-1] == dict(write_from=h, defer_rebuild=True) and be.rebuild_pending() and st.ran == 0
    assert [pp.rebuild_tick() for _ in range(4)] == [True, True, False, False]
    assert st.ran == 5 and be.stats["rebuild_ticks"] == 3 and be.stats["rebuild_deferred"] == 1
    be.chunk(1, t, h, h + CH, CH, False, None, False)
    assert st.drained == []
    be.drop(1)
    # (2) one tick, then the chunk: the store drains the remaining 3 before P reads the views
    monkeypatch.setenv("PONE_WIRE_REBUILD_K", "2")
    assert be.begin(1, "b", h, n, False) == h and pp.rebuild_tick() is True
    be.chunk(1, t, h, h + CH, CH, False, None, False)
    assert st.drained == [("chunk", 3)] and st.ran == 10 and not be.rebuild_pending()
    be.drop(1)
    # (3) an abort with pieces pending: store.abort() drops the plan (nothing drained, nothing run)
    assert be.begin(1, "c", h, n, False) == h and be.rebuild_pending()
    be.drop(1)
    assert st.log[-2:] == [("abort", 1), ("finish", 1)] and not be.rebuild_pending()
    assert st.ran == 10 and st.drained == [("chunk", 3)]
    # (4) a cold bind never defers; nor the flag off
    be.begin(1, "d", 0, n, False)
    assert st.binds[-1] == dict(write_from=0, defer_rebuild=False) and not be.rebuild_pending()
    be.drop(1)
    monkeypatch.setenv("PONE_WIRE_DEFER_REBUILD", "0")
    assert be.begin(1, "e", h, n, False) == h
    assert st.binds[-1] == dict(write_from=h, defer_rebuild=False) and st.ran == 15 and pp.rebuild_tick() is False
    be.drop(1)
    # (5) check_env: lever 4 needs lever 1 + Phase B
    env_ok = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0", "PONE_WIRE_RESUME": "1", "PONE_STORE_REBUILD_TRACE": "1"}
    PW.compose_env(env_ok, log=lambda s: None)
    env_ok["PONE_WIRE_DEFER_REBUILD"] = "1"
    # (REBUILD_BATCH: composed in Phase B)
    assert env_ok.get("PONE_STORE_REBUILD_BATCH") == "1" and PW.check_env(env_ok)
    for drop in ("PONE_STORE_REBUILD_TRACE", "PONE_STORE_REBUILD_BATCH", "PONE_WIRE_RESUME"):
        with expect_error(ValueError, "PONE_WIRE_DEFER_REBUILD=1 needs"):
            PW.check_env({**env_ok, drop: "0"})


def test_prebind_at_a_decode_step_then_the_first_piece_skips_the_bind(env, monkeypatch):
    """lever 4 pre-bind (plan pone_sched_to_wire.md 04:0xZ): PPrefill.prebind binds a resume at its hit h at a decode step (defer_rebuild),
    the ticks run the pieces, and the request's first piece at h skips the bind (no second store bind); a first piece below the bound h
    aborts (store.abort drops the plan) and binds again; declines: DEFER off, no hit, nocommit, user / rid bound, P busy; an abort of a
    prebound user clears it"""
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    n, h = 3 * CH + 3000, 2 * CH
    ft, m, p, st, tl, be = mk()
    _deferring_store(st, pieces=4)
    pp = pp_of(be)
    t = toks(21, n)
    assert pp.prebind(1, "a", h, n, tokens=t) is None and pp.stats["prebind_declined_defer_off"] == 1
    monkeypatch.setenv("PONE_WIRE_DEFER_REBUILD", "1")
    assert pp.prebind(1, "a", 0, n) is None and pp.prebind(1, "a", h, n, nocommit=True) is None
    assert pp.stats["prebind_declined_no_hit__image"] == 2 and st.binds == []
    assert pp.prebind(1, "a", h, n, tokens=t) == h
    assert st.binds == [dict(write_from=h, defer_rebuild=True)] and pp.lc.state(1) == PD.BOUND and be.rebuild_pending()
    assert (
        pp.prebind(2, "x", h, n) is None and pp.stats["prebind_declined_P_busy"] == 1
    )  # (one P slot, the store bound)
    assert pp.prebind(1, "a", h, n) is None and pp.stats["prebind_declined_bound"] == 1
    assert [pp.rebuild_tick() for _ in range(3)] == [True, False, False] and st.ran == 4
    pp.run([(1, t, h, h + CH)], {1: n}, {1: False}, {1: "a"}, None, False)
    assert len(st.binds) == 1 and p.runtime.calls[-1]["lo"] == h and pp.stats["prebind_used"] == 1 and st.drained == []
    assert pp.lc.state(1) == PD.PREFILL and 1 not in pp._prebound
    pp.abort(1)
    # (a first piece below the bound h: abort (plan dropped), then the normal bind at its start)
    assert pp.prebind(1, "b", h, n, tokens=t) == h
    pp.run([(1, t, h - CH, h)], {1: n}, {1: False}, {1: "b"}, None, False)
    assert pp.stats["prebind_lost"] == 1 and ("abort", 1) in st.log
    assert st.binds[-1] == dict(write_from=h - CH, defer_rebuild=True) and p.runtime.calls[-1]["lo"] == h - CH
    pp.abort(1)
    # (an abort of a prebound user before its first piece: the plan goes, the mark goes)
    assert pp.prebind(1, "c", h, n) == h and be.rebuild_pending()
    pp.abort(1)
    assert not be.rebuild_pending() and pp._prebound == {} and pp.lc.state(1) == PD.FREE


def test_prebind_hook_resolves_the_user_and_cancel_releases(env, monkeypatch):
    """sched's plugin 2957b0c sends user -1: PD.prebind_hook takes the user of rid's reservation (HitPlan.user; declined without one or
    for another hit); PD.prebind_cancel (model thread) aborts P's binding (store.abort drops the plan), releases the APC index binding and
    the user's pages; a request that is not pre-bound is left alone. The resume bind logs sched's counted line."""
    import types

    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    monkeypatch.setenv("PONE_WIRE_DEFER_REBUILD", "1")
    n, h = 3 * CH + 3000, 2 * CH
    ft, m, p, st, tl, be = mk()
    _deferring_store(st, pieces=3)
    lines = []
    be.log = lines.append
    pp = pp_of(be)
    rel, idx_rel = [], []

    class Idx:
        def reservation(self, rid):
            return types.SimpleNamespace(user=1, hit_tokens=h) if rid in ("a", "b") else None

        def release(self, rid):
            idx_rel.append(rid)

    be.apc = types.SimpleNamespace(idx=Idx())
    gen = types.SimpleNamespace(pp=pp, m=types.SimpleNamespace(release_user=rel.append))
    assert PD.prebind_hook(gen, "z", -1, h, n) is None and pp.stats["prebind_declined_no_reservation"] == 1
    assert PD.prebind_hook(gen, "a", -1, h + 512, n) is None and pp.stats["prebind_declined_no_reservation"] == 2
    assert PD.prebind_hook(gen, "a", -1, h, n) == h and pp.prebound_user("a") == 1 and be.rebuild_pending()
    assert any(x.startswith(f"pone wire: resume bind user 1 (request a) at {h} of {n}: rebuild kv_from") for x in lines)
    assert PD.prebind_cancel(gen, "nope") is False and rel == [] and idx_rel == []
    assert PD.prebind_cancel(gen, "a", "ttl") is True
    assert (
        rel == [1]
        and idx_rel == ["a"]
        and not be.rebuild_pending()
        and pp.lc.state(1) == PD.FREE
        and pp.prebound_user("a") is None
    )
    assert ("abort", 1) in st.log and pp.stats["prebind_cancelled"] == 1
    assert PD.prebind_hook(gen, "b", -1, h, n) == h  # (the user is free again)


def test_switch_preunpark_and_timing_parts(env, monkeypatch):
    """rr switch cost (coordinator 12-04 ~06:40Z): every park / unpark logs one 'pone wire switch:' line with its host-ms parts (park:
    carries + store_finish; unpark: free_slot + bind + seed + restore); PD.prebind_hook for a live PARKED rid -> PPrefill.preunpark: at a
    decode step the holder is parked and the parked request bound at c with its rebuild deferred (ticks run it); its next piece runs only
    the seed + carry restore (no second bind) and continues bit-for-bit as an ordinary unpark; declined for a request that is not parked
    """
    import types

    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    monkeypatch.setenv("PONE_WIRE_DEFER_REBUILD", "1")
    ft, m, p, st, tl, be = mk()
    st.resume_ok = lambda: True
    _deferring_store(st, pieces=3)
    lines = []
    be.log = lines.append

    class Halos:
        def __init__(self):
            self.held = {}

    sh = st.switch_halos = Halos()
    put0 = st.put_carry

    def put_carry(L, rows, end, order="natural"):
        sh.held[(st.binding.user, int(L))] = int(end)
        return put0(L, rows, end, order)

    st.put_carry = put_carry
    calls = []
    p.seed_history = lambda slot, tokens, h, *a: calls.append(("seed", int(h)))
    p.carry_restored = lambda store, slot, part, h, layers, rows=None: calls.append(("load", part, int(h)))
    pp = pp_of(be)
    gen = types.SimpleNamespace(pp=pp, m=types.SimpleNamespace(release_user=lambda u: None))
    nA, nB = 3 * CH + 4000, 2 * CH + 3700
    tA, tB = toks(51, nA), toks(52, nB)
    pp.run([(1, tA, 0, CH)], {1: nA}, {1: False}, {1: "A"}, None, False)
    pp.run([(2, tB, 0, CH)], {2: nB}, {2: False}, {2: "B"}, None, False)  # (B parks A at CH)
    park_l = [x for x in lines if x.startswith("pone wire switch: park user 1")]
    assert park_l and "carries" in park_l[0] and "store_finish" in park_l[0]
    assert (
        PD.prebind_hook(gen, "B", -1, CH, nB) is None and pp.stats["preunpark_declined"] == 1
    )  # (B holds the slot: not parked)
    n_b = len(st.binds)
    assert PD.prebind_hook(gen, "A", -1, CH, nA) == CH  # (decode step: B parked, A bound at CH, rebuild deferred)
    assert st.binds[-1] == dict(write_from=CH, defer_rebuild=True) and len(st.binds) == n_b + 1 and 2 in be.parked
    assert be.req[1].unpark_pending and calls == [] and be.rebuild_pending()
    assert [pp.rebuild_tick() for _ in range(3)] == [True, False, False]
    pp.run([(1, tA, CH, 2 * CH)], {1: nA}, {1: False}, {1: "A"}, None, False)
    assert len(st.binds) == n_b + 1 and calls == [("seed", CH), ("load", "A", CH)] and not be.req[1].unpark_pending
    un_l = [x for x in lines if x.startswith("pone wire switch: unpark user 1")]
    assert un_l and all(k in un_l[-1] for k in ("free_slot", "bind", "seed", "restore"))
    assert be.stats["preunparks"] == 1 and pp.stats["preunparks"] == 1 and st.drained == []
    assert be.stats["host_ms_switch_bind"] >= 0.0 and be.stats["host_ms_switch_carries"] >= 0.0
    pp.abort(1)
    pp.abort(2)


def test_park_mode_knob(env, monkeypatch):
    """PONE_WIRE_PARK_MODE (rr switch-cost sweep): auto -> a text holder parks through the switch halos; apc -> through the APC record when an
    APC park exists (halo without one); an image holder parks through the APC either way"""
    import types

    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    ft, m, p, st, tl, be = mk()
    st.resume_ok = lambda: True
    st.switch_halos = types.SimpleNamespace(held={})
    be.begin(1, "a", 0, 3 * CH, False)
    assert be._park_mode(1) == ("halo", None)
    monkeypatch.setenv("PONE_WIRE_PARK_MODE", "apc")
    assert be._park_mode(1) == ("halo", None)  # (no APC park: halo)
    be._apc = types.SimpleNamespace(park=lambda u: None)
    assert be._park_mode(1) == ("apc", None)
    monkeypatch.setenv("PONE_WIRE_PARK_MODE", "auto")
    assert be._park_mode(1) == ("halo", None)
    be.req[1].img = True
    assert be._park_mode(1) == ("apc", None)
    be._apc = None
    be.drop(1)


def test_view_prefix_keys_and_src_at_every_bind(env, monkeypatch):
    """VIEW_PREFIX plumbing (store 60ac9510753): with PONE_STORE_VIEW_PREFIX=1 PPrefill passes the request's token ids as keys to a backend
    whose begin takes them; a cold bind's src is its own rid, a resume without the APC's src passes None (the store rebuilds in full), an
    explicit src (ApcBackend: the hit's creator) goes through; an unpark binds at c with the request's own ids and rid (nothing to rebuild
    while the views still hold them); flag off: no keys"""
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    ft, m, p, st, tl, be = mk()
    st.resume_ok = lambda: True
    rec, bind0 = [], st.bind

    def bind(user, row, write_from, total, in_zone=False, tag=None, keys=None, src=None):
        rec.append((int(write_from), tag, None if keys is None else keys.clone(), src))
        return bind0(user, row, write_from, total, in_zone, tag)

    st.bind = bind

    class Halos:
        def __init__(self):
            self.held = {}

    sh = st.switch_halos = Halos()
    put0 = st.put_carry

    def put_carry(L, rows, end, order="natural"):
        sh.held[(st.binding.user, int(L))] = int(end)
        return put0(L, rows, end, order)

    st.put_carry = put_carry
    p.seed_history = lambda slot, tokens, h, *a: None
    p.carry_restored = lambda store, slot, part, h, layers, rows=None: None
    pp = pp_of(be)
    nA, nB = 3 * CH + 4000, 2 * CH + 3700
    tA, tB = toks(31, nA), toks(32, nB)
    pp.run([(1, tA, 0, CH)], {1: nA}, {1: False}, {1: "A"}, None, False)
    assert rec[-1][0] == 0 and rec[-1][3] == "A" and torch.equal(rec[-1][2], tA[:nA])  # (cold: own rid, the token ids)
    pp.run([(2, tB, 0, CH)], {2: nB}, {2: False}, {2: "B"}, None, False)  # (B parks A at CH)
    assert rec[-1][0] == 0 and rec[-1][3] == "B"
    import types

    vk = tA[:nA] + 7  # (ApcBackend.view_keys (apc 42b33b7b02c): the keys A was bound with, APC key-token form)
    be._apc = types.SimpleNamespace(view_keys=lambda u: vk if u == 1 else None)
    pp.run([(1, tA, CH, 2 * CH)], {1: nA}, {1: False}, {1: "A"}, None, False)  # (A unparks at CH: its bound keys + rid)
    assert rec[-1][0] == CH and rec[-1][3] == "A" and torch.equal(rec[-1][2], vk)
    be._apc = None
    pp.abort(1)
    pp.abort(2)
    be.begin(3, "C", 2 * CH, nB, False, keys=tB[:nB])  # (a resume without the APC's src: None)
    assert rec[-1][0] == 2 * CH and rec[-1][3] is None
    be.drop(3)
    be.begin(3, "D", 2 * CH, nB, False, keys=tB[:nB], src="B")  # (ApcBackend's src: the hit's creator)
    assert rec[-1][3] == "B"
    be.drop(3)
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "0")
    pp._begin_kw = None
    pp.run([(1, tA, 0, CH)], {1: nA}, {1: False}, {1: "E"}, None, False)
    assert rec[-1][2] is None  # (flag off: nothing tracked)


def test_gated_compositions_flip_with_one_line(env, monkeypatch):
    """c3: PONE_STORE_REBUILD_SEL composed ON in Phase B; the device-gated items (PW.GATES: store lever 1's REBUILD_TRACE, DSV41_PONE_TRACE_B)
    stay off until their line flips; flipped, REBUILD_TRACE joins Phase B only and trace B composes its flags in perf-trace's order; an
    explicit environment value wins either way"""
    base = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0", "PONE_WIRE_RESUME": "1"}
    monkeypatch.setitem(PW.GATES, "PONE_STORE_REBUILD_TRACE", False)  # (both lines off: nothing gated is composed)
    monkeypatch.setitem(PW.GATES, "DSV41_PONE_TRACE_B", False)
    e = dict(base)
    PW.compose_env(e, log=lambda s: None)
    assert e["PONE_STORE_REBUILD_SEL"] == "1" and "PONE_STORE_REBUILD_TRACE" not in e
    assert "DSV41_PONE_TRACE_B" not in e and "PONE_P_TRACE_B" not in e and "PONE_TAIL_TRACE" not in e
    assert PW.check_env(e)
    monkeypatch.setitem(PW.GATES, "PONE_STORE_REBUILD_TRACE", True)
    monkeypatch.setitem(PW.GATES, "DSV41_PONE_TRACE_B", True)
    e = dict(base)
    PW.compose_env(e, log=lambda s: None)
    assert (e["PONE_STORE_REBUILD_TRACE"], e["DSV41_PONE_TRACE_B"], e["PONE_STORE_REBUILD_KEYS_LOCALSEL"]) == (
        "1",
        "1",
        "1",
    )
    names = [n for n, _, _ in PW.composed_flags(e)]
    tb = [
        "PONE_P_TRACE_B",
        "PONE_P_TRACE_ZONE_IX",
        "PONE_P_TRACE_END_MASK",
        "PONE_P_TRACE_RING_CARRY",
        "PONE_TAIL_TRACE",
    ]
    assert [n for n in names if n in tb] == tb  # (perf-trace's order, state/pone_trace_to_wire.md 02:30Z)
    assert names.index("PONE_STORE_REBUILD_TRACE") > names.index(
        "PONE_STORE_REBUILD_BATCH"
    )  # (lever 1 needs REBUILD_BATCH)
    assert PW.check_env(dict(e, PONE_WIRE_DEFER_REBUILD="1"))  # (lever 4 is allowed once lever 1 is composed)
    a = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0"}  # (Phase A: no rebuild at bind, so no REBUILD_SEL / REBUILD_TRACE)
    PW.compose_env(a, log=lambda s: None)
    assert "PONE_STORE_REBUILD_TRACE" not in a and "PONE_STORE_REBUILD_SEL" not in a and a["DSV41_PONE_TRACE_B"] == "1"
    x = dict(base, PONE_STORE_REBUILD_TRACE="0", DSV41_PONE_TRACE_B="0")  # (explicit off wins over a flipped gate)
    PW.compose_env(x, log=lambda s: None)
    assert x["PONE_STORE_REBUILD_TRACE"] == "0" and "PONE_P_TRACE_B" not in x


def test_phase_b_composition_and_resume_ok_from_the_store(env, monkeypatch, expect_error):
    """PONE_WIRE_RESUME=1 composes Phase B (store views, store keys, the store's resume switch, switch halos, tail's resumed zone);
    resume_ok also asks the store (both views attached); without PONE_STORE_IDS_DATA the composition is refused"""
    e = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0", "PONE_WIRE_RESUME": "1"}
    PW.compose_env(e, log=lambda s: None)
    assert (e["DS41_HISTORY_SRC"], e["DS41_INDEX_K_SOURCE"], e["PONE_STORE_RESUME"], e["PONE_STORE_SWITCH_HALO"], e["PONE_TAIL_RESUME_B"]) == (
        "view", "store", "1", "1", "1")  # fmt: skip
    assert (e["PONE_STORE_CARRY_BATCH"], e["PONE_STORE_LOAD_BATCH"], e["PONE_STORE_REBUILD_BATCH"]) == (
        "1",
        "1",
        "1",
    )  # (store 17:00Z)
    assert e["PONE_WIRE_RESUME_EAGER_CHUNKS"] == "0"  # (pb6 / pb7: traced == eager from h + 1)
    assert e["PONE_APC_RING_PUT"] == "0"  # (apc 57dd95318ef, rp_a [M .45]: no resume-time ring write)
    assert (e["PONE_STORE_REBUILD_TRACE"], e["PONE_STORE_REBUILD_KEYS_LOCALSEL"]) == (
        "1",
        "1",
    )  # (c9: every built lever ON)
    assert (e["PONE_WIRE_DEFER_REBUILD"], e["PONE_STORE_VIEW_PREFIX"]) == ("1", "1")  # (c9)
    assert "DS41_L1_SMALL" not in e  # (P's own setting (spec | 20480): the lane's 24576 is the mesh's, checked at boot)
    assert e["PONE_APC_CONTIG_ROWS"] == "1"  # (c9: apc contig_c PASS [M .46])
    assert (
        e["PONE_APC_DENSE_HEAD"],
        e["PONE_APC_BRANCH_RECORD"],
        e["PONE_APC_TOUCH_PATH"],
        e["DSV41_APC_PAGED_HALO_TIP"],
    ) == (
        "65536",
        "1",
        "1",
        "1",
    )  # (c9: halo A with apc's crash fix)  # fmt: skip
    with expect_error(
        ValueError, "DS41_L1_SMALL='24576'"
    ):  # (sched g4i: P's settings raise on it; refused here with the reason)
        PW.check_env(dict(e, DS41_L1_SMALL="24576"))
    assert PW.check_env(dict(e, DS41_L1_SMALL="20480")) and PW.check_env(dict(e, DS41_L1_SMALL="spec"))
    assert e["PONE_STORE_REBUILD_SEL"] == "1"
    tb = ("DSV41_PONE_TRACE_B", "PONE_P_TRACE_B", "PONE_P_TRACE_ZONE_IX", "PONE_P_TRACE_END_MASK", "PONE_P_TRACE_RING_CARRY", "PONE_TAIL_TRACE",
          "PONE_P_TRACE_PIN")  # fmt: skip
    assert all(e[k_] == "1" for k_ in tb)  # (c7, USER 12-04: the traced final chunk)
    assert (e["DSV41_PONE_LANE"], e["DSV41_PONE_LANE_MAX"], e["PONE_P_TRACE_RING_REP"]) == (
        "1",
        "1024",
        "1",
    )  # (c7: the 1024 lane)
    assert (e["PONE_P_TRACE_LANE_RESUME"], e["PONE_P_TRACE_START_CLASS"], e["PONE_P_TRACE_START_CLASS_SIZES"]) == (
        "1",
        "1",
        "1024",
    )  # (c8)
    e_a = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0"}  # (Phase A: no hits, no lane resume / start classes)
    PW.compose_env(e_a, log=lambda s: None)
    assert "PONE_P_TRACE_LANE_RESUME" not in e_a and "PONE_P_TRACE_START_CLASS" not in e_a
    e_h0 = {
        "DSV41_PONE": "1",
        "DSV41_ROPE_SHARD": "0",
        "PONE_WIRE_RESUME": "1",
        "PONE_APC_HALO_A": "0",
    }  # (explicit off wins)
    PW.compose_env(e_h0, log=lambda s: None)
    assert (
        "PONE_APC_DENSE_HEAD" not in e_h0 and "PONE_APC_BRANCH_RECORD" not in e_h0 and "PONE_APC_TOUCH_PATH" not in e_h0
    )
    e_h = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0", "PONE_WIRE_RESUME": "1", "PONE_APC_HALO_A": "1"}
    PW.compose_env(e_h, log=lambda s: None)
    assert (e_h["PONE_APC_DENSE_HEAD"], e_h["PONE_APC_BRANCH_RECORD"], e_h["PONE_APC_TOUCH_PATH"]) == (
        "65536",
        "1",
        "1",
    )  # (one line back on)
    assert PW.check_env(e)
    e2 = {"DSV41_PONE": "1"}
    PW.compose_env(e2, log=lambda s: None)
    assert "DS41_HISTORY_SRC" not in e2 and "PONE_STORE_RESUME" not in e2  # (Phase A: none of it)
    assert "PONE_STORE_REBUILD_BATCH" not in e2  # (a view rebuild: Phase B only)
    assert "PONE_APC_RING_PUT" not in e2 and "PONE_APC_DENSE_HEAD" not in e2  # (Phase A: no hits)
    e3 = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0", "PONE_WIRE_RESUME": "1", "PONE_STORE_IDS_DATA": "0"}
    PW.compose_env(e3, log=lambda s: None)
    with expect_error(ValueError, "PONE_STORE_IDS_DATA"):
        PW.check_env(e3)
    with expect_error(
        ValueError, "PONE_WIRE_CAPTURE_RESUME=1 with DS41_RING_CARRY_FIXED"
    ):  # (perf-trace §14.1, without trace B's RING_CARRY)
        PW.check_env(dict(e, PONE_WIRE_CAPTURE_RESUME="1", PONE_P_TRACE_RING_CARRY="0"))
    assert PW.check_env(dict(e, PONE_WIRE_CAPTURE_RESUME="1", DS41_RING_CARRY_FIXED="0", PONE_P_TRACE_RING_CARRY="0"))
    # (c9: composed ON under trace B; RING_CARRY's fixed read with prewritten ids lifts the page-copy refusal (perf-trace 16117e7962ed))
    assert e["PONE_WIRE_CAPTURE_RESUME"] == "1" and e["PONE_P_TRACE_RING_CARRY"] == "1" and PW.check_env(e)
    assert (e["DSV41_PONE_ENGRAM_PREPACK"], e["DS41_ENGRAM_PREPACK"]) == ("1", "on")  # (c9: tail eop, with SHARE)
    # (c9, store 12-04: Z1 + Z5 + the LUT latent kernel + LAT_ONCE composed in Phase B; Z5 only with rel7's rope tables)
    assert (e["PONE_P_SLABS_OFF"], e["PONE_P_CROPE_SRC"], e["PONE_STORE_LAT_KERNEL"], e["PONE_STORE_LAT_ONCE"]) == (
        "1",
        "rel7",
        "lut",
        "1",
    )
    assert "PONE_STORE_LAT_CAST" not in e and "PONE_STORE_REBUILD_CALL_STATS" not in e  # (not bit-exact / a diagnostic)
    for k_ in ("PONE_P_SLABS_OFF", "PONE_P_CROPE_SRC", "PONE_STORE_LAT_KERNEL", "PONE_STORE_LAT_ONCE"):
        assert k_ not in e2  # (Phase A: none)
    e_r = {"DSV41_PONE": "1", "PONE_WIRE_RESUME": "1"}  # (rel7's own sharded rope: no Z5)
    PW.compose_env(e_r, log=lambda s: None)
    assert "PONE_P_CROPE_SRC" not in e_r and e_r["PONE_P_SLABS_OFF"] == "1"
    e_o = {
        "DSV41_PONE": "1",
        "DSV41_ROPE_SHARD": "0",
        "PONE_WIRE_RESUME": "1",
        "PONE_P_SLABS_OFF": "0",
        "PONE_P_CROPE_SRC": "p",
        "PONE_STORE_LAT_KERNEL": "stock",
        "PONE_STORE_LAT_ONCE": "0",
    }  # (the c9 gate's OFF arm: explicit values win)  # fmt: skip
    o0 = dict(e_o)
    PW.compose_env(e_o, log=lambda s: None)
    assert all(e_o[k_] == v_ for k_, v_ in o0.items()) and PW.check_env(e_o)
    with expect_error(ValueError, "PONE_P_CROPE_SRC=rel7 needs"):
        PW.check_env(dict(e, DS41_ROPE_SRC="own"))
    with expect_error(ValueError, "PONE_P_CROPE_SRC=rel7 needs"):
        PW.check_env(dict(e, DS41_POS_DYNAMIC="off"))
    with expect_error(ValueError, "PONE_P_SLABS_OFF=1 needs"):
        PW.check_env(dict(e, DS41_STATIC_TABLES="on"))
    with expect_error(ValueError, "PONE_STORE_LAT_ONCE=1 needs"):
        PW.check_env(dict(e2, PONE_STORE_LAT_ONCE="1"))
    ft, m, p, st, tl, be = mk()
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    st.resume_ok = lambda: False
    assert (
        be.resume_ok() is False and be.begin(1, "a", CH, 3 * CH, False) == 0
    )  # (the store's views are not ready: from 0)
    be.drop(1)
    st.resume_ok = lambda: True
    assert be.resume_ok() is True and be.begin(1, "b", CH, 3 * CH, False) == CH


def test_check_mesh_l1_small(monkeypatch, expect_error):
    """the 1024 lane refuses a mesh opened below 24576 B of L1_SMALL a bank (c7 ON died at 20480); lane off or an unreadable view: no
    refusal (an unreadable view is logged)"""
    import sys
    import types

    class MV:
        def __init__(self, a, f):
            self.total_bytes_allocated_per_bank, self.total_bytes_free_per_bank = a, f

    sizes = {}
    fake = types.SimpleNamespace(
        BufferType=types.SimpleNamespace(L1_SMALL="l1s"), get_memory_view=lambda md, bt: MV(*sizes[(md, bt)])
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    logs = []
    sizes[("m24", "l1s")], sizes[("m20", "l1s")], sizes[("m0", "l1s")] = (2432, 22144), (2432, 18048), (0, 0)
    assert PW.check_mesh_l1_small("m24", True, log=logs.append) == 24576
    with expect_error(ValueError, "l1_small_size >= 24576"):
        PW.check_mesh_l1_small("m20", True, log=logs.append)
    assert PW.check_mesh_l1_small("m20", False, log=logs.append) == 20480
    assert PW.check_mesh_l1_small("m0", True, log=logs.append) is None and "not readable" in logs[-1]
    assert PW.check_mesh_l1_small("none", True, log=logs.append) is None  # (KeyError: no view)


def test_check_env_refuses_direct_int_positions_under_p_traces(expect_error):
    """store's direct-int sweep (12-04, after Z5): with P's chunk traces (PONE_P_TRACE=1) a catalog may not turn off the indirect fabric
    positions, keep P's slabs without the full traced history, or run the device Engram path (each takes direct position values)
    """
    e = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0", "PONE_WIRE_RESUME": "1"}
    PW.compose_env(e, log=lambda s: None)
    assert e["PONE_P_TRACE"] == "1" and PW.check_env(e)  # (the composition is safe)
    with expect_error(ValueError, "needs PONE_P_IND_FABRIC=1"):
        PW.check_env(dict(e, PONE_P_IND_FABRIC="0"))
    assert PW.check_env(dict(e, PONE_P_TRACE_HIST="ring"))  # (Z1: no slab read left)
    with expect_error(ValueError, "needs PONE_P_TRACE_HIST=full"):
        PW.check_env(dict(e, PONE_P_TRACE_HIST="ring", PONE_P_SLABS_OFF="0"))
    with expect_error(ValueError, "DS41_ENGRAM_DEVICE=on"):
        PW.check_env(dict(e, DS41_ENGRAM_DEVICE="on"))
    assert PW.check_env(
        dict(e, PONE_P_TRACE="0", PONE_P_IND_FABRIC="0", PONE_P_TRACE_HIST="ring", PONE_P_SLABS_OFF="0")
    )  # (eager)
    a = {"DSV41_PONE": "1", "DSV41_ROPE_SHARD": "0"}  # (Phase A: slabs kept, HIST=full composed)
    PW.compose_env(a, log=lambda s: None)
    assert PW.check_env(a)
    with expect_error(ValueError, "needs PONE_P_TRACE_HIST=full"):
        PW.check_env(dict(a, PONE_P_TRACE_HIST=""))


def test_release_p_slabs_all_sizes(monkeypatch):
    """store Z1 in build_backend: every P size's slot states (the 1024 lane's are its own, under PInProc.as_size) release their slabs
    with that size's KV caches; a P without as_size releases its one size"""
    from contextlib import contextmanager

    from models.demos.deepseek_v41_flash_d_p.tt import store_api as SA

    got = []
    monkeypatch.setattr(
        SA,
        "release_p_slabs",
        lambda states, kv, log=None: (got.append((kv, list(states))), dict(caches=len(states)))[1],
    )

    class RT:
        def state(self, kv, s):
            return (kv, s)

    class P:
        def __init__(self):
            self.kvs, self.kv, self.runtime, self.chunk = {5120: "kv5120", 1024: "kv1024"}, "kv5120", RT(), 5120

        @contextmanager
        def as_size(self, S):
            saved = self.kv
            self.kv = self.kvs[int(S)]
            try:
                yield self
            finally:
                self.kv = saved

    p = P()
    out = PW.release_p_slabs_all(p, (1024, 5120), 2, log=lambda s: None)
    assert out == [dict(caches=2), dict(caches=2)] and p.kv == "kv5120"
    assert got == [("kv1024", [("kv1024", 0), ("kv1024", 1)]), ("kv5120", [("kv5120", 0), ("kv5120", 1)])]
    got.clear()

    class P1:
        kv, runtime, chunk = "kv", RT(), 5120

    PW.release_p_slabs_all(P1(), (5120,), 1, log=lambda s: None)
    assert got == [("kv", [("kv", 0)])]


def test_second_request_while_one_is_in_prefill_is_refused(env, expect_error):
    ft, m, p, st, tl, be = mk()
    pp = pp_of(be)
    serve(pp, 0, "long", toks(0, 3 * CH), stop_after=1)
    with expect_error(RuntimeError, "no free P slot"):
        serve(pp, 1, "other", toks(1, 1000))


def test_chunk_contract_checks(env, expect_error):
    ft, m, p, st, tl, be = mk()
    t = toks(0, 9000)
    be.begin(2, "x", 0, 9000, False)
    with expect_error(RuntimeError, "P state ends at 0"):
        be.chunk(2, t, 5120, 9000, CH, True, None, False)
    with expect_error(ValueError, "geometry only"):
        be.chunk(2, t, 0, 2048, 2048, False, None, False)
    with expect_error(ValueError, "final"):
        be.chunk(2, t, 0, 5120, CH, True, None, False)
    with expect_error(RuntimeError, "no VisionP"):
        be.chunk(2, t, 0, 5120, CH, False, object(), False)
    be.drop(2)
    with expect_error(ValueError, "P7_P_MAXSEQ"):
        be.begin(2, "y", 0, 2_000_000, False)
    assert be.free_slots == [0] and st.binding is None


def test_start_above_zero_is_computed_from_zero_and_replanned(env):
    """Phase A: no resume (P reads its own slab); a piece that starts at h > 0 for a new request is recomputed from 0 (PPrefill A-10)"""
    ft, m, p, st, tl, be = mk()
    assert be.resume_ok() is False
    pp = pp_of(be)
    n = 12000
    t = toks(3, n)
    pp.run([(4, t, 5120, 10240)], {4: n}, {4: False}, {4: "h"})
    assert [(c["lo"], c["hi"]) for c in p.runtime.calls] == [(0, 5120), (5120, 10240)]
    assert pp.position(4) == 10240
    out = pp.run([(4, t, 10240, n)], {4: n}, {4: True}, {4: "h"})
    assert out[4][0] == 1000 + n % 997


def test_warm_runs_every_chunk_kind_and_leaves_nothing(env):
    ft, m, p, st, tl, be = mk()
    base = set(ft.live)
    be.warm(7)
    kinds = {(c["lo"] == 0, c["last"], c["hi"] - c["lo"] == CH) for c in p.runtime.calls}
    # cold / continued x zone / non-zone x full / partial (the cold non-zone partial chunk does not exist: a request < R is all zone)
    assert {
        (True, False, True),
        (False, False, True),
        (False, None, True),
        (False, None, False),
        (True, None, False),
        (True, None, True),
    } <= kinds
    assert m.released == [7, 7, 7] and not m.hasher.st.cache.any()  # (no Engram history written by the junk requests)
    assert set(ft.live) == base and be.free_slots == [0] and st.binding is None and tl.req is None


def test_ladder_rung_without_decoder_runs_every_layer(env):
    ft, m, p, st, tl, be = mk(nl=4)
    assert not be.decoder
    pp = pp_of(be)
    n = 11000
    out = serve(pp, 6, "rung", toks(9, n))
    assert out[6][0] == 1000 + n % 997
    assert all(c["last"] is None for c in p.runtime.calls) and sorted(L for (u, L) in st.carry if u == 6) == [
        0,
        1,
        2,
        3,
    ]


# ---- the APC wrapper ---------------------------------------------------------------------------------------------------------------------
class StandInApc:
    """the PoneApc surface ApcBackend uses (begin / tap_at / committing / commit / set_resume / stats), with the order of calls"""

    def __init__(self, st):
        self.st, self.calls, self.stats = st, [], {"tap_missed": 0, "taps": 0}
        self.resume = None

    def set_resume(self, fn):
        self.resume = fn

    def begin(self, user, rid, start, total, nocommit):
        assert self.st.binding is None, "the APC binds BEFORE the store"
        self.calls.append(("begin", user, start))
        return 0, None

    def tap_at(self, user, lo, hi, final):
        return None

    def committing(self, user):
        return True

    def commit(self, user, tokens, lo, hi, carry_rows=None, tap_rows=None, tapped_at=None):
        self.calls.append(("commit", user, lo, hi, carry_rows is None))
        return []


def test_apc_wrapper_order_and_no_hits(env):
    from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import ApcBackend

    ft, m, p, st, tl, be = mk()
    apc = StandInApc(st)
    wb = ApcBackend(be, apc, sizes=(CH,))
    assert apc.resume is not None and apc.resume() is False  # (the hook plans no hit while P cannot resume)
    pp = pp_of(wb)
    n = 12000
    out = serve(pp, 2, "w", toks(4, n))
    assert out[2][0] == 1000 + n % 997
    assert apc.calls == [
        ("begin", 2, 0),
        (
            "commit",
            2,
            0,
            5120,
            False,
        ),  # (P's carry offered at every chunk end: PoneBackend.halo_rows, apc A-9 row 1, pb3)
        ("commit", 2, 5120, 10240, False),
        ("commit", 2, 10240, n, False),
    ]
    pp.abort(2)
    assert be.free_slots == [0]


class StandInHitApc(StandInApc):
    """+ hits (PoneApc's restore surface): begin at start > 0 -> (start, plan) with halo records A and B; restore_carry hands each part's
    restored rows to on_part (PONE_APC_RING_PUT=0: the rows path), part B only when the plan has a B record; the hit's records stay pinned
    until restored_done (apc_paged: halo_pins); park_record / park_plan as an APC park at a block end the request's hit published
    """

    def __init__(self, st, parts):
        super().__init__(st)
        self.parts, self.t_halo, self.cstage, self.hook = parts, 0.0, None, None
        self.base, self.pinned = {}, set()

    def begin(self, user, rid, start, total, nocommit):
        self.calls.append(("begin", user, start))
        if start <= 0:
            return 0, None
        self.base.setdefault(rid, 100_000 * (len(self.base) + 1))
        self.pinned.add(rid)
        return start, types.SimpleNamespace(rid=rid, hit_tokens=start, halo_a=1, halo_b=2, src_rid=None)

    def restore_keys(self, user, plan, total):
        self.calls.append(("keys", user, plan.hit_tokens))

    def rows(self, rid, part, h):
        return {
            L: torch.full((1, 1, 128, W), float(self.base[rid] + h + 1000 * (part == "B") + L))
            for L in self.parts[part]
        }

    def restore_carry(self, user, plan, put_carry=None, halo_dst=None, on_part=None, rows_only=False):
        assert rows_only, "the rows path (PONE_APC_RING_PUT=0)"
        assert getattr(plan, "own", False) or plan.rid in self.pinned, "a hit's records are pinned until restored_done"
        for part, slot in (("A", plan.halo_a), ("B", plan.halo_b)):
            if slot is not None and int(slot) >= 0:
                on_part(part, plan.hit_tokens, list(self.parts[part]), self.rows(plan.rid, part, plan.hit_tokens))
        self.calls.append(("carry", user, plan.hit_tokens))

    def restore_host(self, user, plan, total, tokens):
        self.calls.append(("host", user, plan.hit_tokens))

    def restored_done(self, user, t0, apc_s=None):
        self.pinned.discard(self.rid_of[int(user)])

    def committing(self, user):
        return False

    def line(self):
        return "pone APC: stand-in"

    def park_record(self, user, end, rows):
        return None  # (the hit's own record at its tip: kept)

    def park_plan(self, user, end):
        # (the request's own record at the park point: the hit's tip record here, B included; not a pending hit's pin)
        return types.SimpleNamespace(rid=self.rid_of[int(user)], hit_tokens=int(end), halo_a=1, halo_b=2, own=True)


def _hit_p(p):
    """P's restore hooks on the fakes: carry_restored loads each layer's window carry at h (the rows given, or the switch halos / rings when
    None) and leaves P's ring holding [h - 128, h) (load_ring_device); seed_history sets the slot's id history; every chunk records what it
    consumed (the loaded carry, which it uses up, and the slot's history). -> the consumed list"""
    loaded, seeded, consumed = {}, {}, []

    def carry_restored(store, slot, part, h, layers, rows=None):
        win = p.runtime.state(None, slot).window
        for L in layers:
            win[int(L)].ring.write(int(L), int(h) - 128, 128, int(h), None)
        loaded.setdefault(slot, {})[part] = (
            int(h),
            None if rows is None else {int(L): rows[L].clone() for L in layers},
        )

    def seed_history(slot, tokens, h, spans=None, sent=None):
        seeded[slot] = (int(h), torch.as_tensor(tokens).reshape(-1)[: int(h)].clone())

    orig = p.runtime.prefill_chunk

    def chunk(inp, kv, **k):
        s = k["slot_id"]
        consumed.append(
            dict(
                lo=k["actual_start"], hi=k["actual_end"], last=k["last"], loaded=loaded.pop(s, {}), seeded=seeded.get(s)
            )
        )
        return orig(inp, kv, **k)

    p.carry_restored, p.seed_history, p.runtime.prefill_chunk = carry_restored, seed_history, chunk
    return consumed


def _same_chunk_state(a, b):
    assert (a["lo"], a["hi"], a["last"]) == (b["lo"], b["hi"], b["last"])
    assert sorted(a["loaded"]) == sorted(b["loaded"]), (sorted(a["loaded"]), sorted(b["loaded"]))
    for part in a["loaded"]:
        (ha, ra), (hb, rb) = a["loaded"][part], b["loaded"][part]
        assert ha == hb and (ra is None) == (rb is None), (part, ha, hb, ra is None, rb is None)
        if ra is not None:
            assert sorted(ra) == sorted(rb) and all(torch.equal(ra[L], rb[L]) for L in ra), part
    assert a["seeded"][0] == b["seeded"][0] and torch.equal(a["seeded"][1], b["seeded"][1])


@pytest.mark.parametrize("mode", ["auto", "apc"])
@pytest.mark.parametrize("path", ["run", "preunpark"])
def test_prebound_hit_parked_before_its_first_chunk_resumes_exactly(env, monkeypatch, path, mode):
    """g4k5_b16_43 [M] (served, srpt + pre-bind + DEFER_REBUILD + switch halos, 12-05 02:05:33): request A is pre-bound at its APC hit h at a
    decode step (its hit restore pending: the history seed + host state wait for the first chunk's tokens), the next prefill step admits a
    shorter request B instead (srpt), whose begin parks A before A ran a chunk; B finishes; A's first piece must resume A exactly as if it
    had never been parked: no 'holds no request in prefill' (ApcBackend.chunk ran the pending restore's seed_history before the wire had
    re-bound A's P slot), and P's state at A's first chunk (the carry it loads, parts A AND B: the decoder carry its zone at the request's
    start reads with PONE_TAIL_RESUME_B, which the switch halos never held; the slot's id history) equal to a run without the park, also
    when A was pre-unparked at a decode step (no crash there, but part B was lost) and for an APC-record park (PONE_WIRE_PARK_MODE=apc)
    """
    from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import ApcBackend

    for k, v in (("PONE_WIRE_RESUME", "1"), ("PONE_WIRE_DEFER_REBUILD", "1"), ("PONE_TAIL_RESUME_B", "1"), ("PONE_APC_RING_PUT", "0"),
                 ("PONE_WIRE_PARK_MODE", mode)):  # fmt: skip
        monkeypatch.setenv(k, v)
    # (A's suffix 1500 < 2668: its zone starts at h and reads the decoder carry restored at h)
    hA, nA = 2 * CH, 2 * CH + 1500
    hB, nB = 3 * CH, 3 * CH + 900
    tA, tB = toks(61, nA), toks(62, nB)

    def setup():
        ft, m, p, st, tl, be = mk()
        st.resume_ok = lambda: True
        _deferring_store(st, pieces=3)
        sh = st.switch_halos = type("H", (), {"held": {}})()
        put0 = st.put_carry

        def put_carry(L, rows, end, order="natural"):
            sh.held[(st.binding.user, int(L))] = int(end)
            return put0(L, rows, end, order)

        st.put_carry = put_carry
        consumed = _hit_p(p)
        parts = {"A": [L for L in range(20)], "B": list(p.runtime.decoder)}
        apc = StandInHitApc(st, parts)
        wb = ApcBackend(be, apc, sizes=(CH,))
        apc.rid_of = {5: "A", 2: "B"}
        pp = pp_of(wb)
        return be, wb, apc, pp, consumed

    # the reference: A pre-bound, its first piece next
    be0, wb0, apc0, pp0, ref = setup()
    assert pp0.prebind(5, "A", hA, nA, tokens=tA) == hA
    out0 = pp0.run([(5, tA, hA, nA)], {5: nA}, {5: True}, {5: "A"}, None, False)
    assert ref[-1]["lo"] == hA and sorted(ref[-1]["loaded"]) == ["A", "B"]
    # the park: A pre-bound, B (another hit) admitted first parks A before A's first chunk, B ends, then A's first piece
    be, wb, apc, pp, got = setup()
    assert pp.prebind(5, "A", hA, nA, tokens=tA) == hA
    pp.run([(2, tB, hB, nB)], {2: nB}, {2: True}, {2: "B"}, None, False)
    assert (
        5 in be.parked and be.parked[5].chunks == 0 and be.parked[5].park_mode == ("apc" if mode == "apc" else "halo")
    )
    assert got[-1]["lo"] == hB  # (B's chunk used up the slot's loaded carry; the slot's history is B's)
    if path == "preunpark":
        gen = types.SimpleNamespace(pp=pp, m=types.SimpleNamespace(release_user=lambda u: None))
        assert PD.prebind_hook(gen, "A", -1, hA, nA) == hA and be.req[5].unpark_pending
    out = pp.run([(5, tA, hA, nA)], {5: nA}, {5: True}, {5: "A"}, None, False)
    _same_chunk_state(got[-1], ref[-1])
    assert out[5] == out0[5]
    assert be.stats["unparks_hit_restore"] == 1 and not apc.pinned and not apc0.pinned
    assert wb.pending_restore == {} and wb.parked == {} and be.parked == {} and be.req == {} and be.free_slots == [0]
    pp.abort(5)
    pp.abort(2)


def test_rel7_paged_apc_is_refused(env, expect_error):
    class NotPone:
        pass

    m = FakeRel7(FT())
    m.__dict__["apc_paged"] = NotPone()
    with expect_error(ValueError, "PagedApc"):
        PW.apc_of(m)
    m.__dict__["apc_paged"] = None
    assert PW.apc_of(m) is None


def test_rel7_experts_dict_has_the_consumers_keys(env):
    """tail's provider -> share's consumer (moe_block_v2_adapter: perm = a permutation of the 384 experts, ring 40); G0m m1 caught it missing"""
    es = type("ES", (), {"tt_w0_w1": "w01", "tt_w2": "w2"})()
    lay = type("L", (), {})()
    lay.moe = type("M", (), {})()
    lay.moe.decode = type("D", (), {"expert_state": es})()
    m = type("Rel7", (), {"built": [(L, lay, None) for L in range(40)]})()
    d = PT.Rel7Weights(m).experts(7)
    assert sorted(d["perm"]) == list(range(384)) and d["ring"] == 40 and d["layout"] == "ring40"
    assert d["w0_w1"] == "w01" and d["w2"] == "w2" and d["fmt"] == "bfp4"


class _VC:
    """vision_p.VisChunk's surface the wire reads (mask over the chunk's rows)"""

    def __init__(self, start, n, spans):
        self.start, self.n = start, n
        self.mask = torch.zeros(n, dtype=torch.bool)
        for a, b in spans:
            self.mask[max(a - start, 0) : max(min(b - start, n), 0)] = True


def test_image_chunks_reach_p_and_rel7s_engram_is_dead_on_image_positions(env, expect_error):
    ft, m, p, st, tl, be = mk()
    t = toks(5, 9000)
    spans = [(100, 400), (5000, 5300)]
    be.begin(1, "img", 0, 9000, True)
    with expect_error(RuntimeError, "no VisionP"):
        be.chunk(1, t, 0, 5120, CH, False, _VC(0, CH, spans), False)
    be.drop(1)
    p.runtime.vision = object()  # (VisionP installed at P's build)
    pp = pp_of(be)
    pp.chunk_vis = lambda seq, lo, n: _VC(lo, n, spans)
    for lo in (0, 5120):
        hi = min(lo + CH, 9000)
        pp.run([(1, t, lo, hi)], {1: 9000}, {1: hi == 9000}, {1: "img"}, {1: "seq"}, False)
    assert all(c["vis"] is not None for c in p.runtime.calls)
    want = m.hasher.st.token_map[t].clone()
    for a, b in spans:
        want[a:b] = -1
    assert torch.equal(m.hasher.st.cache[1, :9000], want)


def test_attach_vision_only_with_p_vision_and_a_tower(env):
    ft, m, p, st, tl, be = mk()
    gen = type("G", (), {})()
    gen.pp, gen.vision, gen.m = pp_of(be), None, m
    assert PW.attach_vision(gen) is False  # (no tower)
    gen.vision = type("V", (), {"ccl": "ccl"})()
    assert PW.attach_vision(gen) is False  # (P_VIS off: P has no VisionP)
    got = []
    p.runtime.vision = type("VP", (), {"attach_tower": lambda self, v: got.append(v)})()
    m.ccl = "ccl"
    assert PW.attach_vision(gen, log=lambda s: None) is True and got == [gen.vision]


# ---------------------------------------------------------------------------------------------------------------- trace B in the served path
def test_trace_b_composition_is_opt_in_and_ordered(monkeypatch):
    """DSV41_PONE_TRACE_B=1 composes perf-trace's trace B flags + tail's PONE_TAIL_TRACE in their order; without it none of them"""
    monkeypatch.setitem(
        PW.GATES, "DSV41_PONE_TRACE_B", False
    )  # (c7 composes it ON by its gate: the opt-in is tested with the line off)
    names = [
        "PONE_P_TRACE_B",
        "PONE_P_TRACE_ZONE_IX",
        "PONE_P_TRACE_END_MASK",
        "PONE_P_TRACE_RING_CARRY",
        "PONE_TAIL_TRACE",
    ]
    off = {"DSV41_PONE": "1"}
    PW.compose_env(off, log=lambda s: None)
    assert not any(k in off for k in names)
    on = {"DSV41_PONE": "1", "DSV41_PONE_TRACE_B": "1"}
    PW.compose_env(on, log=lambda s: None)
    assert all(on[k] == "1" for k in names)
    order = [n for n, _, _ in PW.composed_flags({"DSV41_PONE": "1", "DSV41_PONE_TRACE_B": "1"}) if n in names]
    assert order == names
    explicit = {
        "DSV41_PONE": "1",
        "DSV41_PONE_TRACE_B": "1",
        "PONE_P_TRACE_RING_CARRY": "0",
    }  # (an explicit value wins)
    PW.compose_env(explicit, log=lambda s: None)
    assert explicit["PONE_P_TRACE_RING_CARRY"] == "0" and explicit["PONE_TAIL_TRACE"] == "1"


def _trace_b_backend(ft):
    import dataclasses as _dc

    @_dc.dataclass(frozen=True)
    class Key:
        chunk: int
        kind: str

    class Rec:
        def __init__(self, out):
            self.out = out

    class TS:
        def __init__(self):
            self.traces, self.frozen, self.log = {}, False, []

        def capture(self, key, prepare, device_half, graph_check=False):
            assert key not in self.traces and not self.frozen
            self.traces[key] = Rec(device_half())
            self.log.append(("capture", key.kind))

        def run(self, key, prepare):
            self.log.append(("run", key.kind))
            return key in self.traces

    return Key, TS


@pytest.mark.parametrize("by_key", [False, True])
def test_traced_final_chunk_finish_trace_and_last_out_ownership(env, by_key):
    """trace B: after a REPLAYED final chunk (rt.last_out_traced, last_out = that key's kept output) the wire never frees last_out; the
    tail's finish is its own trace per final key, captured in the capture pass right after the key, replayed afterwards (finish_host with
    own=False); after the freeze a final key without a finish trace takes PTail.finish (which never frees last_out); an eager final chunk
    is freed as before. by_key (perf-trace keepbuf, c9z trackgate): the kept output is the size's persistent buffer (the trace's rec.out
    is None) and the runtime names the replayed key in rt.last_out_key; the wire drops it with last_out"""
    ft, m, p, st, tl, be = mk()
    Key, TS = _trace_b_backend(ft)
    rt = p.runtime
    ts = rt.ptraces = TS()
    rt.ptrace_capture = False
    kept = {}
    tl.trace = True
    calls = []
    tl.finish_check = lambda lo: calls.append(("check", lo))

    def finish_device(out):
        assert out.is_allocated()
        calls.append(("device",))
        return (ft.from_torch(torch.tensor([[7]]), device=_MD()), ft.from_torch(torch.zeros(1, 8), device=_MD()))

    def finish_host(tok_t, logits, own=True):
        assert not own, "a replayed finish trace's outputs are the trace's"
        r_ = tl.req
        calls.append(("host", r_["n"]))
        tl.req = None
        return 2000 + r_["n"] % 997, None

    tl.finish_device, tl.finish_host = finish_device, finish_host
    orig_prefill = rt.prefill_chunk

    def prefill(*a, **k):  # (the final chunk replayed: last_out is the key's kept output, trace-owned)
        orig_prefill(*a, **k)
        rt.last_out_traced = False
        if rt.keep_last_out:
            key = Key(CH, "zone_p+out")
            if key not in ts.traces:
                ts.traces[key] = type("R", (), {})()
                ts.traces[key].out = None if by_key else rt.last_out
                kept["out"] = rt.last_out
            else:
                ft.deallocate(rt.last_out)  # (the fake made a new one: the trace's kept output stands for it)
            rt.last_out, rt.last_out_traced = kept["out"], True
            if by_key:
                rt.last_out_key = key

    rt.prefill_chunk = prefill
    pp = pp_of(be)
    rt.ptrace_capture = True  # (the boot capture pass: the finish trace captured right after the final key)
    out = serve(pp, 2, "c1", toks(1, 6000))
    assert out[2][0] == 2000 + 6000 % 997
    assert ("capture", "zone_p+out+fin") in ts.log and ("run", "zone_p+out+fin") in ts.log
    assert kept["out"].is_allocated(), "a trace-owned last_out was freed"
    assert rt.last_out is None and not rt.last_out_traced and getattr(rt, "last_out_key", None) is None
    rt.ptrace_capture, ts.frozen = False, True
    ts.log.clear()
    calls.clear()
    out = serve(pp, 3, "c2", toks(2, 6000))
    assert out[3][0] == 2000 + 6000 % 997 and ts.log == [("run", "zone_p+out+fin")]
    assert [c[0] for c in calls] == ["check", "host"], "a replay runs no device-half Python"
    assert kept["out"].is_allocated() and be.stats["finish_traced"] == 2
    # a final key with no finish trace after the freeze: PTail.finish (eager), last_out still the trace's
    del ts.traces[Key(CH, "zone_p+out+fin")]
    tl.log.clear()
    out = serve(pp, 4, "c3", toks(3, 6000))
    assert out[4][0] == 1000 + 6000 % 997 and tl.log[-1][0] == "finish" and be.stats["finish_eager"] == 1
    assert kept["out"].is_allocated()


# ============================================================================================================ the 1024 lane (tail 12-04)
LANE = 1024


class FakeLaneP(FakeP):
    """P built with PONE_P_SIZES=5120,1024: the runtime serves both (sizes()), ``as_size`` swaps P's chunk / KV / model and the runtime's
    slot states (PInProc.as_size + DS41PrefillRuntime.as_size); every prefill call records the size it ran at"""

    def __init__(self, ft, owner, nl=NL):
        super().__init__(ft, owner, nl=nl)
        rt = self.runtime
        rt.sizes = lambda: [CH, LANE]
        rt.cur = CH
        self._lane = dict(kv=object(), model=FakeModelP(ft, rt.decoder), states={})
        orig = rt.prefill_chunk

        def prefill(*a, **k):
            orig(*a, **k)
            rt.calls[-1]["size"] = rt.cur
            rt.calls[-1]["kv"] = a[1] if len(a) > 1 else k.get("kv")

        rt.prefill_chunk = prefill
        with self.as_size(LANE):  # (the lane's slot state: P's load-time buffers, made at add_size / compile)
            rt.state(self.kv, 0)

    def as_size(self, size):
        import contextlib

        @contextlib.contextmanager
        def ctx():
            if int(size) == CH:
                yield self
                return
            assert int(size) == LANE and self.runtime.cur == CH, "nested / unknown size"
            rt, ln = self.runtime, self._lane
            saved = (self.chunk, self.kv, self.model, rt.states)
            self.chunk, self.kv, self.model, rt.states, rt.cur = LANE, ln["kv"], ln["model"], ln["states"], LANE
            try:
                yield self
            finally:
                ln["states"] = rt.states
                self.chunk, self.kv, self.model, rt.states = saved
                rt.cur = CH

        return ctx()


class FakeLaneStore(FakeStore):
    """a store with a block key cache a P size (store d0dfc6b0afc): bind(size=) picks one, a chunk of the other size is refused"""

    def bind(self, user, row, write_from, total, in_zone=False, tag=None, size=None):
        b = super().bind(user, row, write_from, total, in_zone, tag)
        self.size = size
        self.log.append(("size", user, size))
        return b

    def chunk(self, lo, hi, S):
        assert self.binding is not None and hi <= self.binding.total and S == self.size, (S, self.size)
        self.log.append(("chunk", self.binding.user, lo, hi))


def mk_lane(ft=None):
    ft = ft or FT()
    m = FakeRel7(ft)
    p = FakeLaneP(ft, own_owner)
    st = FakeLaneStore(ft)
    tl = FakeTail(ft, store=st)
    p.runtime.expect_store, p.runtime.expect_tail = st, tl

    def payload(ids, lo, hi, size=CH):
        assert hi - lo <= size
        return ft.from_torch(torch.as_tensor(ids[lo:hi]), device=_MD())

    scratch = ft.from_torch(torch.zeros(1, 1, 128, W), device=_MD())
    be = PW.PoneBackend(
        m, p, st, tl, tt=ft, payload=payload, log=lambda s: None, carry=fake_select_carry(ft), snap_scratch=scratch
    )
    return ft, m, p, st, tl, be


def pp_lane(be):
    cap = PD.PCapacity(step_tokens=CH, sizes=(LANE, CH), step_users=1, inflight=2)
    return PD.PPrefill(be, cap, release_user=None, log=lambda s: None)


def test_lane_composition(env, monkeypatch):
    monkeypatch.setitem(
        PW.GATES, "DSV41_PONE_LANE", False
    )  # (c7 composes it ON by its gate: the opt-in is tested with the line off)
    monkeypatch.setitem(PW.GATES, "DSV41_PONE_TRACE_B", False)
    e = {"DSV41_PONE": "1"}
    PW.compose_env(e, log=lambda s: None)
    assert (
        e["DSV41_PONE_SIZES"] == "5120" and "PONE_P_SIZES" not in e and "DSV41_PONE_LANE" not in e
    )  # (gated off by default)
    assert "PONE_P_SHARE_KBUF" not in e  # (only with the lane)
    e = {"DSV41_PONE": "1", "DSV41_PONE_LANE": "1"}
    PW.compose_env(e, log=lambda s: None)
    assert (
        e["DSV41_PONE_SIZES"] == "1024,5120" and e["PONE_P_SIZES"] == "5120,1024" and e["DSV41_PONE_LANE_MAX"] == "1024"
    )
    assert e["PONE_P_SHARE_KBUF"] == "1"  # (tail 12-04: g4i2 B=16 OOM)
    assert "PONE_P_TRACE_RING_REP" not in e  # (only with trace B)
    e = {"DSV41_PONE": "1", "DSV41_PONE_LANE": "1", "DSV41_PONE_TRACE_B": "1"}
    PW.compose_env(e, log=lambda s: None)
    assert e["PONE_P_TRACE_RING_REP"] == "1" and e["PONE_P_TRACE_B"] == "1"
    e = {"DSV41_PONE": "1", "DSV41_PONE_LANE": "1", "DSV41_PONE_LANE_MAX": "2048"}  # (explicit values win)
    PW.compose_env(e, log=lambda s: None)
    assert e["DSV41_PONE_LANE_MAX"] == "2048"
    assert PW.GATES["DSV41_PONE_LANE"] is False


def test_lane_request_size_rule(env):
    S = (LANE, CH)
    assert (
        PD.request_size(0, 1024, S) == LANE and PD.request_size(0, 1025, S) == CH and PD.request_size(0, 1, S) == LANE
    )
    assert (
        PD.request_size(5120, 6000, S) == LANE and PD.request_size(5120, 7000, S) == CH
    )  # (a resume: what P computes)
    assert PD.request_size(0, 300, (CH,)) == CH  # (one size)
    env.setenv("DSV41_PONE_LANE_MAX", "2048")
    assert PD.request_size(0, 2048, S) == LANE and PD.request_size(0, 2049, S) == CH


@pytest.mark.parametrize("n", [700, 1024, 1025, 6000, 12345])
def test_lane_request_runs_one_size_end_to_end(env, n):
    env.setenv("DSV41_PONE_LANE", "1")
    ft, m, p, st, tl, be = mk_lane()
    base = set(ft.live)
    pp = pp_lane(be)
    u, rid = 3, f"l{n}"
    out = serve(pp, u, rid, toks(n, n))
    assert out[u][0] == 1000 + n % 997
    want = LANE if n <= 1024 else CH
    calls = p.runtime.calls
    assert calls and all(c["size"] == want for c in calls), [(c["lo"], c["hi"], c["size"]) for c in calls]
    lane_kv = p._lane["kv"]
    assert all((c["kv"] is lane_kv) == (want == LANE) for c in calls)  # (the lane's KV slots, P.as_size)
    plan = PT.zone_plan(n, want)
    assert [(c["lo"], c["hi"], c["last"]) for c in calls] == plan
    assert ("size", u, want) in st.log and [x[2:] for x in st.log if x[0] == "chunk"] == [
        (lo, hi) for lo, hi, _ in plan
    ]
    assert tl.log[-1] == ("finish", u, n, plan[-1][0], False)
    for L in (0, 20, 39):  # (the carries from the request's own size's windows)
        assert st.carry[(u, L)][0] == n
    kept = {t.buf["uid"] for t in be._inps.values()} | ({be._inp.buf["uid"]} if be._inp is not None else set())
    assert set(ft.live) - base <= kept, f"leaked {sorted(set(ft.live) - base - kept)}"  # (only the persistent inputs)
    assert be.free_slots == [0] and not be.req and be.last_size[u] == want


def test_lane_off_two_sizes_runs_the_main_size(env):
    (
        ft,
        m,
        p,
        st,
        tl,
        be,
    ) = mk_lane()  # (P built with both sizes, DSV41_PONE_LANE unset: every request at 5120, as before)
    pp = pp_of(be)
    out = serve(pp, 1, "o", toks(1, 700))
    assert out[1][0] == 1000 + 700 % 997 and all(c["size"] == CH for c in p.runtime.calls)


def test_lane_chunk_of_another_size_refused(env, expect_error):
    env.setenv("DSV41_PONE_LANE", "1")
    ft, m, p, st, tl, be = mk_lane()
    t = toks(0, 700)
    be.begin(2, "x", 0, 700, False)
    assert be.req[2].size == LANE
    with expect_error(ValueError, "geometry only"):
        be.chunk(2, t, 0, 700, CH, True, None, False)
    be.drop(2)


class _MainVisionP:
    """vision_p.VisionP's check at begin: P_VIS is installed on the MAIN model (VisionP.install: runtime.model, its chunk), and
    adapter._run calls ``V.begin(vis, start)`` with no size, so n = the main model's chunk (vision_p.py VisionP.begin)
    """

    def __init__(self):
        self.seen = []

    def begin(self, vc, start, n=None):
        n = int(n or CH)
        if vc is not None:
            assert vc.n == n and vc.start == int(
                start
            ), f"P_VIS: VisChunk [{vc.start}, +{vc.n}) for the chunk [{start}, +{n})"
        self.seen.append((int(start), n))


def _with_vision(p):
    """P with VisionP installed: every prefill call with an image chunk goes through VisionP.begin first (as adapter._run does)"""
    V = _MainVisionP()
    p.runtime.vision = V
    orig = p.runtime.prefill_chunk

    def prefill(*a, **k):
        if k.get("vis") is not None:
            V.begin(k["vis"], k["actual_start"])
        return orig(*a, **k)

    p.runtime.prefill_chunk = prefill
    return V


def _serve_img(pp, u, rid, t, spans, start=0):
    n = int(t.numel())
    pp.chunk_vis = lambda seq, lo, size: _VC(lo, size, spans)
    lo, out = start, None
    while lo < n:
        hi = min(lo + CH, n)
        out = pp.run([(u, t, lo, hi)], {u: n}, {u: hi == n}, {u: rid}, {u: "seq"}, False)
        lo = hi
    return out


def test_lane_image_chunk_reaches_visionp_at_the_main_size_only(env):
    """the c9z failure (g4k2 / g4l2 / g4kd [M]): an image chunk planned on the 1024 lane reaches VisionP, which is the main model's:
    "P_VIS: VisChunk [0, +1024) for the chunk [0, +5120)" (reproduced on the fake: P at the lane, a 1024 VisChunk)"""
    env.setenv("DSV41_PONE_LANE", "1")
    ft, m, p, st, tl, be = mk_lane()
    _with_vision(p)
    inp = ft.from_torch(torch.zeros(LANE), device=_MD())
    with p.as_size(LANE):
        msg = r"P_VIS: VisChunk \[0, \+1024\) for the chunk \[0, \+5120\)"
        with pytest.raises(AssertionError, match=msg):  # allow-pytest.raises: --noconftest G0
            p.runtime.prefill_chunk(inp, p.kv, slot_id=0, actual_start=0, actual_end=700, vis=_VC(0, LANE, [(10, 50)]))


@pytest.mark.parametrize("n", [700, 1024, 9000])
def test_lane_image_request_runs_the_main_size(env, n):
    """tail 12-04 (coordinator: every image request killed the engine on c9z): with the lane on, an image request runs at P's main size end
    to end, a short one the lane's rule would take (700, 1024) and a long one; the driver's plan (request_size(image=True)) and the wire
    (begin(image=True)) agree, VisionP sees main-size chunks only; a text request of the same length still takes the lane
    """
    env.setenv("DSV41_PONE_LANE", "1")
    ft, m, p, st, tl, be = mk_lane()
    V = _with_vision(p)
    pp = pp_lane(be)
    u, t, spans = 2, toks(31, n), [(5, 120), (n - 200, n - 150)]
    out = _serve_img(pp, u, "img", t, spans)
    assert out[u][0] == 1000 + n % 997
    calls = p.runtime.calls
    assert calls and all(c["size"] == CH and c["vis"] is not None for c in calls), [(c["lo"], c["size"]) for c in calls]
    assert [(c["lo"], c["hi"], c["last"]) for c in calls] == PT.zone_plan(n, CH)
    assert V.seen and all(sz == CH for _, sz in V.seen)
    assert ("size", u, CH) in st.log and be.last_size[u] == CH
    # (a text request of the same length: the lane, as before)
    k0 = len(calls)
    serve(pp, 3, "txt", toks(32, n))
    want = LANE if n <= 1024 else CH
    assert all(c["size"] == want and c["vis"] is None for c in p.runtime.calls[k0:])


def test_lane_image_request_size_rule(env):
    S = (LANE, CH)
    assert PD.request_size(0, 700, S) == LANE and PD.request_size(0, 700, S, image=True) == CH
    assert PD.request_size(5120, 6000, S, image=True) == CH and PD.request_size(0, 300, (CH,), image=True) == CH


def test_lane_wire_refuses_an_image_chunk_on_the_lane(env, expect_error):
    """the wire's own check before P (instead of VisionP's assert deep in the adapter): a request begun without image=True on the lane that
    then gets an image chunk is refused with the reason"""
    env.setenv("DSV41_PONE_LANE", "1")
    ft, m, p, st, tl, be = mk_lane()
    _with_vision(p)
    t = toks(33, 700)
    be.begin(1, "x", 0, 700, True)
    assert be.req[1].size == LANE
    with expect_error(RuntimeError, "image requests run at P's main size"):
        be.chunk(1, t, 0, 700, LANE, True, _VC(0, LANE, [(5, 50)]), False)
    assert p.runtime.calls == []
    be.drop(1)
    be.begin(1, "y", 0, 700, True, image=True)
    assert be.req[1].size == CH


def test_lane_prebound_image_request_bound_again_at_the_main_size(env, monkeypatch):
    """a prebind (a decode step) does not know the request has images: a resume it bound on the lane is aborted and bound again at the main
    size by its first piece (prebind_lost_image), whose chunks then run at 5120"""
    env.setenv("DSV41_PONE_LANE", "1")
    monkeypatch.setenv("PONE_WIRE_RESUME", "1")
    monkeypatch.setenv("PONE_WIRE_DEFER_REBUILD", "1")
    monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
    n, h = CH + 700, CH
    ft, m, p, st, tl, be = mk_lane()
    _deferring_store(st, pieces=2)
    V = _with_vision(p)
    p.seed_history = lambda slot, tokens, h_, *a: None
    p.carry_restored = lambda store, slot, part, h_, layers, rows=None: None
    orig_begin = be.begin

    # (ApcBackend's begin restores a hit's carries, part B too: the zone at the resume)
    def begin(u, rid, start, total, noc, **kw):
        got = orig_begin(u, rid, start, total, noc, **kw)
        if start > 0:
            be.carry_restored(u, "B", start, list(range(20, 40)))
        return got

    be.begin = begin
    pp = pp_lane(be)
    t = toks(34, n)
    assert pp.prebind(1, "a", h, n, tokens=t) == h and pp._rsize[1] == ("a", LANE) and be.req[1].size == LANE
    _serve_img(pp, 1, "a", t, [(h + 10, h + 90)], start=h)
    assert pp.stats["prebind_lost_image"] == 1 and pp.stats.get("prebind_used", 0) == 0
    assert p.runtime.calls and all(c["size"] == CH for c in p.runtime.calls) and all(sz == CH for _, sz in V.seen)


def test_lane_warm_and_park(env):
    env.setenv("DSV41_PONE_LANE", "1")
    ft, m, p, st, tl, be = mk_lane()
    be.WARM_REQUESTS = (6000,)
    be.warm(0)
    by = {}
    for c in p.runtime.calls:
        by.setdefault(c["size"], []).append((c["lo"], c["hi"]))
    assert by[LANE] == [(0, n) for n in be.LANE_REQUESTS] and by[CH] == [(0, 5120), (5120, 6000)]
    be.begin(4, "y", 0, 700, False)
    assert be.can_park(4) is not None  # (a lane request never parks)
    be.drop(4)
    env.delenv("DSV41_PONE_LANE")
    assert be._lane_requests() == ()


def test_lane_resume_hooks_use_the_requests_size(env):
    """Phase B (PONE_WIRE_RESUME=1): an APC hit at h whose suffix is a lane request; the APC's restore hooks (row 8 seed_history, rows 4-6
    carry_restored) reach P's slot state of the request's size (PInProc reads runtime.state(self.kv, slot) under as_size)
    """
    env.setenv("DSV41_PONE_LANE", "1")
    env.setenv("PONE_WIRE_RESUME", "1")
    ft, m, p, st, tl, be = mk_lane()
    seen = []
    p.seed_history = lambda slot, tokens, h, *a: seen.append(("seed", p.kv, p.chunk, int(h)))
    p.carry_restored = lambda store, slot, part, h, layers, rows=None: seen.append(("carry", p.kv, p.chunk, int(h)))
    for u, (h, total) in enumerate([(5120, 5800), (5120, 12000)]):
        assert be.begin(u, f"h{u}", h, total, False) == h
        want = LANE if total - h <= 1024 else CH
        assert be.req[u].size == want
        be.seed_history(u, toks(u, total), h)
        be.carry_restored(u, "A", h, [0, 1])
        kv = p._lane["kv"] if want == LANE else p.kv
        assert seen[-2:] == [("seed", kv, want, h), ("carry", kv, want, h)], seen[-2:]
        be.drop(u)


# ---- the lane's APC hits traced (PONE_P_TRACE_LANE_RESUME; coordinator 12-04, perf-trace's key list)
def _hooks(p):
    """PInProc's resume hooks on the lane fake: each records the size P is at (as_size) when called"""
    p.hooks = []
    p.seed_history = lambda slot, tokens, h, *a: p.hooks.append(("seed", p.chunk, int(h)))
    p.carry_restored = lambda store, slot, part, h, layers, rows=None: p.hooks.append(
        (f"carry{part}", p.chunk, int(h), len(layers))
    )


def test_lane_hits_list_and_eager_left(env):
    env.setenv("DSV41_PONE_LANE", "1")
    env.setenv("PONE_TAIL_RESUME_B", "1")
    env.setenv("PONE_TAIL", "1")
    ft, m, p, st, tl, be = mk_lane()
    assert be._lane_hits() == []  # (Phase A: no resumes)
    env.setenv("PONE_WIRE_RESUME", "1")
    assert be._lane_hits() == []  # (flag off)
    env.setenv("PONE_P_TRACE_LANE_RESUME", "1")
    env.delenv("PONE_TAIL_RESUME_B")
    assert be._lane_hits() == []  # (no restored decoder carry: a zone at h is refused, no lane hit can run)
    env.setenv("PONE_TAIL_RESUME_B", "1")
    env.setenv("PONE_TAIL", "1")
    hits = be._lane_hits()
    assert hits == [(h, h + s) for h in (1024, 1536, 2048, 2560, 3072, 3584) for s in (700, 512)]
    assert {(h % 1024, h % 192) for h, _ in hits} == {(q, r) for q in (0, 512) for r in (0, 64, 128)}  # (the 6 classes)
    env.setenv("DSV41_PONE_LANE_MAX", "2048")
    assert len(be._lane_hits()) == 24
    env.delenv("DSV41_PONE_LANE_MAX")
    _hooks(p)
    be.begin(1, "a", 2048, 2748, False)  # (a lane hit: its chunks replay their resumed keys)
    assert be.req[1].size == LANE and be.req[1].eager_left == 0
    be.drop(1)
    be.begin(1, "b", 2048, 9000, False)  # (a 5120 hit: unchanged)
    assert be.req[1].size == CH and be.req[1].eager_left == int(os.environ.get("PONE_WIRE_RESUME_EAGER_CHUNKS", "2"))
    be.drop(1)
    env.delenv("PONE_P_TRACE_LANE_RESUME")
    be.begin(1, "c", 2048, 2748, False)  # (flag off: a lane hit runs eager as before)
    assert be.req[1].eager_left == 2
    be.drop(1)


def test_lane_hit_warm_runs_apc_style_hits(env):
    """the boot warm under the flag: each hit's prefix [0, h) cold (5120 above 1024, the lane at 1024), then a request begun AT h on the lane: the
    store bound at h with size 1024, Engram history + parts A / B restored at h at the lane size, its lane chunk [h, n) final; released
    """
    env.setenv("DSV41_PONE_LANE", "1")
    env.setenv("PONE_WIRE_RESUME", "1")
    env.setenv("PONE_P_TRACE_LANE_RESUME", "1")
    env.setenv("PONE_TAIL_RESUME_B", "1")
    env.setenv("PONE_TAIL", "1")
    ft, m, p, st, tl, be = mk_lane()
    _hooks(p)
    be.WARM_REQUESTS = ()
    be.LANE_REQUESTS = ()
    be.warm(0)
    calls = [(c["lo"], c["hi"], c["size"]) for c in p.runtime.calls]
    for h, n in be._lane_hits():
        pre = LANE if h <= 1024 else CH
        assert (0, h, pre) in calls and (h, n, LANE) in calls, (h, n)
        assert (
            ("seed", LANE, h) in p.hooks and ("carryA", LANE, h, 20) in p.hooks and ("carryB", LANE, h, 20) in p.hooks
        )
        assert ("size", 0, LANE) in st.log
    assert be.stats["lane_hits"]["requests"] == 12 and not be.req and be.free_slots == [0]
    # the hit chunks are zone chunks begun at h (carry_from = h, part B restored)
    hit_calls = [c for c in p.runtime.calls if c["lo"] > 0 and c["size"] == LANE]
    assert len(hit_calls) == 12 and all(c["last"] is None and c["keep"] for c in hit_calls)


def test_lane_hit_captures_in_the_capture_pass(env):
    env.setenv("DSV41_PONE_LANE", "1")
    env.setenv("PONE_WIRE_RESUME", "1")
    env.setenv("PONE_P_TRACE_LANE_RESUME", "1")
    env.setenv("PONE_TAIL_RESUME_B", "1")
    env.setenv("PONE_TAIL", "1")
    ft, m, p, st, tl, be = mk_lane()
    _hooks(p)
    rt = p.runtime
    rt.ptraces, rt.ptrace_capture, rt.ptrace_why = FakeTraceSet(), False, {}
    seen = []
    orig = rt.prefill_chunk

    def chunk(*a, **k):
        seen.append((k["actual_start"], k["actual_end"], rt.cur, rt.ptrace_capture))
        return orig(*a, **k)

    rt.prefill_chunk = chunk
    be.TRACE_REQUEST = 5120 + 2560
    be.capture_traces(7)
    hits = [(lo, hi) for lo, hi, size, cap in seen if lo > 0 and size == LANE]
    assert hits == [(h, n) for h, n in be._lane_hits()] and all(cap for *_, cap in seen)
    assert rt.ptraces.frozen and "trace_mib_bank" in be.stats
