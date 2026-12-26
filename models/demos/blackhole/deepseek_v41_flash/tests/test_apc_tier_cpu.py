# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests (no device) of the model side of the tiered prefix cache (lane T5 of release 0.30.1; tiercache/DESIGN.md): ``BlockIndex`` pins, victim pickers, write-through queue, tier walk of
``plan_hit``, ``PagedApc.tier_restore`` / ``tier_prewarm`` / ``reset_tiers`` on a fake device (dict memory per mesh row) with a real ``TierStore``.

The fake device holds bytes: a block "computed" by P leaves ``pat(kind, digest)`` in its 4 pool pages, its key slot and its halo slots, every eviction poisons what it frees, so a restored block is
checked byte for byte against what a device hit holds (the bytes of a prefix are a function of its digest here, as its state is of its tokens on the device).

Run:  PYTHONPATH=<tree> python_env/bin/python -m pytest tests/test_apc_tier_cpu.py -q -p no:cacheprovider --confcutdir=<tests dir>
"""

import hashlib
import os
import random
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP
from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged_model as APM
from models.demos.blackhole.deepseek_v41_flash.tt import tier_store as T
from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageAllocator

C = 512
ROWS, U = 2, 2
PB, KB, HB = 64, 32, 128  # fake bytes: a pool page, the key slot (all owners), a halo record
BLOCK_B = 4 * PB + KB


def pat(kind, digest, n):
    seed = hashlib.sha256(f"{kind}/{digest}".encode()).digest()
    return (seed * (n // 32 + 1))[:n]


def toks(seed, n):
    return torch.from_numpy(np.random.default_rng(seed).integers(1, 100000, size=n, dtype=np.int64))


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# a fake device
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
class Dev:
    """the bytes of every mesh row: pool pages, key slots, halo slots; unwritten / freed = poison"""

    def __init__(self):
        self.pages, self.keys, self.halos = {}, {}, {}

    def poison_block(self, row, blk):
        for p in blk.pages:
            self.pages[(row, p)] = b"\xff" * PB
        self.keys[(row, blk.key_slot)] = b"\xff" * KB
        for k, s in (("a", blk.halo_a), ("b", blk.halo_b)):
            if s >= 0:
                self.halos[(row, k, s)] = b"\xff" * HB

    def compute(self, row, blk, pages=True, halos=True):
        """what P and the saves leave for a published block"""
        if pages:
            for j, p in enumerate(blk.pages):
                self.pages[(row, p)] = pat(f"p{j}", blk.key, PB)
            self.keys[(row, blk.key_slot)] = pat("k", blk.key, KB)
        if halos:
            for k, s in (("a", blk.halo_a), ("b", blk.halo_b)):
                if s >= 0:
                    self.halos[(row, k, s)] = pat(k, blk.key, HB)


class DevIO(AP.LocatedIO, T.DeviceTierIO):
    def __init__(self, dev, idx=None):
        self.dev, self.idx = dev, idx
        self.calls = []
        self.fail = (
            set()
        )  # ("write_block", digest) / ("read_halo", digest) / ("write_halo", digest) / ("read_block", digest)
        self.on = {}  # op name -> callable(digest) run before the op
        self.no_halo_reads = False
        self.pend = {"sets": 0, "halo": 0}
        self.hold = threading.Event()  # a split read lands once this is set
        self.hold.set()
        self.fail_async = False

    def _pre(self, op, digest):
        self.calls.append((op, digest))
        if op in self.on:
            self.on[op](digest)
        return (op, digest) in self.fail

    def _owned(self, l, halo=None):
        """a write may only land in slots the index has handed out"""
        if self.idx is None:
            return
        r = self.idx._rows[l.row]
        for p in l.pages:
            assert p not in r.free_pages, f"write into the free page {p}"
        if l.key_slot >= 0:
            assert l.key_slot not in r.free_key, f"write into the free key slot {l.key_slot}"
        if halo == "a":
            assert l.halo_a >= 0 and l.halo_a not in r.free_a
        if halo == "b":
            assert l.halo_b >= 0 and l.halo_b not in r.free_b

    def read_block(self, digest, dst):
        if self._pre("read_block", digest):
            return False
        l = self.loc(digest)
        dst[:] = b"".join(self.dev.pages[(l.row, p)] for p in l.pages) + self.dev.keys[(l.row, l.key_slot)]
        return True

    def read_halo(self, kind, digest, dst):
        if self._pre("read_halo", digest) or self.no_halo_reads:
            return False
        l = self.loc(digest)
        dst[:] = self.dev.halos[(l.row, kind, l.halo_a if kind == "a" else l.halo_b)]
        return True

    # -- split reads (the PoneTierIO.read_set_async contract): the bytes are taken at ENQUEUE time (the gather runs in queue order), the landing is gated by ``hold``
    nb_async = 8

    def async_blocks(self):
        return self.nb_async

    def async_free(self, kind="sets"):
        return self.pend[kind] == 0

    def _ar(self, kind, payload, n):
        self.pend[kind] += 1
        return FakeAsync(self, kind, payload, n)

    def read_set_async(self, locs, halo=None):
        locs = list(locs)
        assert 0 < len(locs) <= self.nb_async and len({l.row for l in locs}) == 1
        assert self.pend["sets"] == 0, "split read while another one owns the staging"
        self.calls.append(("read_set_async", len(locs)))
        if self.fail_async:
            raise RuntimeError("enqueue failed")
        pay = [
            np.frombuffer(
                b"".join(self.dev.pages[(l.row, p)] for p in l.pages) + self.dev.keys[(l.row, l.key_slot)],
                dtype=np.uint8,
            ).copy()
            for l in locs
        ]
        ar = self._ar("sets", pay, len(locs))
        if halo is not None:
            kind, hl = halo
            slot = hl.halo_a if kind == "a" else hl.halo_b
            assert slot >= 0 and self.pend["halo"] == 0
            self.calls.append(("folded_halo", kind))
            ar.kinds = ("sets", "halo")
            self.pend["halo"] += 1
            ar.hpay = np.frombuffer(self.dev.halos[(hl.row, kind, slot)], dtype=np.uint8).copy()
        return ar

    def read_halo_async(self, kind, digest, loc=None):
        l = loc or self.loc(digest)
        slot = l.halo_a if kind == "a" else l.halo_b
        if slot < 0:
            return None
        assert self.pend["halo"] == 0
        self.calls.append(("read_halo_async", digest))
        ar = self._ar("halo", None, 1)
        ar.hpay = np.frombuffer(self.dev.halos[(l.row, kind, slot)], dtype=np.uint8).copy()
        return ar

    def write_block(self, digest, src, meta):
        if self._pre("write_block", digest):
            return False
        l = self.loc(digest)
        self._owned(l)
        src = bytes(src)
        for j, p in enumerate(l.pages):
            self.dev.pages[(l.row, p)] = src[j * PB : (j + 1) * PB]
        self.dev.keys[(l.row, l.key_slot)] = src[4 * PB : 4 * PB + KB]
        return True

    def write_halo(self, kind, digest, src, meta):
        if self._pre("write_halo", digest):
            return False
        l = self.loc(digest)
        self._owned(l, kind)
        self.dev.halos[(l.row, kind, l.halo_a if kind == "a" else l.halo_b)] = bytes(src)
        return True


class FakeAsync:
    def __init__(self, io, kind, payload, n):
        self.io, self.kinds, self.payload, self.n, self.landed, self.hpay = io, (kind,), payload, n, False, None

    def wait(self, timeout=None):
        if not self.landed:
            if not self.io.hold.wait(timeout if timeout else 10.0):
                return False
            self.landed = True
            for k in self.kinds:
                self.io.pend[k] -= 1
        return True

    def abort(self, why=None):
        self.wait(10.0)

    def blocks(self):
        return self.payload

    def halo(self):
        return self.hpay


class FakePool:
    def __init__(self, rows, users, num_pages):
        self.rows, self.T, self.B, self.num_pages, self.max_pages = rows, users, rows * users, num_pages, 8200
        self.allocs = [PageAllocator(num_pages, 128, self.max_pages) for _ in range(rows)]

    def user_key(self, b):
        return b // self.T, b

    def admit(self, b, tokens, reserve_tokens=0):
        r, k = self.user_key(b)
        return self.allocs[r].admit(k, tokens, reserve_tokens)

    def grow(self, b, tokens, reserve_tokens=0):
        r, k = self.user_key(b)
        return self.allocs[r].grow(k, tokens, reserve_tokens)

    def release(self, b):
        r, k = self.user_key(b)
        self.allocs[r].release(k)

    def sync_page_table(self):
        pass


class FakeModel:
    rows, U, Up, host_rows = ROWS, U, U, None

    def __init__(self, pages):
        self.num_pages = pages + APM.IDLE_PAGES * U
        self.pool = FakePool(ROWS, U, self.num_pages)


class Rec:
    def __init__(self):
        self.store = {"A": 1, "B": 1}

    def __getattr__(self, name):
        return lambda *a: None


def tcfg(tmp_path=None, **kw):
    d = dict(
        enabled=True, block_payload_bytes=BLOCK_B, halo_payload_bytes=HB, host_block_slots=400, host_halo_slots=200, host_retention_h=1.0, ssd_retention_h=2.0, ssd_delay_s=0.0,
        ssd_min_free_gib=0.0, ssd_gib=0.5, fingerprint="fp-t5", io_threads=2, tick_s=0.05, expire_every_s=0.0, pin_cap=64,
    )  # fmt: skip
    if tmp_path is not None:
        d["ssd_path"] = str(tmp_path / "ssd")
    d.update(kw)
    return T.TierConfig(**d)


class World:
    """a PagedApc on a fake model, its index with a real TierStore attached, the fake device and the driver of a request (what ``_prefill_interleaved_one`` does)"""

    def __init__(
        self, monkeypatch, tmp_path=None, pages=240, tier=True, halo_a=16, halo_b=8, keys=64, tier_cfg=None, **attach
    ):
        monkeypatch.setenv("DSV41_PF_SINGLE", "1")
        monkeypatch.setenv("DSV41_PF_REPLAY", "2560")
        monkeypatch.setenv("DSV41_PF_PAGED", "read")
        monkeypatch.setenv("DSV41_PF_UMASK", "1")
        monkeypatch.setenv("DSV41_APC_PAGED_HALO_A", str(halo_a))
        monkeypatch.setenv("DSV41_APC_PAGED_HALO_B", str(halo_b))
        monkeypatch.setenv("DSV41_APC_PAGED_KEYBLOCKS", str(keys))
        self.log_lines = []
        self.model = FakeModel(pages)
        self.pa = APM.PagedApc(self.model, C, log=self.log_lines.append)
        self.pa.model = self.model
        self.pa.ks, self.pa.hs = Rec(), Rec()
        self.pa.owners = lambda: ({}, {})
        self.pa.halos = lambda: {}
        self.pa.install()
        self.idx = self.pa.idx
        self.dev = Dev()
        self.io = DevIO(self.dev, self.idx)
        self.tmp_path = tmp_path
        self.tier = None
        self.published = []
        self.computing = False
        self._hook()
        if tier:
            self.attach(tier_cfg or tcfg(), **attach)

    def attach(self, cfg, clock=None, **attach):
        kw = dict(mem_available=1 << 40)
        if clock is not None:
            kw["clock"] = clock
        self.tier = T.make_tier(cfg, **kw)
        assert self.tier is not None, "tier did not build"
        self.pa.attach_tier(self.tier, self.io)
        if attach:  # knobs of BlockIndex.attach_tier
            self.idx.attach_tier(self.tier, self.io, **attach)
        return self.tier

    def _hook(self):
        idx, dev = self.idx, self.dev
        orig_fc, orig_ev = idx.finish_chunk, idx._evict_block

        def fc(cp):
            ok = orig_fc(cp)
            if ok and self.computing:
                self.published.append(cp)
            return ok

        def ev(ri, blk, why="lru"):
            dev.poison_block(ri, blk)
            return orig_ev(ri, blk, why)

        idx.finish_chunk, idx._evict_block = fc, ev

    # -- requests
    def prefill(self, user, rid, t, st=0, e=None, flush=True, release=True):
        """prepare_hits (hit binding / tier restore), pages, commits (P 'computes': the fake device gets the bytes), then the write-through flush and the release"""
        pa, idx = self.pa, self.idx
        e = e or t.numel()
        items, hits = pa.prepare_hits([(user, t, st, e)], {user: rid}, {user: e}, rep=True)
        (b, _, st, _) = items[0]
        if st > 0 and not hits and pa.rid.get(b) != rid:
            st = 0
        if st == 0:
            pa.model.pool.release(b)
            pa.bind_new(b, rid, e)
            pa.model.pool.admit(b, e + 1)
        else:
            pa.model.pool.grow(b, e + 1)
        if hits:
            self.check_hit(hits[b], t)
            pa.restore(hits)
        for s_end in range(st // C * C + C, e // C * C + 1, C):
            self.published.clear()
            self.computing = True
            pa.commit([(b, t, s_end, e)])
            self.computing = False
            for cp in self.published:
                blk = cp._blk
                self.dev.compute(blk.row, blk, pages=not cp.dup, halos=False)
                for k, s, mine in (("a", blk.halo_a, cp.halo_a), ("b", blk.halo_b, cp.halo_b)):
                    if s >= 0 and s == mine:
                        self.dev.halos[(blk.row, k, s)] = pat(k, blk.key, HB)
        if flush and self.tier is not None:
            self.idx.tier_flush()  # (everything queued: the model's per-call batch is DSV41_TIER_FLUSH_BLOCKS)
        if release:
            pa.drop_user(b)
            pa.model.pool.release(b)
        return st, hits

    def plan(self, rid, t, **kw):
        return self.idx.plan_hit(rid, t.numpy(), t.numel(), **kw)

    def check_hit(self, plan, t):
        """the bytes the request will read at its hit are what a device hit holds: the pages, the key slots and the tip's halo records of every block of the hit"""
        n = plan.hit_tokens // C
        ds = AP.chain_digests(t.numpy(), top=plan.hit_tokens)
        row = plan.row
        for i, d in enumerate(ds):
            for j in range(4):
                assert self.dev.pages[(row, plan.page_ids[4 * i + j])] == pat(f"p{j}", d, PB), f"block {i} page {j}"
            assert self.dev.keys[(row, plan.key_slots[i])] == pat("k", d, KB), f"block {i} key"
        assert plan.halo_a >= 0 and self.dev.halos[(row, "a", plan.halo_a)] == pat("a", ds[n - 1], HB), "tip halo A"
        if plan.halo_b >= 0:
            assert self.dev.halos[(row, "b", plan.halo_b)] == pat("b", ds[n - 1], HB), "tip halo B"

    def drop_device(self):
        """the device index and bytes gone (as after a device eviction of everything); the tier keeps its entries"""
        self.idx.reset(tiers=False)
        self.dev.pages.clear()
        self.dev.keys.clear()
        self.dev.halos.clear()

    def evict_row(self, ri, keep=0):
        """evict the leaves of row ri until only ``keep`` blocks are left (deepest first by construction)"""
        row = self.idx._rows[ri]
        while len(row.blocks) > keep:
            if not self.idx._evict_lru_block(ri):
                break

    def digests(self, t, top=None):
        return AP.chain_digests(t.numpy(), top=top or t.numel())

    def close(self):
        if self.tier is not None:
            self.tier.close()


@pytest.fixture
def mk(monkeypatch, tmp_path):
    made = []

    def f(**kw):
        w = World(monkeypatch, tmp_path, **kw)
        made.append(w)
        return w

    yield f
    for w in made:
        w.close()


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# write-through: commit -> queue -> tier
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_write_through_puts_blocks_and_halos_in_the_tier(mk):
    w = mk()
    t = toks(1, 4100)
    w.prefill(0, "A", t, flush=False)
    assert w.idx.tier_pending() == 8  # 8 blocks committed (4096 // 512), queued
    assert w.tier.stats()["entries"] == 0
    assert w.pa.tier_flush() == 8
    ds = w.digests(t, 4096)
    assert all(w.tier.has("k", d) for d in ds)
    assert all(w.tier.has("a", d) for d in ds)  # halo A at every block of a short prompt
    assert w.tier.has("b", ds[-1]) and not w.tier.has("b", ds[0])  # halo B only inside the zone
    assert w.idx.tier_pending() == 0 and w.idx.stats()["tier_demoted"] == 8
    w.idx.check()
    # the stored bytes are the device's
    ls = w.tier.acquire([("k", ds[3])])
    try:
        assert bytes(ls[0].view) == b"".join(pat(f"p{j}", ds[3], PB) for j in range(4)) + pat("k", ds[3], KB)
    finally:
        ls[0].release()


def test_flush_budget_and_requeue_keep_order(mk):
    w = mk()
    t = toks(2, 3100)
    w.prefill(0, "A", t, flush=False)
    n0 = w.idx.tier_pending()
    assert n0 == 6
    assert w.pa.tier_flush(max_blocks=2) == 2
    assert w.idx.tier_pending() == n0 - 2
    assert w.idx.tier_flush(budget_s=0.0) == 1  # at least one block per call, the rest stays queued
    assert w.idx.tier_pending() == n0 - 3
    w.idx.check()
    assert w.pa.tier_flush() == n0 - 3
    ds = w.digests(t)
    assert [w.tier.has("k", d) for d in ds] == [True] * 6


def test_tier_tick_is_bounded_paced_and_idle_lifts_the_limit(mk, monkeypatch):
    """the call site of the write-through (end of a decode step): at most DSV41_TIER_FLUSH_BLOCKS a call, paced by the duty, never raises, idle takes the big batch"""
    monkeypatch.setenv("DSV41_TIER_FLUSH_BLOCKS", "4")
    monkeypatch.setenv("DSV41_TIER_FLUSH_IDLE_BLOCKS", "64")
    monkeypatch.setenv("DSV41_TIER_FLUSH_DUTY", "0.5")
    w = mk()
    assert w.pa.tier_tick() == 0  # nothing queued: free
    t = toks(21, 6200)
    w.prefill(0, "A", t, flush=False)
    n0 = w.idx.tier_pending()
    assert n0 == 12
    assert w.pa.tier_tick(now=100.0) == 4  # the batch, not more
    assert w.idx.tier_pending() == n0 - 4
    nxt = w.pa._tick_next
    assert nxt > 100.0  # paced: the next call waits for stall / duty
    assert w.pa.tier_tick(now=100.0) == 0  # too early
    assert w.pa.tier_tick(now=nxt + 1e-6) == 4
    assert w.pa.tier_tick(now=100.0, idle=True) == n0 - 8  # idle: no pacing, the idle batch
    assert w.idx.tier_pending() == 0 and w.pa.tier_tick(idle=True) == 0
    ts = w.pa.tstats
    assert ts["ticks"] == 3 and ts["tick_idle"] == 1 and ts["tick_blocks"] == 12 and ts["tick_errors"] == 0
    assert "flush ticks 3 (idle 1) 12 blocks" in w.pa.tier_line()
    assert any(
        "APC tier flush: drained" in x for x in w.log_lines
    )  # (a decode-only stretch has no stats line: the drain is logged by the tick)
    ds = w.digests(t)
    assert [w.tier.has("k", d) for d in ds] == [True] * len(ds)
    w.idx.check()


def test_tier_tick_live_knobs_from_a_file(mk, monkeypatch, tmp_path):
    monkeypatch.setenv("DSV41_TIER_LIVE_DIR", str(tmp_path))
    monkeypatch.setenv("DSV41_TIER_FLUSH_DUTY", "1000")
    w = mk()
    w.prefill(0, "A", toks(23, 6200), flush=False)
    (tmp_path / "DSV41_TIER_FLUSH_BLOCKS").write_text("2\n")
    (tmp_path / "DSV41_TIER_FLUSH_BUDGET_MS").write_text("bad")  # (unreadable: the value in force stays)
    assert w.pa.tier_tick(now=10.0) == 2
    (tmp_path / "DSV41_TIER_FLUSH_BLOCKS").write_text("5")
    assert w.pa.tier_tick(now=11.0) == 2  # (the file is read every 5 s)
    assert w.pa.tier_tick(now=16.0) == 5


def test_tier_tick_swallows_a_failing_read_and_the_block_stays_a_miss(mk, monkeypatch):
    w = mk()
    t = toks(22, 3100)
    w.prefill(0, "A", t, flush=False)

    def boom(*a, **k):
        raise RuntimeError("device read failed")

    monkeypatch.setattr(w.idx, "tier_flush", boom)
    assert w.pa.tier_tick(now=1.0) == 0
    assert w.pa.tstats["tick_errors"] == 1 and w.pa.tstats["ticks"] == 1


def test_tier_tick_is_a_noop_without_a_tier(mk):
    w = mk(tier=False)
    assert w.pa.tier_tick() == 0 and w.pa.tier_tick(idle=True) == 0


def test_a_block_the_tier_holds_is_not_queued_again_and_a_late_halo_is_picked_up(mk):
    w = mk()
    t = toks(3, 2600)
    w.prefill(0, "A", t)
    q0 = w.idx.stats()["tier_queued"]
    t2 = torch.cat([t[:2560], toks(4, 700)])
    plan = w.plan("B", t2)
    w.idx.cancel("B")
    w.prefill(plan.user, "B", t2, st=plan.hit_tokens)  # hits the 5 blocks, commits nothing of them again
    assert w.idx.stats()["tier_queued"] - q0 <= 1  # (at most its own new tip block)
    w.idx.check()


def test_flush_survives_a_failing_device_read_and_a_missing_halo(mk):
    w = mk()
    t = toks(5, 2100)
    ds = w.digests(t)
    w.io.fail.add(("read_block", ds[1]))
    w.prefill(0, "A", t)
    assert not w.tier.has("k", ds[1]) and w.tier.has("k", ds[0]) and w.tier.has("k", ds[2])
    assert w.idx.stats()["tier_demote_fail"] >= 1
    assert not w.idx.tier_pending() and w.idx.check()  # nothing left claimed: the failed block is evictable again
    assert all(b.tpin == 0 for b in w.idx._rows[0].blocks.values())


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# victim pickers: leaf first, pinned never, the tier's persisted preference, forced wait
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_leaf_first_and_persisted_preferred(mk):
    """B (older) is not in the tier, A (younger) is: the tier's picker offers the leaves only (a parent never before its child) and takes the persisted leaf first, the older unpersisted one last"""
    w = mk()
    a, b = toks(6, 1100), toks(7, 1100)  # two chains of 2 blocks each on row 0
    w.prefill(0, "B", b)
    w.prefill(0, "A", a)
    da, db = w.digests(a), w.digests(b)
    for d in reversed(db):  # B never reached the tier (a failed read-back / admission refusal)
        w.tier._drop(w.tier._index[("k", d)])
    assert w.tier.persisted(da[1]) and not w.tier.persisted(db[1])
    order = []
    orig = w.idx._evict_block
    w.idx._evict_block = lambda ri, blk, why="lru": (order.append(blk.key), orig(ri, blk, why))[1]
    for _ in range(4):
        assert w.idx._evict_lru_block(0)
    assert order == [da[1], da[0], db[1], db[0]]
    assert not w.idx._evict_lru_block(0)
    assert w.idx.stats()["tier_evict_unpersisted"] == 2
    w.idx.check()


def test_chain_is_evicted_deepest_first(mk):
    w = mk()
    t = toks(8, 2600)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    order = []
    orig = w.idx._evict_block
    w.idx._evict_block = lambda ri, blk, why="lru": (order.append(blk.key), orig(ri, blk, why))[1]
    while w.idx._evict_lru_block(0):
        pass
    assert order == ds[::-1]
    w.idx.check()


def test_pinned_blocks_are_never_victims_and_the_cap_refuses(mk):
    w = mk(pin_frac=0.05)  # 5 % of 240 pages / 4 = 3 blocks a row
    assert w.idx.pin_cap_blocks == 3
    t = toks(9, 2100)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    out = w.idx.pin(ds[:3], ttl_s=None)
    assert out["rows"] == {0: 3} and out["refused"] == [] and out["tier"] == 3
    out = w.idx.pin(ds, ttl_s=None)  # one more would be the 4th pin
    assert out["refused"] == [0] and w.idx.stats()["tier_pin_refused"] == 1
    n = 0
    while w.idx._evict_lru_block(0):
        n += 1
    row = w.idx._rows[0]
    assert set(row.blocks) == set(ds[:3]) and n == 1  # the unpinned leaf went; the pinned chain stays
    assert not w.idx._evict_lru_block(0)  # nothing evictable: pinned blocks are never taken
    w.idx.check()


def test_pin_expires_on_the_index_clock(mk):
    w = mk(pin_frac=0.5)
    now = [100.0]
    w.idx.clock = lambda: now[0]
    t = toks(10, 1100)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    w.idx.pin(ds, ttl_s=60)
    assert not w.idx._evict_lru_block(0)
    assert w.idx.pinned_blocks() == [2, 0]
    now[0] += 61
    assert w.idx.pinned_blocks() == [0, 0]  # expired pins are pruned lazily and stop counting against the cap
    assert w.idx._evict_lru_block(0)


def test_pin_survives_eviction_pressure_and_comes_from_the_tier_when_lost(mk):
    """a pinned 15K prefix (30 blocks) stays on the device while other prompts push the row; the unpinned ones are demoted and still restorable"""
    w = mk(pages=400, keys=128, pin_frac=0.5)
    sysp = toks(11, 15 * 1024 + 80)
    w.prefill(0, "SYS", sysp)
    sd = w.digests(sysp)
    assert len(sd) == 30
    assert w.idx.pin(sd, ttl_s=3600)["rows"] == {0: 30}
    others = []
    for k in range(6):  # 6 x 40 blocks of other prompts through row 0: far past its 100 blocks
        o = toks(100 + k, 20 * 1024 + 50)
        others.append(o)
        w.prefill(0, f"O{k}", o)
        w.idx.check()
    row = w.idx._rows[0]
    assert all(d in row.blocks for d in sd), "a pinned block was evicted"
    assert w.idx.stats()["ev_block"] > 100
    # an unpinned early prompt is gone from the device but alive in the tier: a tier hit restores it
    assert w.digests(others[0])[0] not in row.blocks and w.tier.has("k", w.digests(others[0])[-1])
    o0 = torch.cat([others[0], toks(200, 300)])
    plan = w.plan("Q", o0)
    assert plan.tier and plan.hit_tokens == 40 * C
    w.idx.cancel("Q")
    w.idx.check()


def test_pin_hint_pins_the_hit_path_and_the_blocks_a_request_commits(mk):
    """plugin contract: the hint is SECONDS (``tt_pin``); the prefix pinned is the block-aligned prompt up to ``pin_max_tokens``, taken at the bind"""
    w = mk(pages=400, pin_frac=0.5, pin_max_tokens=2560)
    t = toks(12, 6200)
    ds = w.digests(t)
    row = w.idx._rows[0]
    assert (
        w.plan("A", t, pin=3000).hit_tokens == 0
    )  # (a cold request: the hint waits for its bind; prefill() binds it and commits)
    w.prefill(0, "A", t)
    pinned = [d for d in ds if row.blocks[d].pin > w.idx.clock()]
    assert pinned == ds[:5]  # 2560 tokens: 5 blocks, pinned as they published
    assert w.tier.pinned_blocks() == 5  # ... and in the tier (the pin follows the write-through)
    now = w.idx.clock()
    assert all(2990 < row.blocks[d].pin - now <= 3000 for d in ds[:5])  # (3000 seconds from the commit)
    plan = w.plan("B", t, pin=(4096, 600))  # a hit with a hint pins (refreshes) its path at the bind
    assert plan.hit_tokens > 0
    assert [d for d in ds if row.blocks[d].pin > w.idx.clock()] == ds[:5]  # (nothing yet: the plan alone pins nothing)
    w.idx.bind("B", plan.hit_tokens)
    assert [d for d in ds if row.blocks[d].pin > w.idx.clock()] == ds[:8] and w.tier.pinned_blocks() == 8
    w.idx.release("B")
    # a cold hinted request: the blocks it commits up to the hint are pinned as they publish
    t2 = toks(13, 4200)
    w.idx.plan_hit("C", t2.numpy(), t2.numel(), pin=(1536, 600))
    w.idx.bind("C", 0, user=0, prompt_len=t2.numel())
    w.idx.page_table("C", t2.numel())
    for s in range(0, 8 * C, C):
        cp = w.idx.begin_chunk("C", s, s + C, t2.numpy(), t2.numel())
        if cp is not None:
            w.idx.finish_chunk(cp)
    d2 = w.digests(t2)
    pin2 = [d for d in d2 if d in row.blocks and row.blocks[d].pin > w.idx.clock()]
    assert pin2 == d2[:3]
    w.idx.release("C")
    w.idx.check()


def test_a_block_waiting_for_its_readback_is_taken_only_when_nothing_else_is_left(mk):
    w = mk()
    t = toks(14, 1600)
    w.prefill(0, "A", t, flush=False)  # 3 blocks queued, none read yet
    ds = w.digests(t)
    row = w.idx._rows[0]
    assert all(row.blocks[d].tpin == 1 for d in ds)
    assert w.idx._evict_lru_block(0)  # forced: the only candidates are waiting ones (the leaf)
    assert w.idx.stats()["tier_forced"] == 1 and ds[2] not in row.blocks and w.idx.tier_pending() == 2
    items = w.idx.tier_take(1)  # the first block is being read now
    assert items[0].digest == ds[0] and row.blocks[ds[0]].tpin == 2
    assert w.idx._evict_lru_block(0) and ds[1] not in row.blocks  # (the waiting leaf is forced too)
    assert not w.idx._evict_lru_block(0) and ds[0] in row.blocks  # a block being read is never evicted
    assert w.idx.stats()["tier_forced"] == 2
    w.idx.tier_done(items)
    assert w.idx._evict_lru_block(0) and ds[0] not in row.blocks
    w.idx.check()


def test_tier_disabled_mid_run_leaves_the_device_cache_working(mk):
    w = mk()
    t = toks(15, 1600)
    w.prefill(0, "A", t)
    w.tier._disable("test")
    assert w.idx._evict_lru_block(0)  # the plain picker
    assert w.pa.tier_flush() == 0
    t2 = torch.cat([t, toks(16, 700)])
    plan = w.plan("B", t2)
    assert not plan.tier
    w.idx.check()


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# tier hits: local 0, partial, round trip, halo loss
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_tier_hit_with_nothing_on_the_device_is_bit_exact(mk):
    w = mk()
    t = toks(20, 5200)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    w.drop_device()
    assert not w.idx._rows[0].blocks and not w.idx._rows[1].blocks
    t2 = torch.cat([t, toks(21, 900)])
    plan = w.plan("B", t2)
    assert plan.tier and plan.hit_tokens == 5120 and plan.block_ids == () and len(plan.page_ids) == 40
    st, hits = w.prefill(plan.user, "B", t2, st=plan.hit_tokens, flush=False)  # check_hit compares every restored byte
    assert st == 5120 and plan.user in hits and not hits[plan.user].tier
    s = w.idx.stats()
    assert s["tier_plans"] == 1 and s["tier_done"] == 1 and s["tier_restored_tokens"] == 5120 and s["tier_partial"] == 0
    assert w.pa.tstats["hits"] == 1 and w.pa.tstats["tokens"] == 5120 and w.pa.tstats["host"] == 1
    assert w.pa.tstats["bytes"] == 10 * BLOCK_B + 2 * HB or w.pa.tstats["bytes"] == 10 * BLOCK_B + HB
    # the restored blocks are ordinary device blocks now: the next request hits them locally
    plan3 = w.plan("C", torch.cat([t, toks(22, 600)]))
    assert not plan3.tier and plan3.hit_tokens == 5120
    w.idx.cancel("C")
    w.idx.check()
    assert "APC tier: hit 5120 of 5120 planned tokens" in "\n".join(w.log_lines)


def test_partial_restore_fetches_only_the_blocks_beyond_the_device_part(mk):
    w = mk()
    t = toks(23, 4700)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    w.evict_row(0, keep=4)  # blocks 1-4 stay on row 0, 5-9 are gone (tier only); row 1 empty
    assert set(w.idx._rows[0].blocks) == set(ds[:4])
    w.io.calls.clear()
    t2 = torch.cat([t, toks(24, 800)])
    plan = w.plan("B", t2)
    assert plan.tier and plan.hit_tokens == 9 * C and plan.row == 0
    assert plan.block_ids == tuple(w.idx._rows[0].blocks[d].id for d in ds[:4])  # the device part is shared and held
    src = w.idx.tier_source("B")
    assert src.s_b == 4 and src.plan.fetch[:5] == [("k", d) for d in ds[4:9]]
    w.prefill(plan.user, "B", t2, st=plan.hit_tokens, flush=False)
    wrote = [d for op, d in w.io.calls if op == "write_block"]
    assert wrote == ds[4:9]  # exactly the blocks beyond the device's four
    assert not any(op == "write_block" and d in ds[:4] for op, d in w.io.calls)
    assert w.idx.stats()["tier_restored_tokens"] == 5 * C
    w.idx.check()


def test_demote_then_restore_round_trip_bytes_equal_on_every_row(mk):
    w = mk()
    t = toks(25, 3600)
    w.prefill(0, "A", t)  # row 0
    ds = w.digests(t)
    before = {d: bytes(w.tier.acquire([("k", d)])[0].view) for d in ds}
    t2 = torch.cat([t, toks(26, 1000)])
    rows_seen = set()
    for rid, busy in (("B", ()), ("C", (0, 1))):  # the second request is steered to row 1 (row 0's users are busy)
        w.drop_device()
        for u in busy:
            w.idx._busy[u] = "x"
        plan = w.plan(rid, t2)
        assert plan.tier and plan.hit_tokens == 7 * C
        rows_seen.add(plan.row)
        st, hits = w.prefill(plan.user, rid, t2, st=plan.hit_tokens, flush=False)  # check_hit inside
        assert st == plan.hit_tokens
        for u in busy:
            del w.idx._busy[u]
        for i, d in enumerate(ds[:7]):  # byte compare with what the tier stored (= the original device bytes)
            blk = w.idx._rows[plan.row].blocks[d]
            got = b"".join(w.dev.pages[(plan.row, p)] for p in blk.pages) + w.dev.keys[(plan.row, blk.key_slot)]
            assert got == before[d]
    assert rows_seen == {0, 1}
    w.idx.check()


def test_tier_plan_equals_the_device_hit_rule(mk):
    """U6: the hit a tier plans is the one a device-resident index would (same ``_lookup_row`` rule: halo A at s, halo B inside the zone), for prompt lengths around the zone"""
    w = mk(pages=400, min_gain=0)
    ref = mk(pages=400, tier=False)
    t = toks(27, 7300)
    for x in (w, ref):
        x.prefill(0, "A", t)
    ref_hits, tier_hits = [], []
    w.drop_device()
    for extra in (130, 600, 1100, 2600, 3000, 3200, 3700):
        for n in (4096, 5120, 7000):
            q = torch.cat([t[:n], toks(1000 + extra, extra)])
            p_ref = ref.plan(f"r{extra}-{n}", q)
            p_t = w.plan(f"t{extra}-{n}", q)
            ref.idx.cancel(f"r{extra}-{n}")
            w.idx.cancel(f"t{extra}-{n}")
            ref_hits.append(p_ref.hit_tokens)
            tier_hits.append(p_t.hit_tokens)
    assert tier_hits == ref_hits and max(ref_hits) > 0 and len(set(ref_hits)) > 3
    w.idx.check()


def test_halo_loss_rescued_by_the_tier_record_and_without(mk):
    w = mk(min_gain=512)
    t = toks(28, 3600)
    w.prefill(0, "A", t)
    ds = w.digests(t)  # 7 blocks
    row = w.idx._rows[0]
    t2 = torch.cat([t, toks(29, 2600)])
    # (a) the device lost the halo records of the deepest blocks (eviction); the tier holds them: a halo-only rescue
    for d in ds[4:]:
        blk = row.blocks[d]
        w.dev.halos[(0, "a", blk.halo_a)] = b"\xff" * HB
        w.idx._drop_halo_a(0, blk)
    plan = w.plan("B", t2)
    assert plan.tier and plan.hit_tokens == 7 * C and plan.block_ids == tuple(row.blocks[d].id for d in ds)
    assert w.idx.tier_source("B").s_b == 7
    w.prefill(
        plan.user, "B", t2, st=plan.hit_tokens, flush=False
    )  # check_hit: the tip's halo bytes are the original ones
    s = w.idx.stats()
    assert s["tier_halo_rescue"] == 1 and s["tier_restored_tokens"] == 0 and s["halo_loss"] == 0
    # (b) the tier lacks the record too: the hit falls back to the deepest block with a valid halo and the loss is counted
    w2 = mk(min_gain=512)
    w2.io.no_halo_reads = True  # (no halo record reaches the tier)
    w2.prefill(0, "A", t)
    row2 = w2.idx._rows[0]
    for d in ds[4:]:
        w2.idx._drop_halo_a(0, row2.blocks[d])
    p2 = w2.plan("B", t2)
    assert p2.hit_tokens == 4 * C and not p2.tier
    s2 = w2.idx.stats()
    assert s2["halo_loss"] == 1 and s2["halo_loss_tokens"] == 3 * C
    w2.idx.check()


def test_halo_in_tier_only_for_part_of_the_chain_falls_back_to_the_deepest_valid_block(mk):
    w = mk()
    t = toks(30, 3300)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    w.drop_device()
    # the tier loses the halo records of blocks 5 and 6 (TTL / eviction of halo slots): the hit stops at block 4, the tier chain is deeper -> halo loss counted
    for d in ds[4:]:
        w.tier._drop(w.tier._index[("a", d)])
        if ("b", d) in w.tier._index:
            w.tier._drop(w.tier._index[("b", d)])
    t2 = torch.cat([t, toks(31, 2800)])
    plan = w.plan("B", t2)
    assert plan.tier and plan.hit_tokens == 4 * C
    assert w.idx.stats()["halo_loss"] == 1 and w.idx.stats()["halo_loss_tokens"] == 2 * C
    w.idx.cancel("B")


def test_a_tier_hit_must_beat_the_device_hit_by_the_min_gain(mk):
    w = mk(min_gain=2048)
    t = toks(32, 3100)
    w.prefill(0, "A", t)
    w.evict_row(0, keep=5)  # 2560 on the device with halos; the tier has 6 blocks: gain 512 < 2048
    t2 = torch.cat([t, toks(33, 600)])
    plan = w.plan("B", t2)
    assert not plan.tier and plan.hit_tokens == 5 * C
    w.idx.cancel("B")
    w.evict_row(0, keep=1)
    plan = w.plan("C", t2)
    assert plan.tier and plan.hit_tokens == 6 * C  # now the gain is 5 blocks
    w.idx.cancel("C")


def test_tier_is_consulted_only_with_a_free_user_and_images_never(mk):
    w = mk()
    t = toks(34, 2600)
    w.prefill(0, "A", t)
    w.drop_device()
    t2 = torch.cat([t, toks(35, 700)])
    # no free user on any row: no plan (a tier hit has no home row, it needs a user to restore into)
    for r in range(ROWS):
        for u in range(U):
            w.idx._busy[r * U + u] = f"x{r}{u}"
    assert w.plan("B", t2).hit_tokens == 0
    w.idx._busy.clear()
    # an image prompt (spans): never from the tier
    p = w.idx.plan_hit("I", t2.numpy(), t2.numel(), spans=[(100, 64)])
    assert p.hit_tokens == 0
    w.idx.cancel("I")
    assert w.plan("B2", t2).tier


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# failures: wipe races, restore errors
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_reset_tiers_between_plan_and_restore_drops_the_plan(mk):
    w = mk()
    t = toks(40, 3100)
    w.prefill(0, "A", t)
    w.drop_device()
    t2 = torch.cat([t, toks(41, 800)])
    plan = w.plan("B", t2)
    assert plan.tier
    n = w.idx.reset_tiers()  # scheduler thread: reset_prefix_cache
    assert n > 0 and w.tier.stats()["entries"] == 0
    assert w.idx.stats()["tier_plans_dropped"] == 1 and w.idx.reservation("B") is None
    st, hits = w.prefill(plan.user, "B", t2, st=plan.hit_tokens, flush=False)
    assert st == 0 and not hits  # lost reservation: recompute from 0, no stale tier byte used
    assert not any(op == "write_block" for op, _ in w.io.calls)
    w.idx.check()
    plan_c = w.plan("C", t2)
    assert (
        not plan_c.tier
    )  # (the tier is empty; B computed t2 on the device from 0 and published it: a plain device hit)
    w.idx.cancel("C")


def test_wipe_during_the_restore_stops_it_and_the_request_falls_back(mk):
    w = mk()
    t = toks(42, 4200)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    w.drop_device()
    t2 = torch.cat([t, toks(43, 700)])
    plan = w.plan("B", t2)
    assert plan.tier and plan.hit_tokens == 8 * C
    w.io.on["write_block"] = (
        lambda d: w.idx.reset_tiers() if d == ds[2] else None
    )  # a wipe lands while block 3 is being written
    items, hits = w.pa.prepare_hits(
        [(plan.user, t2, plan.hit_tokens, t2.numel())], {plan.user: "B"}, {plan.user: t2.numel()}, rep=True
    )
    # blocks 1-2 landed, the lease of block 3 turned invalid before its write: no halo anywhere below -> nothing usable -> from 0
    assert items[0][2] == 0 and not hits
    s = w.idx.stats()
    assert s["tier_failed"] >= 1 and w.pa.tstats["failed"] >= 1
    assert w.idx.reservation("B") is None and "B" not in w.idx._reqs
    w.pa.model.pool.release(plan.user)
    w.idx.check()


def test_restore_failure_is_a_miss_and_leaks_nothing(mk):
    w = mk()
    t = toks(44, 3200)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    w.drop_device()
    free = [(len(r.free_pages), len(r.free_key), len(r.free_a), len(r.free_b)) for r in w.idx._rows]
    t2 = torch.cat([t, toks(45, 700)])
    plan = w.plan("B", t2)
    assert plan.tier
    w.io.fail.add(("write_block", ds[0]))
    st, hits = w.prefill(plan.user, "B", t2, st=plan.hit_tokens, flush=False)
    assert st == 0 and not hits
    assert w.pa.tstats["failed"] == 1 and w.idx.stats()["tier_failed"] == 1
    assert "failed" in "\n".join(w.log_lines)
    # B was computed from 0 by this driver and released: every page / slot is back
    w.pa.drop_user(plan.user)
    w.idx.check()
    assert not w.idx._reqs and not w.idx._reserved and not w.idx._busy
    assert [(len(r.free_pages), len(r.free_key)) for r in w.idx._rows][1] == free[1][:2]


def test_partial_landing_keeps_what_landed_and_hits_the_deepest_valid_block(mk):
    w = mk()
    t = toks(46, 4300)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    w.evict_row(0, keep=2)
    t2 = torch.cat([t, toks(47, 900)])
    plan = w.plan("B", t2)
    assert plan.tier and plan.hit_tokens == 8 * C
    w.io.fail.add(("write_block", ds[5]))  # blocks 3-5 land, block 6 does not
    user = plan.user
    w.pa.model.pool.release(user)
    w.idx.bind("B", plan.hit_tokens, user=user, prompt_len=t2.numel())
    w.pa.model.pool.allocs[user // U].adopt(user, plan.page_ids)
    new = w.pa.tier_restore(user, "B", plan, t2.numel())
    # the landed blocks carry no halo record (only the tip does): the hit is the deepest block with a valid record, block 2 (the device's own halo)
    assert new is not None and not new.tier and new.hit_tokens == 2 * C and len(new.page_ids) == 8 and new.halo_a >= 0
    s = w.idx.stats()
    assert s["tier_partial"] == 1 and s["tier_failed"] == 0 and s["tier_done"] == 1
    row = w.idx._rows[plan.row]
    assert (
        all(d in row.blocks for d in ds[:5]) and ds[5] not in row.blocks
    )  # blocks 3-5 are published and valid for the next request
    for d in ds[2:5]:
        blk = row.blocks[d]
        assert w.dev.keys[(plan.row, blk.key_slot)] == pat("k", d, KB)
    assert all(b.refs == 0 for d, b in row.blocks.items() if d in ds[2:5])  # (released: not held by the shorter hit)
    w.idx.check()
    # the request now computes into its own fresh pages from block 3 on, never into the published ones
    pg = w.idx.page_table("B", t2.numel())
    assert pg[:8] == list(new.page_ids) and not set(pg[8:]) & {p for d in ds[2:5] for p in row.blocks[d].pages}
    w.idx.release("B")
    w.idx.check()
    assert w.plan("C", t2).hit_tokens >= 2 * C  # whatever the device holds is still usable
    w.idx.cancel("C")


def test_partial_landing_through_prepare_hits_recomputes_from_zero_but_keeps_the_landed_blocks(mk):
    w = mk()
    t = toks(146, 4300)
    w.prefill(0, "A", t)
    ds = w.digests(t)
    w.evict_row(0, keep=2)
    t2 = torch.cat([t, toks(147, 900)])
    plan = w.plan("B", t2)
    w.io.fail.add(("write_block", ds[5]))
    st, hits = w.prefill(plan.user, "B", t2, st=plan.hit_tokens, flush=False, release=False)
    assert st == 0 and not hits  # rel7's prepare_hits only takes the planned hit whole
    assert all(d in w.idx._rows[plan.row].blocks for d in ds[:5])
    w.pa.drop_user(plan.user)
    w.idx.check()


def test_a_tier_entry_that_expired_between_plan_and_restore_shortens_or_misses(mk):
    clock = [1000.0]
    w = World.__new__(World)  # (a tier on a controllable clock)
    w = mk(tier=False)
    w.attach(tcfg(host_retention_h=1.0), clock=lambda: clock[0])
    t = toks(48, 3100)
    w.prefill(0, "A", t)
    w.drop_device()
    t2 = torch.cat([t, toks(49, 800)])
    plan = w.plan("B", t2)
    assert plan.tier
    clock[0] += 7200  # the hour passed
    w.tier.tick(clock[0])
    st, hits = w.prefill(plan.user, "B", t2, st=plan.hit_tokens, flush=False)
    assert st == 0 and not hits
    w.idx.check()


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# SSD, restart, boot pre-warm
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_ssd_source_hit_after_a_restart_is_bit_exact(monkeypatch, tmp_path):
    w = World(monkeypatch, tmp_path, tier_cfg=tcfg(tmp_path))
    t = toks(50, 4200)
    w.prefill(0, "A", t)
    assert w.tier.flush_ssd(10.0)
    w.close()
    w2 = World(
        monkeypatch, tmp_path, tier_cfg=tcfg(tmp_path)
    )  # a new server: nothing on the device, nothing in host DRAM
    assert w2.tier.scan() > 0
    t2 = torch.cat([t, toks(51, 900)])
    plan = w2.plan("B", t2)
    assert plan.tier and plan.hit_tokens == 8 * C
    assert w2.idx.tier_source("B").source == "ssd"
    st, hits = w2.prefill(plan.user, "B", t2, st=plan.hit_tokens, flush=False)
    assert st == 8 * C and w2.pa.tstats["ssd"] == 1
    w2.idx.check()
    w2.close()


def test_live_host_retention_knob_moves_a_hit_to_the_ssd_source_with_nothing_queued(monkeypatch, tmp_path):
    """the gate's way to force an SSD-source hit on a booted server: ``<live dir>/DSV41_TIER_RETENTION_H`` shortens the host TTL; entries whose SSD copy is ready leave the host tier (the SSD copy
    stays), and the next hit is restored from the SSD. The knob is read by a tick with NOTHING queued (t7b: the reload sat behind the queue test)
    """
    live = tmp_path / "live"
    live.mkdir()
    monkeypatch.setenv("DSV41_TIER_LIVE_DIR", str(live))
    clk = [1000.0]
    w = World(monkeypatch, tmp_path, tier=False)
    w.attach(tcfg(tmp_path), clock=lambda: clk[0])
    t = toks(61, 4200)
    w.prefill(0, "A", t)
    assert w.tier.flush_ssd(10.0)
    assert w.idx.tier_pending() == 0
    w.drop_device()
    clk[0] += 0.6 * 3600  # (older than a 0.5 h retention, younger than the 1 h one)
    w.tier.tick(clk[0])
    assert w.tier.has("k", w.digests(t)[3]) and w.plan("B", torch.cat([t, toks(62, 900)])).tier
    (live / "DSV41_TIER_RETENTION_H").write_text("0.5\n")
    assert w.pa.tier_tick(now=5.0) == 0  # nothing queued: the knob is read all the same
    assert w.tier.cfg.host_retention_h == 0.5 and any("host retention set to 0.5" in x for x in w.log_lines)
    w.tier.tick(clk[0])
    t2 = torch.cat([t, toks(63, 900)])
    w.drop_device()
    plan = w.plan("C", t2)
    assert plan.tier and plan.hit_tokens == 8 * C
    assert w.idx.tier_source("C").source == "ssd"  # (the host copies are gone; the SSD serves it)
    w.close()


def test_boot_prewarm_restores_the_pinned_chains_and_pins_them(monkeypatch, tmp_path):
    w = World(monkeypatch, tmp_path, pages=400, tier_cfg=tcfg(tmp_path), pin_frac=0.5)
    sysp = toks(52, 7 * 1024 + 90)  # a "15K" prefix scaled down: 14 blocks
    w.prefill(0, "SYS", sysp)
    sd = w.digests(sysp)
    other = toks(53, 3100)
    w.prefill(0, "OTHER", other)
    assert w.idx.pin(sd, ttl_s=None)["tier"] == len(sd)
    assert w.tier.flush_ssd(10.0)
    w.tier.tick()  # (the pin sidecars are written by the maintenance tick)
    w.close()
    w2 = World(monkeypatch, tmp_path, pages=400, tier_cfg=tcfg(tmp_path), pin_frac=0.5)
    assert w2.tier.scan() > 0
    n = w2.pa.tier_prewarm()
    assert n == 2 * len(sd)  # both rows
    for ri in (0, 1):
        row = w2.idx._rows[ri]
        assert all(d in row.blocks and row.blocks[d].pin > w2.idx.clock() for d in sd)
        assert not any(d in row.blocks for d in w2.digests(other))  # unpinned chains are not pre-warmed
        for i, d in enumerate(sd):
            blk = row.blocks[d]
            assert b"".join(w2.dev.pages[(ri, p)] for p in blk.pages) == b"".join(pat(f"p{j}", d, PB) for j in range(4))
            assert w2.dev.keys[(ri, blk.key_slot)] == pat("k", d, KB)
        assert row.blocks[sd[-1]].halo_a >= 0 and w2.dev.halos[(ri, "a", row.blocks[sd[-1]].halo_a)] == pat(
            "a", sd[-1], HB
        )
    # the first request with that prefix is a plain device hit
    q = torch.cat([sysp, toks(54, 700)])
    plan = w2.plan("Q", q)
    assert not plan.tier and plan.hit_tokens == len(sd) * C
    w2.idx.cancel("Q")
    w2.idx.check()
    w2.close()


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# resets
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_reset_wipes_the_tier_and_set_signature_at_boot_does_not(mk):
    w = mk()
    t = toks(55, 2100)
    w.prefill(0, "A", t)
    assert w.tier.stats()["entries"] > 0
    w.pa.reset()  # the model thread's reset after reset_prefix_cache
    assert w.tier.stats()["entries"] == 0 and not w.idx._rows[0].blocks
    w.prefill(0, "A2", t)
    e = w.tier.stats()["entries"]
    assert e > 0 and w.idx._rows[0].blocks
    w.idx.set_signature(
        "boot"
    )  # the first signature of a boot: the device index starts empty, the tier (entries on SSD of this boot's fingerprint) is kept
    assert w.tier.stats()["entries"] == e and not w.idx._rows[0].blocks
    w.idx.set_signature("other")  # a later change really invalidates
    assert w.tier.stats()["entries"] == 0


def test_flush_in_flight_during_a_reset_leaves_no_ghost_in_the_tier(mk):
    w = mk()
    t = toks(56, 2100)
    w.prefill(0, "A", t, flush=False)
    ds = w.digests(t)
    w.io.on["read_block"] = (
        lambda d: w.idx.reset_tiers() if d == ds[1] else None
    )  # the scheduler resets while the model thread reads block 2
    w.pa.tier_flush()
    assert w.tier.stats()["entries"] == 0 and w.idx.stats()["tier_flush_wiped"] == 1
    w.idx.check()


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# flags off
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_off_by_default_changes_nothing(mk):
    w = mk(tier=False)
    assert w.idx.tier is None and w.pa.tier is None
    t = toks(60, 3600)
    w.prefill(0, "A", t)
    t2 = torch.cat([t, toks(61, 700)])
    plan = w.plan("B", t2, pin=2048)  # a pin hint without a tier is ignored
    assert plan.hit_tokens == 3584 and not plan.tier
    assert w.pa.tier_flush() == 0 and w.pa.tier_line() == "" and w.idx.reset_tiers() == 0 and w.pa.reset_tiers() == 0
    assert w.idx.pin([], ttl_s=1) == dict(rows={}, refused=[], tier=0)
    s = w.idx.stats()
    assert not any(k.startswith("tier") for k in s) and "tier_queue" not in s
    assert all(b.pin == 0.0 and b.tpin == 0 for r in w.idx._rows for b in r.lru.values())
    assert "tier" not in w.pa.line()
    w.idx.cancel("B")
    w.idx.check()


def test_off_imports_nothing_and_reads_no_tier_env():
    """a BlockIndex without a tier never imports tier_store (a fresh interpreter) and PagedApc reads DSV41_TIER only at set_signature"""
    code = (
        "import sys, numpy as np\n"
        "from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP\n"
        "idx = AP.BlockIndex(rows=2, users_per_row=2, pages_per_row=100, halo_a=8, halo_b=4, key_slots=32)\n"
        "t = np.arange(1, 3000, dtype=np.int64)\n"
        "idx.plan_hit('a', t, 3000); idx.bind('a', 0, user=0); idx.page_table('a', 3000)\n"
        "cp = idx.begin_chunk('a', 0, 512, t, 3000); idx.finish_chunk(cp); idx.release('a')\n"
        "idx.plan_hit('b', t, 3000, pin=1000); idx.reset(); idx.set_signature('x'); idx.reset_tiers(); idx.check()\n"
        "assert 'models.demos.blackhole.deepseek_v41_flash.tt.tier_store' not in sys.modules\n"
        "print('ok')\n"
    )
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5))
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ, DSV41_TIER="0", PYTHONPATH=root),
        cwd=root,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stdout + r.stderr


def test_dsv41_tier_env_is_off_without_the_device_io(monkeypatch, tmp_path):
    """DSV41_TIER=1 before the device IO exists (T4): the tier stays off with a log line, the cache is the 0.30.0 one"""
    monkeypatch.setenv("DSV41_TIER", "1")
    monkeypatch.setenv("DSV41_TIER_HOST_GIB", "0.01")
    w = World(monkeypatch, tmp_path, tier=False)
    w.pa.set_signature(("sig",))
    assert w.pa.tier is None and w.idx.tier is None
    assert any("no device IO" in x for x in w.log_lines), w.log_lines

    class IOStub(APM.PagedApc):
        def make_tier_io(self):
            return DevIO(Dev())

    w.pa.__class__ = IOStub
    monkeypatch.setenv("DSV41_TIER_SSD_PATH", str(tmp_path / "ssd"))
    w.pa.set_signature(("sig2",))
    try:
        assert w.pa.tier is not None and w.idx.tier is w.pa.tier
        assert "tier" in w.pa.line()
    finally:
        w.pa.tier.close()


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# randomized: invariants + bit exactness under eviction, restore, reset, pin
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_ops_keep_the_invariants_and_every_hit_is_bit_exact(mk, seed):
    rnd = random.Random(seed)
    w = mk(pages=160, halo_a=10, halo_b=5, keys=40, pin_frac=0.25)
    pool = [toks(300 + i, rnd.choice([1100, 2100, 3100, 4100])) for i in range(6)]
    pool += [torch.cat([pool[0][:2048], toks(400 + i, 1500)]) for i in range(2)]  # shared system prefix
    rid = 0
    for step in range(120):
        op = rnd.random()
        base = rnd.choice(pool)
        t = torch.cat([base, toks(1000 + step, rnd.choice([130, 700, 1300]))]) if rnd.random() < 0.7 else base
        if op < 0.6:
            rid += 1
            user = rnd.randrange(ROWS * U)
            p = w.idx.plan_hit(f"r{rid}", t.numpy(), t.numel(), pin=(1024, 100) if rnd.random() < 0.15 else None)
            if not w.idx.free_users(user // U) or user in w.idx.reserved_all():
                w.idx.cancel(f"r{rid}")
                continue
            if p.hit_tokens:
                user = p.user
            w.pa.model.pool.release(user)
            w.prefill(user, f"r{rid}", t, st=p.hit_tokens)  # (check_hit inside: bytes of every restored block)
        elif op < 0.7:
            w.idx.reset_tiers() if rnd.random() < 0.3 else w.evict_row(rnd.randrange(ROWS), keep=rnd.randrange(0, 4))
        elif op < 0.8:
            w.pa.tier_flush(max_blocks=rnd.randrange(1, 5))
        elif op < 0.85:
            w.drop_device()
        elif op < 0.9:
            w.tier.tick()
        else:
            w.idx.pin(w.digests(base, top=C * rnd.randrange(1, 4)), ttl_s=50)
        w.idx.check()
        for ri in range(ROWS):
            assert w.idx._row_pins(ri, w.idx.clock()) <= w.idx.pin_cap_blocks
    s = w.idx.stats()
    assert s["lookups"] > 20


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# the plugin contract (T6: tier_gate.py, prefix_hooks.py): pin seconds, tier_nonempty, reset_tiers, peek_home, mm_pin
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_pin_hint_is_seconds_pins_as_much_of_the_prefix_as_the_cap_allows(mk):
    w = mk(pages=400, pin_frac=0.04)  # 0.04 * 400 / 4 = 4 blocks a row
    assert w.idx.pin_cap_blocks == 4
    t = toks(70, 6200)
    ds = w.digests(t)
    w.idx.plan_hit("A", t.numpy(), t.numel(), pin=3600)  # (seconds, the plugin's default)
    w.prefill(0, "A", t)
    row = w.idx._rows[0]
    assert [d for d in ds if row.blocks[d].pin > w.idx.clock()] == ds[:4]  # the leading blocks that fit
    assert w.idx.stats()["tier_pin_refused"] >= 1
    w.idx.check()


def test_hook_forwards_pin_only_when_given_and_answers_tier_nonempty_and_reset(mk):
    w = mk()
    calls = []
    orig = w.idx.plan_hit
    w.idx.plan_hit = lambda *a, **k: (calls.append(k), orig(*a, **k))[1]
    t = toks(71, 2000)
    w.pa.hook.plan_hit("a", t.numpy(), t.numel())
    w.pa.hook.plan_hit("b", t.numpy(), t.numel(), pin=3600)
    assert "pin" not in calls[0] and calls[1]["pin"] == 3600
    w.idx.cancel("a")
    w.idx.cancel("b")
    assert (
        w.pa.hook.tier_nonempty() is False and w.pa.hook.tier_nonempty(salt="x") is False
    )  # empty tier: the scheduler does not ask beyond vLLM's hit
    w.prefill(0, "A", t)
    w.idx._tne = (-1e18, False)  # (the answer is cached 0.5 s)
    assert w.pa.hook.tier_nonempty() is True
    assert w.pa.hook.reset_tiers() > 0 and w.tier.stats()["entries"] == 0  # synchronous: empty when it returns
    w.idx._tne = (-1e18, False)
    assert w.pa.hook.tier_nonempty() is False
    w.idx.check()


def test_hook_without_a_tier_is_empty_and_reset_is_a_noop(mk):
    w = mk(tier=False)
    assert w.pa.hook.tier_nonempty() is False and w.pa.hook.reset_tiers() == 0


def test_reset_tiers_is_thread_safe_against_a_running_flush(mk):
    import threading

    w = mk()
    t = toks(72, 3100)
    w.prefill(0, "A", t, flush=False)
    errs = []

    def flush():
        try:
            w.idx.tier_flush()
        except Exception as ex:  # noqa: BLE001
            errs.append(ex)

    th = threading.Thread(target=flush)
    th.start()
    for _ in range(20):
        w.idx.reset_tiers()
    th.join()
    assert not errs
    w.idx.reset_tiers()
    assert w.tier.stats()["entries"] == 0
    w.idx.check()


def test_peek_home_keeps_the_device_depth_and_marks_a_tier_hit_in_a_4th_element(mk):
    w = mk()
    t = toks(73, 4200)
    w.prefill(0, "A", t)
    t2 = torch.cat([t, toks(74, 900)])
    w.idx._tne = (-1e18, False)
    assert (
        len(w.idx.peek_home(t2.numpy(), t2.numel())) == 3
    )  # a device hit that the tier cannot beat: the plain 3-tuple
    w.drop_device()
    got = w.idx.peek_home(t2.numpy(), t2.numel())
    assert got[0] == 0 and got[1] == -1  # the resident (device) depth is 0: no home row to hold for
    assert len(got) == 4 and got[3] == 8 * C  # a tier hit
    w.evict_row(0, keep=0)
    w.idx.cancel("none")
    off = mk(tier=False)
    off.prefill(0, "A", t)
    assert len(off.idx.peek_home(t2.numpy(), t2.numel())) == 3


def test_worker_pin_hint_reaches_a_cold_request_the_scheduler_never_planned(mk):
    """the scheduler asks the model only while the tier is non-empty: the pin of a cold request then arrives with the prefill call (``mm_pin`` -> ``set_pin``)"""
    w = mk(pages=400, pin_frac=0.5, pin_max_tokens=1536)
    t = toks(75, 3300)
    assert w.pa.set_pin("W", 900) is True
    w.prefill(0, "W", t)
    ds = w.digests(t)
    row = w.idx._rows[0]
    assert [d for d in ds if row.blocks[d].pin > w.idx.clock()] == ds[:3]
    # bound already: a late hint pins what the request holds / commits from now on
    t2 = toks(76, 2100)
    w.pa.model.pool.release(0)
    w.pa.bind_new(0, "W2", t2.numel())
    assert w.pa.set_pin("W2", 600)
    assert w.pa.set_pin("W3", 0) is False and w.pa.set_pin(None, 600) is False  # not a pin
    w.pa.drop_user(0)
    w.idx.check()
    off = mk(tier=False)
    assert off.pa.set_pin("x", 600) is False


def test_generator_reads_mm_pin_per_row():
    from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as G

    cls = next(c for c in vars(G).values() if isinstance(c, type) and hasattr(c, "_mm_pin"))
    assert cls._mm_pin({"mm_pin": [[3600], None, [None, 60]]}, 0) == 3600
    assert cls._mm_pin({"mm_pin": [[3600], None, [None, 60]]}, 1) is None
    assert cls._mm_pin({"mm_pin": [[3600], None, [None, 60]]}, 2) == 60
    assert cls._mm_pin({}, 0) is None and cls._mm_pin(None, 0) is None and cls._mm_pin({"mm_pin": [[3600]]}, 5) is None


def test_generator_tier_tick_call_site(mk, monkeypatch):
    """``_tier_tick`` (end of ``decode_forward``): nothing without a tier or while a deferred tail is in flight; idle when no row decodes"""
    from types import SimpleNamespace

    from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as G

    cls = next(c for c in vars(G).values() if isinstance(c, type) and hasattr(c, "_tier_tick"))
    monkeypatch.setenv("DSV41_TIER_FLUSH_BLOCKS", "2")
    w = mk()
    w.prefill(0, "A", toks(31, 3100), flush=False)
    n0 = w.idx.tier_pending()
    gen = SimpleNamespace(m=SimpleNamespace(apc_paged=w.pa), _tail_pending=None)
    gen._tier_tick = lambda sp=None: cls._tier_tick(gen, sp)
    gen._tail_pending = object()
    gen._tier_tick(torch.tensor([5, -1]))
    assert w.idx.tier_pending() == n0  # a tail in flight: the device is busy
    gen._tail_pending = None
    gen._tier_tick(torch.tensor([5, -1]))
    assert w.idx.tier_pending() < n0 and w.pa.tstats["tick_idle"] == 0
    gen._tier_tick(torch.tensor([-1, -1]))  # no decoding row: idle, the big batch, no pacing
    assert w.idx.tier_pending() == 0 and w.pa.tstats["tick_idle"] == 1
    off = SimpleNamespace(m=SimpleNamespace(apc_paged=mk(tier=False).pa), _tail_pending=None)
    cls._tier_tick(off, torch.tensor([1]))  # no tier: a no-op
    cls._tier_tick(SimpleNamespace(m=SimpleNamespace(), _tail_pending=None))  # no apc at all


def _verify_round_generator(w, cls, rounds_leave_tail=True):
    """a generator whose rounds behave like the served ones (DSV41_SPLIT_TAIL=1): every ``_decode_forward_impl`` ends with a lazy tail pending (the drafter trace B2 still runs), and the next
    ``decode_forward`` resolves it at its top. The REAL ``decode_forward`` runs; only the device work is a stub."""
    from types import SimpleNamespace

    gen = cls.__new__(cls)
    gen.m = SimpleNamespace(apc_paged=w.pa)
    gen.spec = None
    gen.pp = None
    gen._tail_pending = None
    gen.resolved = 0
    gen.rounds = 0

    def resolve():
        if gen._tail_pending is not None:
            gen.resolved += 1
        gen._tail_pending = None

    def impl(tokens, start_pos, *a, **k):
        gen.rounds += 1
        if rounds_leave_tail:
            gen._tail_pending = object()  # (the tail of this round is still on the device when the step returns)
        return tokens

    gen._resolve_tail = resolve
    gen._flush_keys = lambda *a, **k: None
    gen._decode_forward_impl = impl
    return gen


def test_write_through_runs_under_repeated_verify_rounds_with_a_pending_tail(mk, monkeypatch):
    """t7a: flush ticks stayed 0 for 9 hours because the tick sat at the END of the step, where the lazy tail of every verify round is pending. The tick runs after the tail of the PREVIOUS round is
    resolved, before this round is enqueued"""
    from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as G

    cls = next(c for c in vars(G).values() if isinstance(c, type) and hasattr(c, "_tier_tick"))
    monkeypatch.setenv("DSV41_TIER_FLUSH_DUTY", "1000")  # (no pacing: every step may flush)
    monkeypatch.setenv("DSV41_TIER_FLUSH_DUTY_HI", "1000")
    monkeypatch.setenv("DSV41_TIER_FLUSH_BLOCKS", "3")
    w = mk()
    w.prefill(0, "A", toks(51, 6200), flush=False)
    n0 = w.idx.tier_pending()
    assert n0 == 12
    gen = _verify_round_generator(w, cls)
    tokens, start_pos = torch.zeros(2, 1, dtype=torch.int32), torch.tensor([5, -1])
    for _ in range(12):
        gen.decode_forward(tokens, start_pos)
    assert gen.rounds == 12 and gen.resolved == 11  # (the tail is pending at every step end, as in the served loop)
    assert w.pa.tstats["ticks"] > 0, "flush ticks stayed 0 under repeated verify rounds"
    assert w.idx.tier_pending() == 0 and w.pa.tstats["tick_blocks"] == n0 and w.pa.tstats["tick_errors"] == 0
    ds = w.digests(toks(51, 6200))
    assert [w.tier.has("k", d) for d in ds] == [True] * len(ds)


def test_a_tick_is_one_bounded_slice_and_never_in_a_round_with_a_started_prefeed(mk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as G

    cls = next(c for c in vars(G).values() if isinstance(c, type) and hasattr(c, "_tier_tick"))
    monkeypatch.setenv("DSV41_TIER_FLUSH_DUTY", "1.0")
    monkeypatch.setenv("DSV41_TIER_FLUSH_BLOCKS", "4")
    w = mk()
    w.prefill(0, "A", toks(52, 6200), flush=False)
    gen = _verify_round_generator(w, cls, rounds_leave_tail=False)
    tokens, start_pos = torch.zeros(2, 1, dtype=torch.int32), torch.tensor([5, -1])
    gen.decode_forward(tokens, start_pos)
    assert (
        w.pa.tstats["ticks"] >= 1 and w.pa.tstats["tick_blocks"] <= 4 + 4
    )  # (the top call and the end-of-step call: each at most one batch)
    assert w.pa.tstats["tick_max_s"] < 5.0


def test_tier_nonempty_is_true_for_a_pinned_device_prefix_with_an_empty_tier(mk):
    w = mk()
    assert w.idx.tier_nonempty() is False
    t = toks(53, 3100)
    w.idx.plan_hit("P", t.numpy(), t.numel(), pin=3600)
    w.idx.bind("P", 0, user=0, prompt_len=t.numel())
    w.idx.page_table("P", t.numel())
    for s_ in range(0, 6 * C, C):
        cp = w.idx.begin_chunk("P", s_, s_ + C, t.numpy(), t.numel())
        if cp is not None:
            w.dev.compute(cp._blk.row, cp._blk, halos=False)
            w.idx.finish_chunk(cp)
    assert (
        sum(w.idx.pinned_blocks()) > 0 and w.tier.stats().get("entries", 0) == 0
    )  # (pinned on the device, nothing flushed yet)
    w.idx._tne = (-1e18, False)
    assert w.idx.tier_nonempty() is True


def test_halo_first_reads_the_blocks_that_carry_a_missing_record_ahead_of_the_queue(mk):
    """t7f: 10 of 14 tier hits of a B=16 hour were degraded because a halo record was evicted from its device slot before the FIFO write-through reached its block. A queued block that carries a record
    the tier lacks is read first; the chain is completed by the rest of the queue afterwards (tier invariants hold, every restored byte is the device's)
    """
    w = mk()
    t = toks(71, 9300)
    w.prefill(0, "A", t, flush=False)
    n = w.idx.tier_pending()
    ds = w.digests(t)
    assert n == 18
    with_halo = [d for d in ds if any(b.halo_a >= 0 for r in w.idx._rows for b in [r.blocks.get(d)] if b is not None)]
    assert 0 < len(with_halo) < len(ds)  # (halo records only at some blocks)
    assert w.pa.tier_flush(max_blocks=len(with_halo)) == len(with_halo)
    assert all(
        w.tier.has("k", d) and w.tier.has("a", d) for d in with_halo
    )  # the carriers (and their records) went first
    plain = [d for d in ds if d not in with_halo]
    assert not all(w.tier.has("k", d) for d in plain)  # ... the rest of the queue is still waiting
    assert w.idx.counters["tier_halo_prio"] == len(with_halo)
    assert w.pa.tier_flush() == len(plain) and w.idx.tier_pending() == 0
    assert all(w.tier.has("k", d) for d in ds)
    w.idx.check()
    t2 = torch.cat([t, toks(72, 900)])
    w.drop_device()
    plan = w.plan("B", t2)
    assert plan.tier and plan.hit_tokens >= 8 * C
    w.prefill(
        plan.user, "B", t2, st=plan.hit_tokens, flush=False
    )  # (check_hit inside: the restored bytes equal what a device hit holds)
    w.idx.check()


def test_a_read_only_tier_reads_nothing_back_and_the_queue_waits(mk):
    w = mk()
    w.prefill(0, "A", toks(75, 4200), flush=False)
    n = w.idx.tier_pending()
    assert n > 0
    w.tier._ro = True  # (the memory guard tripped)
    assert w.pa.tier_tick(now=1.0) == 0 and w.idx.tier_pending() == n
    w.tier._ro = False
    assert w.pa.tier_tick(now=2.0) > 0 and w.idx.tier_pending() < n


def test_a_block_the_tier_already_holds_is_not_read_from_the_device_again(mk):
    """t7j: more than half of the prefetched blocks were never used (the digest was queued by a second mesh row or re-queued for a late halo and the tier held it): the flush skips the device read"""
    w = mk()
    t = toks(76, 3100)
    w.prefill(0, "A", t, flush=False)
    assert w.pa.tier_flush() > 0
    ds = w.digests(t)
    blk = w.idx._rows[0].blocks[ds[2]]
    w.idx._tier_q[(1, ds[2])] = blk  # (the same digest queued under another row)
    blk.tpin = 1
    reads0 = sum(1 for op, d in w.io.calls if op == "read_block" and d == ds[2])
    w.pa.tier_flush()
    reads1 = sum(1 for op, d in w.io.calls if op == "read_block" and d == ds[2])
    assert reads1 == reads0 and w.idx.counters["tier_dup_skipped"] == 1
    assert w.idx.tier_pending() == 0
    w.idx.check()


def test_the_flush_profile_is_in_the_tier_line(mk):
    w = mk()
    w.prefill(0, "A", toks(74, 4200), flush=False)
    assert w.pa.tier_flush() > 0
    line = w.pa.tier_line()
    assert "tick ms take" in line and "prefetch" in line and "halos" in line
    c = w.idx.counters
    assert c["tier_us_take"] >= 0 and c["tier_us_blocks"] > 0


def test_halo_first_off_is_the_fifo_queue(mk, monkeypatch):
    monkeypatch.setenv("DSV41_TIER_HALO_FIRST", "0")
    w = mk()
    assert w.idx.halo_first is False
    t = toks(73, 6200)
    w.prefill(0, "A", t, flush=False)
    ds = w.digests(t)
    assert w.pa.tier_flush(max_blocks=3) == 3
    assert [w.tier.has("k", d) for d in ds[:3]] == [True] * 3 and not w.tier.has("k", ds[5])  # commit order
    assert w.idx.counters["tier_halo_prio"] == 0


def test_a_halo_record_evicted_before_it_was_written_is_counted(mk):
    """every device halo slot taken from a block whose record the tier lacks is a resume point the tier will never have"""
    w = mk(halo_a=3, halo_b=2)
    for i in range(5):
        w.prefill(0, f"P{i}", toks(80 + i, 3100), flush=False)
    c = w.idx.counters
    assert c["ev_halo_a"] > 0 and c["tier_halo_evict_unp_a"] > 0
    assert "halo evicted before persist a/b" in w.pa.tier_line()
    off = mk(tier=False)
    assert "tier_halo_prio" not in off.idx.counters  # (no tier: nothing added to the index)


def test_tenant_salts_never_share_tier_entries(mk):
    w = mk()
    t = toks(77, 3100)
    idx = w.idx
    for salt, user in ((b"tenant-a", 0), (b"tenant-b", 1)):
        rid = f"s{user}"
        idx.plan_hit(rid, t.numpy(), t.numel(), salt=salt)
        idx.bind(rid, 0, user=user, prompt_len=t.numel())
        idx.page_table(rid, t.numel())
        for s_ in range(0, 6 * C, C):
            cp = idx.begin_chunk(rid, s_, s_ + C, t.numpy(), t.numel(), salt=salt)
            if cp is not None:
                w.dev.compute(cp._blk.row, cp._blk, halos=False)
                for k, sl in (("a", cp.halo_a), ("b", cp.halo_b)):
                    if sl >= 0:
                        w.dev.halos[(cp._blk.row, k, sl)] = pat(k, cp._blk.key, HB)
                idx.finish_chunk(cp)
        idx.release(rid)
    idx.tier_flush()
    da, db = AP.chain_digests(t.numpy(), top=3072, salt=b"tenant-a"), AP.chain_digests(
        t.numpy(), top=3072, salt=b"tenant-b"
    )
    assert not set(da) & set(db) and all(w.tier.has("k", d) for d in da + db)
    w.drop_device()
    t2 = torch.cat([t, toks(78, 900)])
    assert idx.plan_hit("x", t2.numpy(), t2.numel(), salt=b"tenant-c").hit_tokens == 0  # a third tenant: nothing
    p = idx.plan_hit("y", t2.numpy(), t2.numel(), salt=b"tenant-a")
    assert p.tier and p.hit_tokens == 6 * C and idx.tier_source("y").digests == da
    idx.cancel("y")
    assert idx.plan_hit("z", t2.numpy(), t2.numel()).hit_tokens == 0  # no salt: nothing either


def test_image_prompts_never_get_a_tier_hit_nor_feed_the_tier(mk):
    w = mk()
    t = toks(79, 3100)
    w.prefill(0, "A", t)
    w.drop_device()
    t2 = torch.cat([t, toks(80, 900)])
    assert w.idx.plan_hit("img", t2.numpy(), t2.numel(), spans=[(2000, 256)]).hit_tokens == 0
    # an image request's own blocks are not written to the tier: _consume_info marks the request
    n0 = w.tier.stats()["entries"]
    w.pa.set_info(1, [(100, 64, "id1")], b"", "I2")
    w.pa.bind_new(1, "I2", t.numel())
    w.pa._consume_info(1)
    assert w.idx._reqs["I2"].notier is True
    w.pa.drop_user(1)
    w.idx.check()
    assert w.tier.stats()["entries"] == n0


def test_a_tier_hit_registers_its_blocks_so_the_next_request_is_a_device_hit(mk):
    w = mk()
    t = toks(81, 3100)
    w.prefill(0, "A", t)
    w.drop_device()
    t2 = torch.cat([t, toks(82, 900)])
    p = w.plan("B", t2)
    assert p.tier
    w.prefill(p.user, "B", t2, st=p.hit_tokens, flush=False)
    q = w.plan("C", torch.cat([t, toks(83, 500)]))
    assert not q.tier and q.hit_tokens == p.hit_tokens
    w.idx.cancel("C")


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# persist worker (DSV41_TIER_WORKER): enqueue-only flush on the model thread, landing + commit on a worker thread
def _worker(**kw):
    from models.demos.blackhole.deepseek_v41_flash.tt import tier_worker as TW

    return TW.PersistWorker(maxsize=kw.pop("maxsize", 2), log=lambda *_: None, **kw)


def _drain_async(w, wk, rounds=200):
    """tick the enqueue half until the queue and the halo wants are empty and the worker idle"""
    n = 0
    for _ in range(rounds):
        n += w.idx.tier_flush_async(wk)
        wk.drain(5)
        if not w.idx.tier_pending():
            break
    return n


def test_async_flush_stores_the_same_bytes_and_records_as_the_inline_flush(mk):
    t = toks(1, 4100)
    a, b = mk(), mk()
    a.prefill(0, "A", t, flush=False)
    b.prefill(0, "A", t, flush=False)
    assert a.pa.tier_flush() == 8
    wk = _worker()
    assert _drain_async(b, wk) == 8
    ds = a.digests(t, 4096)
    for d in ds:
        for kind in "kab":
            assert a.tier.has(kind, d) == b.tier.has(kind, d), (kind, d)
    for d in ds:
        la, lb = a.tier.acquire([("k", d)]), b.tier.acquire([("k", d)])
        try:
            assert bytes(la[0].view) == bytes(lb[0].view)
        finally:
            la[0].release()
            lb[0].release()
    c = b.idx.counters
    assert c["tier_demoted"] == 8 and c["tier_worker_jobs"] >= 1 and c["tier_worker_halo_jobs"] >= 8
    assert b.idx.tier_pending() == 0 and not b.idx._tier_hw
    b.idx.check()  # (every pin released)
    assert all(blk.tpin == 0 and blk.halo_pins == 0 for r in b.idx._rows for blk in r.blocks.values())
    wk.close()


def test_async_blocks_stay_pinned_until_they_landed_and_the_next_set_waits_for_the_staging(mk):
    w = mk()
    t = toks(2, 3100)
    w.prefill(0, "A", t, flush=False)
    wk = _worker()
    w.io.hold.clear()  # the read is on the device, not landed
    n = w.idx.tier_flush_async(wk, 4)
    assert n == 4 and not w.io.async_free("sets")
    d0 = w.digests(t, 512)[0]
    blk = [b for r in w.idx._rows for b in r.blocks.values()][0]
    assert any(b.tpin == 2 for r in w.idx._rows for b in r.blocks.values())  # taken blocks cannot be evicted
    assert (
        w.idx.tier_flush_async(wk, 4) == 0 and w.idx.counters["tier_worker_busy"] >= 1
    )  # the staging is owned: nothing is taken
    assert w.idx.tier_pending() == 2  # (the other two blocks wait in the queue)
    w.io.hold.set()
    assert wk.drain(5)
    assert w.io.async_free("sets") and w.tier.has("k", d0)
    assert _drain_async(w, wk) == 2
    w.idx.check()
    wk.close()


def test_full_worker_queue_refuses_and_the_blocks_stay_queued_in_order(mk):
    w = mk()
    t = toks(3, 3100)
    w.prefill(0, "A", t, flush=False)
    wk = _worker(maxsize=1)
    gate = threading.Event()

    class Hold:
        name = "hold"

        def wait(self, to):
            gate.wait(5)
            return True

        def commit(self):
            pass

        def abort(self, why):
            pass

    assert wk.submit(Hold())
    n0 = w.idx.tier_pending()
    assert w.idx.tier_flush_async(wk, 4) == 0  # no room: nothing is taken
    assert w.idx.tier_pending() == n0 and w.idx.counters["tier_worker_busy"] == 1
    gate.set()
    assert wk.drain(5)
    assert _drain_async(w, wk) == n0
    wk.close()


def test_async_enqueue_failure_requeues_the_blocks_and_the_next_tick_succeeds(mk):
    w = mk()
    t = toks(4, 2100)
    w.prefill(0, "A", t, flush=False)
    wk = _worker()
    n0 = w.idx.tier_pending()
    w.io.fail_async = True
    assert w.idx.tier_flush_async(wk, 4) == 0
    assert w.idx.tier_pending() == n0 and w.idx.counters["tier_prefetch_fail"] == 1
    assert all(b.tpin in (0, 1) for r in w.idx._rows for b in r.blocks.values())
    w.io.fail_async = False
    assert _drain_async(w, wk) == n0
    wk.close()


def test_close_without_flush_gives_the_blocks_back_to_the_queue(mk):
    w = mk()
    t = toks(5, 3100)
    w.prefill(0, "A", t, flush=False)
    n0 = w.idx.tier_pending()
    wk = _worker()
    w.io.hold.clear()
    assert w.idx.tier_flush_async(wk, 4) == 4
    for _ in range(200):  # (the worker picked the job up: its read is "on the device")
        if wk._cur is not None:
            break
        time.sleep(0.01)
    th = threading.Thread(target=lambda: wk.close(flush=False, timeout=5))
    th.start()
    time.sleep(0.05)
    w.io.hold.set()
    th.join(5)
    assert wk.drain(5)
    assert w.tier.has("k", w.digests(t, 512)[0])  # (the job whose read was on the device finished)
    assert w.io.async_free("sets")
    assert (
        w.idx.tier_pending() == n0
    )  # (2 still queued + the 4 blocks whose halo records were never read: they stay pinned until the in-line flush)
    w.pa.tier_flush()  # the worker is gone: the in-line flush reads the waiting records first, then the rest
    assert w.idx.tier_pending() == 0 and not w.idx._tier_hw
    assert all(w.tier.has("k", d) and w.tier.has("a", d) for d in w.digests(t, 3072))
    w.idx.check()
    assert all(b.tpin == 0 and b.halo_pins == 0 for r in w.idx._rows for b in r.blocks.values())


def test_wipe_during_a_split_read_wipes_again_and_releases_the_halo_wants(mk):
    w = mk()
    t = toks(6, 2100)
    w.prefill(0, "A", t, flush=False)
    wk = _worker()
    w.io.hold.clear()
    assert w.idx.tier_flush_async(wk, 8) == 4
    w.idx.reset_tiers()
    w.io.hold.set()
    assert wk.drain(5)
    assert w.tier.stats()["entries"] == 0 and w.idx.counters["tier_flush_wiped"] >= 1
    assert not w.idx._tier_hw
    assert all(b.tpin == 0 and b.halo_pins == 0 for r in w.idx._rows for b in r.blocks.values())
    wk.close()


def test_tier_tick_uses_the_worker_when_it_is_on_and_falls_back_inline_when_tripped(mk, monkeypatch):
    monkeypatch.setenv("DSV41_TIER_WORKER", "1")
    monkeypatch.setenv("DSV41_TIER_WORKER_PERIOD_MS", "10")
    w = mk()  # (attach_tier builds the worker from the environment)
    pa = w.pa
    assert pa._worker is not None and pa._worker_on
    t = toks(7, 6200)
    w.prefill(0, "A", t, flush=False)
    n0 = w.idx.tier_pending()
    assert pa.tier_tick(now=100.0) == 8  # the whole batch of one set is ENQUEUED (default 16, the fake staging holds 8)
    assert pa._tick_next == pytest.approx(100.01)  # fixed period, not the stall share
    assert pa._worker.drain(5)
    assert pa.tier_tick(now=100.0) == 0  # (too early)
    for i in range(1, 80):
        pa.tier_tick(now=100.0 + 0.02 * i)
        pa._worker.drain(5)
        if not w.idx.tier_pending():
            break
    assert w.idx.tier_pending() == 0 and w.idx.counters["tier_demoted"] == n0
    assert "worker ON" in pa.tier_line() and "jobs" in pa.tier_line()
    # a tripped worker: the in-line path takes over
    t2 = toks(8, 2100)
    w.prefill(1, "B", t2, flush=False)
    pa._worker.tripped = True
    n1 = w.idx.tier_pending()
    assert pa.tier_tick(now=200.0) == n1
    assert "TRIPPED" in pa.tier_line()
    assert pa.tier_worker_close(True, 5.0) and pa._worker is None
    assert w.pa.tier_tick(now=300.0) == 0


def test_inline_read_waits_for_a_split_read_in_flight_before_using_the_staging(mk):
    """PoneTierIO side (numpy device): an in-line staging user quiesces behind a split read"""
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from models.demos.blackhole.deepseek_v41_flash.tests import test_tier_io_cpu as TC

    io, apc, ops, pool = TC.make_apc()
    io.build()
    io._apend["sets"] += 1  # a split read owns the staging
    done = []
    locs = {"x": AP.TierLoc(1, (0, 1, 2, 3), 0, -1, -1)}
    io.set_locs(locs)
    th = threading.Thread(target=lambda: done.append(io.read_block("x", memoryview(bytearray(io.lay.block_bytes)))))
    th.start()
    time.sleep(0.1)
    assert not done  # blocked in _quiesce
    with io._acv:
        io._apend["sets"] -= 1
        io._acv.notify_all()
    th.join(5)
    assert done == [True]


def test_async_flush_folds_a_waiting_halo_record_into_the_next_block_set(mk):
    w = mk()
    wk = _worker()
    t1, t2 = toks(11, 2100), toks(12, 2100)
    w.prefill(0, "A", t1, flush=False)
    assert w.idx.tier_flush_async(wk) == 4  # (A's blocks: the set has no halo to carry yet)
    assert wk.drain(5) and len(w.idx._tier_hw) == 4  # the 4 records of A wait for their reads
    w.prefill(1, "B", t2, flush=False)
    w.io.calls.clear()
    assert w.idx.tier_flush_async(wk) == 4  # B's set carries one of A's records in the same job
    assert ("folded_halo", "a") in w.io.calls and not [c for c in w.io.calls if c[0] == "read_halo_async"]
    assert wk.drain(5)
    assert w.idx.counters["tier_worker_enq_halos"] == 1 and w.idx.counters["tier_worker_halo_jobs"] == 1
    n = _drain_async(w, wk)
    assert w.idx.tier_pending() == 0 and not w.idx._tier_hw
    for t in (t1, t2):
        ds = w.digests(t, 2048)
        assert all(w.tier.has("k", d) and w.tier.has("a", d) for d in ds)
    for t in (t1, t2):
        d0 = w.digests(t, 512)[0]
        ls = w.tier.acquire([("a", d0)])
        try:
            assert bytes(ls[0].view) == pat("a", d0, HB)
        finally:
            ls[0].release()
    assert all(b.tpin == 0 and b.halo_pins == 0 for r in w.idx._rows for b in r.blocks.values())
    w.idx.check()
    wk.close()


def test_worker_logs_the_drained_summary_when_the_last_job_ended_with_current_counts(mk, monkeypatch):
    monkeypatch.setenv("DSV41_TIER_WORKER", "1")
    monkeypatch.setenv("DSV41_TIER_WORKER_PERIOD_MS", "1")
    w = mk()
    pa = w.pa
    t = toks(31, 2100)
    w.prefill(0, "A", t, flush=False)
    w.log_lines.clear()
    for i in range(1, 60):
        pa.tier_tick(now=10.0 + 0.01 * i)
        pa._worker.drain(5)
        if not w.idx.tier_pending():
            break
    pa._worker.drain(5)
    time.sleep(0.1)
    lines = [x for x in w.log_lines if "APC tier flush: drained" in x]
    assert lines, w.log_lines[-3:]
    last = lines[-1]
    assert "worker idle" in last and "demoted 4 blocks + 8 records" in last, last[:600]
    assert pa.tier_worker_close(True, 5.0)
