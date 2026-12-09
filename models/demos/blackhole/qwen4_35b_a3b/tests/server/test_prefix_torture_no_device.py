# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: pool + index + cache torture with a PAGE CONTENT oracle (audit check 1; the auditor's ``test_aud_torture.py`` adopted into the tree): concurrent in-flight prefills, pins, aborts, decode writes, twins.
Detects a page freed / reused while a lane still reads it, a shared page written, a double free, a leak, a pin that never goes, a record of the wrong position.  After the B-2 fix (``PrefixIndex.insert`` moves a node onto the page
of the lane that recomputed it; ``evictable`` is exact) every step also checks the evictable set from scratch (``PrefixIndex.check``).  400 seeds pass (27 s); the default run takes the first ``SEEDS``."""

import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_prefix_cache_no_device as tp  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import plan_chunks  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PoolFull, reserved_pages  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_index import page_keys  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool  # noqa: E402

CTX, SALT = tp.CTX, tp.SALT


def stamp(tokens, j):
    """what page j of a prompt holds: a function of the whole prefix through the page"""
    return (
        int.from_bytes(
            hashlib.blake2b(np.asarray(tokens[: (j + 1) * PAGE], dtype="<i4").tobytes(), digest_size=7).digest(),
            "little",
        )
        | 1
    )


class Lane:
    def __init__(self, lane, toks, mt):
        self.lane, self.toks, self.mt, self.state, self.h, self.gen = lane, toks, mt, "new", None, None


class World:
    def __init__(self, seed, data, arena):
        self.rng = random.Random(seed)
        self.kv = pk.PagedKV(
            h=2, pool_users=4, ctx=CTX, pages_per_pair=reserved_pages(4) + data, pool_cls=SharedPairPool
        )
        self.store = tp.Store()
        self.cache = PrefixCache(self.kv, SALT, arena_slots=arena, store=self.store)
        self.mem = [np.zeros(self.kv.pools[0].n_pages, dtype=np.int64) for _ in range(2)]
        self.lanes = {}
        self.pins = []
        self.data = data
        self.hits = self.fails = 0

    def tokens(self):
        r = self.rng
        fam = r.choice([1, 2])
        segs = [(fam, r.choice([32, 32, 33, 64, 96]))]
        if r.random() < 0.6:
            segs.append((r.choice([3, 4]), r.choice([1, 32])))
        return tp.toks(*segs, tail=r.choice([1, 50, 127, 128, 200]))

    def check(self):
        self.cache.check()
        for p in self.kv.pools:
            p.check()
        for ln in self.lanes.values():
            if ln.state not in ("prefilling", "live"):
                continue
            pair, user = self.kv.where(ln.lane)
            pool = self.kv.pools[pair]
            tab = pool.table[user]
            nfull = len(ln.toks) // PAGE
            upto = nfull if ln.state == "live" else ln.written
            for j in range(upto):
                assert self.mem[pair][tab[j]] == stamp(
                    ln.toks, j
                ), f"lane {ln.lane} page {j} (id {tab[j]}) holds the wrong content (freed / reused / overwritten while mapped)"
            for j in range(pool.mapped[user]):
                pg = int(tab[j])
                if pool.lane_refs[pg] > 1 or pool.held[pg] and j < nfull:
                    assert pool.held[pg], f"page {pg} shared by {pool.lane_refs[pg]} lanes but not held"

    def step(self):
        r = self.rng
        busy = {l for l in self.lanes}
        op = r.choice(["start", "start", "advance", "advance", "advance", "finish", "pin", "unpin", "decode", "abort"])
        if op == "start":
            free = [l for l in range(4) if l not in busy]
            if not free:
                return
            t = self.tokens()
            info = self.cache.route_info(t, None, len(t) + 300)
            bestp = max(range(2), key=lambda p: info[p][0])
            pref = [l for l in free if l // 2 == bestp] if info[bestp][0] else free
            lane = r.choice(pref or free)
            ln = Lane(lane, t, r.choice([1, 64, 300]))
            keys = page_keys(t, SALT)
            sp = self.cache.confirm(t)
            if r.random() < 0.15:
                sp = 0
            try:
                ln.h = self.cache.begin(lane, t, sp, len(t) + ln.mt, req=f"l{lane}")
            except PoolFull:
                self.fails += 1
                self.check()
                return
            pair, user = self.kv.where(lane)
            ln.keys, ln.chunks, ln.written, ln.state = (
                keys,
                list(plan_chunks(len(t), 4096, slot_rows=CTX, start=ln.h.start)),
                ln.h.start // PAGE,
                "prefilling",
            )
            tab = self.kv.pools[pair].table[user]
            for j in range(ln.written):  # the hit's pages must hold the donor's content already
                assert self.mem[pair][tab[j]] == stamp(t, j), "hit maps a page with the wrong content"
            self.store.want[lane] = (keys, ln.h.start)
            self.cache.restore(ln.h, lane)
            self.hits += ln.h.start > 0
            self.lanes[lane] = ln
        elif op == "advance":
            cand = [l for l in self.lanes.values() if l.state == "prefilling"]
            if not cand:
                return
            ln = r.choice(cand)
            pair, user = self.kv.where(ln.lane)
            tab = self.kv.pools[pair].table[user]
            if ln.chunks:
                ch = ln.chunks.pop(0)
                self.store.cur[ln.lane] = (ln.keys, ch.end)
                for j in range(ch.start // PAGE, -(-ch.end // PAGE)):  # the chunk writes its pages (fresh ones only)
                    pg = int(tab[j])
                    assert (
                        self.kv.pools[pair].lane_refs[pg] == 1 and not self.kv.pools[pair].held[pg]
                    ), f"chunk writes page {pg} that is shared / held"
                    self.mem[pair][pg] = stamp(ln.toks, j) if (j + 1) * PAGE <= len(ln.toks) else 0x7777
                ln.written = ch.end // PAGE
                self.cache.on_chunk(ln.h, ch.end, ln.lane)
            else:
                self.cache.commit(ln.h)
                ln.state = "live"
        elif op == "abort":
            cand = [l for l in self.lanes.values() if l.state == "prefilling"]
            if not cand:
                return
            ln = r.choice(cand)
            self.cache.abort(ln.h)
            self.kv.release(ln.lane)
            del self.lanes[ln.lane]
        elif op == "finish":
            cand = [l for l in self.lanes.values() if l.state == "live"]
            if not cand:
                return
            ln = r.choice(cand)
            self.kv.release(ln.lane)
            del self.lanes[ln.lane]
        elif op == "decode":
            cand = [l for l in self.lanes.values() if l.state == "live"]
            if not cand:
                return
            ln = r.choice(cand)
            pair, user = self.kv.where(ln.lane)
            pool = self.kv.pools[pair]
            n = len(ln.toks)
            for pos in (n, n + 1, n + r.randrange(0, ln.mt)):
                if pos // PAGE < pool.mapped[user]:
                    pg = int(pool.table[user, pos // PAGE])
                    assert (
                        pool.lane_refs[pg] == 1 and not pool.held[pg]
                    ), f"decode row {pos} of lane {ln.lane} lands on page {pg} that is shared / held"
                    self.mem[pair][pg] = 0xD000 + ln.lane
                else:
                    raise AssertionError(f"decode position {pos} past the lane's mapped pages")
        elif op == "pin":
            t = self.tokens()
            pair = r.randrange(2)
            try:
                self.pins.append(self.cache.pin(pair, t, cap=r.choice([None, 4096, 8192])))
            except Exception as e:  # noqa: BLE001
                raise
        elif op == "unpin" and self.pins:
            p = self.pins.pop(r.randrange(len(self.pins)))
            self.cache.unpin(p)
            if r.random() < 0.3:
                self.cache.unpin(p)  # idempotent
        self.check()

    def drain(self):
        for ln in list(self.lanes.values()):
            if ln.state == "prefilling":
                self.cache.abort(ln.h)
            self.kv.release(ln.lane)
        self.lanes.clear()
        for p in self.pins:
            self.cache.unpin(p)
        self.pins.clear()
        self.check()
        for p in self.kv.pools:
            assert not p.lane_refs[p.reserved :].any() and not p.pins.any(), "leak: a lane reference / pin survived"
        assert not self.cache.arena.pins and not self.cache.arena.pending, "leak: record pin / pending slot"
        # everything left must be evictable down to nothing
        for idx in self.cache.idx:
            idx.evict(10**6)
            assert len(idx.nodes) == 0 and idx.n_unref == 0, f"{len(idx.nodes)} nodes survived a full eviction (stuck)"
        for p in self.kv.pools:
            assert len(p.free) == p.n_pages - p.reserved, "pages lost"
        assert len(self.cache.arena) == 0, "records survived a full eviction"


SEEDS = int(os.environ.get("P3H_TORTURE_SEEDS", "100"))  # 400 for a full run


@pytest.mark.parametrize("seed", range(SEEDS))
def test_torture(seed):
    rng = random.Random(1000 + seed)
    w = World(seed, data=rng.choice([40, 70, 100, 160]), arena=rng.choice([2, 4, 8]))
    for _ in range(300):
        w.step()
    w.drain()
