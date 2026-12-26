# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of ``tt/tier_store.py`` (host DRAM arena + SSD files behind the device prefix cache; no device, no ttnn, no torch). U1-U7 of tiercache/DESIGN.md plus concurrency, restart rebuild, TTL with an
injected clock, pin cap and eviction order, wipe race, version mismatch, checksum corruption, disk-full / permission injection, pluggable eviction, warm_start modes, budget helper and over-commit checks.
Run:  python_env/bin/python -m pytest models/demos/blackhole/deepseek_v41_flash/tests/test_tier_store_cpu.py -q"""

import errno
import hashlib
import importlib.util
import os
import random
import struct
import subprocess
import sys
import threading
import time
import zlib

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("tier_store_under_test", "../tt/tier_store.py")
K, A, B = T.KIND_BLOCK, T.KIND_HALO_A, T.KIND_HALO_B
BP, HP = 8000, 4000  # payload bytes of a test block / halo (slots of 8 KiB / 4 KiB)
BIG = 1 << 40


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def adv(self, dt):
        self.t += dt


def dg(name, i=0):
    return hashlib.sha256(f"{name}/{i}".encode()).hexdigest()


def pay(digest, n=BP):
    seed = hashlib.sha256(digest.encode()).digest()
    return (seed * (n // 32 + 1))[:n]


def cfg(tmp_path=None, **kw):
    d = dict(
        enabled=True, block_payload_bytes=BP, halo_payload_bytes=HP, host_block_slots=32, host_halo_slots=16, host_retention_h=100 / 3600, ssd_retention_h=1000 / 3600,
        ssd_delay_s=10.0, ssd_min_free_gib=0.0, ssd_gib=0.5, fingerprint="fp-test", io_threads=2, tick_s=0.05, expire_every_s=0.0, pin_cap=8,
    )  # fmt: skip
    if tmp_path is not None:
        d["ssd_path"] = str(tmp_path / "ssd")
    d.update(kw)
    return T.TierConfig(**d)


def mk(tmp_path=None, clock=None, io=None, **kw):
    clock = clock or Clock()
    t = T.TierStore(cfg(tmp_path, **kw), clock=clock, io=io, mem_available=BIG)
    return t, clock


def chain(t, name, n, halos=(), pin=None, prompt_tokens=None):
    """put a chain of n blocks (parent first); halos: indices that get halo A (and B for indices in halos_b)"""
    ds = [dg(name, i) for i in range(n)]
    for i, d in enumerate(ds):
        assert t.put_block(
            d,
            pay(d),
            parent=ds[i - 1] if i else None,
            idx=i,
            tip=(i == n - 1),
            pin_until=pin if i == n - 1 else None,
            prompt_tokens=prompt_tokens,
        )
        if i in halos:
            assert t.put_halo(A, d, pay(d + "a", HP))
    return ds


def roundtrip(t, ds):
    ls = t.acquire([(K, d) for d in ds])
    try:
        return [bytes(x.view) for x in ls]
    finally:
        for x in ls:
            x.release()


def files(tmp_path):
    out = []
    for dp, _d, fn in os.walk(tmp_path / "ssd"):
        out += [os.path.join(dp, f) for f in fn]
    return out


class FaultIO(T.SsdIO):
    def __init__(self):
        super().__init__(odirect=True)
        self.write_exc = self.read_exc = self.free = self.stat_exc = None
        self.gate = self.started = None
        self.writes = 0

    def write_file(self, path, header, payload):
        self.writes += 1
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        if self.write_exc is not None:
            if getattr(self, "partial", False):  # leave a torn temp file behind, then fail
                with open(path, "wb") as f:
                    f.write(bytes(header)[:100])
            raise self.write_exc
        return super().write_file(path, header, payload)

    def read_payload(self, path, dst, offset=T.PAGE_BYTES):
        if self.read_exc is not None:
            raise self.read_exc
        return super().read_payload(path, dst, offset)

    def stat(self, path):
        if self.stat_exc is not None:
            raise self.stat_exc
        return super().stat(path)

    def free_bytes(self, path):
        return super().free_bytes(path) if self.free is None else self.free


# ===================================================================================================================================================================
# U1 chain digests
# ===================================================================================================================================================================
def test_u1_keys_are_apc_chain_digests_and_salts_never_collide(tmp_path):
    AP = _load("apc_paged_for_tier_test", "../tt/apc_paged.py")
    toks = list(range(1, 4 * 512 + 1))
    d0 = AP.chain_digests(toks)
    d1 = AP.chain_digests(toks, salt=b"tenant-1")
    d2 = AP.chain_digests(toks, salt=b"tenant-2")
    assert not set(d0) & set(d1) and not set(d1) & set(d2)
    t, _ = mk()
    for i, d in enumerate(d1):
        assert t.put_block(d, pay(d), parent=d1[i - 1] if i else None, idx=i)
    assert t.lookup_chain(d1).depth == 4
    assert (
        t.lookup_chain(d0).depth == 0 and t.lookup_chain(d2).depth == 0
    )  # another salt / no salt is a different chain
    assert t.lookup_chain(d1, start=2).depth == 2  # blocks before ``start`` are held elsewhere (the device)
    t.close()


def test_u1_keys_validated_never_raise():
    t, _ = mk()
    assert t.put_block("../../etc/passwd", b"x" * 10) is False
    assert t.put_block("", b"x") is False
    assert t.put_block(bytes.fromhex(dg("a")), pay("a")) is True  # bytes digests are hex-encoded
    assert t.has(K, dg("a")) is True
    assert t.stats()["put_refused_key"] == 2
    t.close()


# ===================================================================================================================================================================
# U2 arena, budgets
# ===================================================================================================================================================================
def test_u2_arena_alloc_free_fragmentation_and_accounting():
    ar = T.SlotArena(8192, 64)
    rng = random.Random(1)
    held = []
    for _ in range(2000):
        if held and rng.random() < 0.5:
            ar.free_slot(held.pop(rng.randrange(len(held))))
        else:
            s = ar.alloc()
            if s >= 0:
                assert s not in held
                held.append(s)
        assert ar.used == len(held) and ar.free == 64 - len(held) and ar.used_bytes == len(held) * 8192
    while (s := ar.alloc()) >= 0:
        held.append(s)
    assert sorted(held) == list(range(64)) and ar.alloc() == -1
    for s in held[::2]:
        ar.free_slot(s)
    got = {ar.alloc() for _ in range(32)}
    assert got == set(held[::2])  # every freed slot is reusable (fixed-size slots do not fragment)
    ar.free_slot(held[1])
    with pytest.raises(ValueError):  # allow-pytest.raises: CPU test, root conftest not loaded
        ar.free_slot(held[1])  # double free
    with pytest.raises(ValueError):  # allow-pytest.raises: CPU test, root conftest not loaded
        ar.free_slot(99999)
    v = ar.view(3)
    v[:4] = b"abcd"
    assert bytes(ar.view(3)[:4]) == b"abcd" and len(v) == 8192 and 3 * 8192 % 4096 == 0
    ar.close()
    with pytest.raises(ValueError):  # allow-pytest.raises: CPU test, root conftest not loaded
        T.SlotArena(1000, 4)  # slots are 4 KiB multiples


def test_u2_budget_rule_and_design_sizes():
    g = T.GiB
    assert T.arena_budget(96 * g, 400 * g) == 96 * g  # plenty of memory
    assert T.arena_budget(96 * g, 120 * g) == 64 * g  # 120 - 40 - 16
    assert T.arena_budget(96 * g, 50 * g) == 0 and T.arena_budget(96 * g, None) == 96 * g
    assert T.arena_budget(1, 56 * g) == 0
    nb, nh = T.plan_arenas(96 * g, 831488, 2621440)
    assert 103_000 <= nb <= 103_400 and 6_500 <= nh <= 6_600  # DESIGN: 103K blocks, 6,553 halo records
    assert T.BLOCK_PAYLOAD_BYTES == 829440 and T.TierConfig().block_slot_bytes == 831488
    assert T.read_mem_available() is None or T.read_mem_available() > 0


def test_u2_cgroup_headroom_ignores_reclaimable_page_cache_and_the_engine_reserve(tmp_path, monkeypatch):
    """a server that read 300 GB of weights has memory.current at the limit: the headroom counts anon + shmem, not the file cache; DSV41_TIER_ENGINE_GIB reserves the engine's growth"""
    g = T.GiB
    (tmp_path / "max").write_text(str(484 * g))
    (tmp_path / "cur").write_text(str(484 * g))  # the cap is full ...
    (tmp_path / "stat").write_text(
        f"anon {40 * g}\nfile {440 * g}\nshmem {4 * g}\nkernel {4 * g}\n"
    )  # ... of reclaimable file pages
    monkeypatch.setattr(
        T,
        "_cgroup_files",
        lambda: ((str(tmp_path / "max"), str(tmp_path / "cur"), str(tmp_path / "stat"), "file", "shmem"),),
    )
    assert T.read_cgroup_limit() == 484 * g
    assert T.read_cgroup_headroom() == 484 * g - (484 * g - 436 * g)  # current - (file - shmem) = 48 GiB used
    (tmp_path / "max").write_text("max")
    assert T.read_cgroup_limit() is None and T.read_cgroup_headroom() is None
    (tmp_path / "max").write_text(str(484 * g))
    monkeypatch.setattr(T, "read_mem_available", lambda: 900 * g)
    # engine reserve: cap 484 - engine 272 - 40 - 16 = 156 GiB room for a 96 GiB arena; a 334 GiB cap leaves 6 GiB
    cfg = T.TierConfig(enabled=True, host_dram_gib=96)
    t = T.TierStore(T.TierConfig(enabled=True, host_dram_gib=96, mem_engine_gib=272.0))
    assert t.fit.host_bytes == 96 * g and not t.disabled
    t.close()
    (tmp_path / "max").write_text(str(334 * g))
    t = T.TierStore(T.TierConfig(enabled=True, host_dram_gib=96, mem_engine_gib=272.0))
    assert t.fit.host_bytes == 46 * g and any(
        "does not fit" in w for w in t.warnings
    )  # 334 - 272 - 16 (no second 40 GiB reserve on a cap)
    t.close()
    t = T.TierStore(cfg)  # no engine reserve (default): the headroom today, 334 - 48 = 286 GiB
    assert t.fit.host_bytes == 96 * g
    t.close()


def test_u2_cap_budget_rule_cap_no_cap_both_too_small_and_the_logged_inputs(tmp_path, monkeypatch):
    """coordinator 12-26: with a container cap the arena is min(configured, cap - engine - 16 GiB slack) and min(.., host MemAvailable - 40 - 16): the 40 GiB reserve applies to host MemAvailable only (the cap is
    MemAvailable - 40 GiB already). The engine is the larger of DSV41_TIER_ENGINE_GIB and the cgroup anonymous memory measured at the time. The clipped line carries every input and the hours it holds.
    """
    g = T.GiB
    (tmp_path / "max").write_text(str(336 * g))
    (tmp_path / "cur").write_text(str(10 * g))
    (tmp_path / "stat").write_text(f"anon {5 * g}\nfile {0}\nshmem 0\n")
    monkeypatch.setattr(
        T,
        "_cgroup_files",
        lambda: ((str(tmp_path / "max"), str(tmp_path / "cur"), str(tmp_path / "stat"), "file", "shmem"),),
    )
    anon = [5 * g]
    monkeypatch.setattr(T, "read_cgroup_anon", lambda: anon[0])
    host = [900 * g]
    monkeypatch.setattr(T, "read_mem_available", lambda: host[0])

    def build(**kw):
        t = T.TierStore(T.TierConfig(enabled=True, host_dram_gib=96, mem_engine_gib=272.0, **kw))
        out = (t.fit.host_bytes, list(t.warnings), t.disabled)
        t.close()
        return out

    b, w, dis = build()  # cap 336: 336 - 272 - 16 = 48 GiB
    assert b == 48 * g and not dis
    assert (
        "container cap room 48.00 GiB" in w[0]
        and "cap 336.0 - engine 272.0 (estimate 272, anon now 5.0) - slack 16" in w[0]
    )
    assert "holds about" in w[0] and "retention_shortfall" in w[0]
    anon[0] = 290 * g  # measured above the estimate: the measure wins
    b, w, _ = build()
    assert b == 30 * g and "engine 290.0" in w[0]
    anon[0] = 5 * g
    host[0] = 100 * g  # both: host 100 - 40 - 16 = 44 < 48
    b, w, _ = build()
    assert b == 44 * g and "host MemAvailable 100.0 GiB - 40 reserve - 16 slack = 44.00 GiB" in w[0]
    host[0] = 900 * g
    (tmp_path / "max").write_text(
        str(280 * g)
    )  # cap too small: 280 - 272 - 16 < 0: no arena, the tier turns itself off
    b, w, dis = build()
    assert b == 0 and dis and any("smaller than one block slot" in x for x in w)
    (tmp_path / "max").write_text("max")  # no cap: the old rule on host MemAvailable
    host[0] = 100 * g
    b, w, _ = build()
    assert b == 44 * g and "container cap room" not in w[0]


# ===================================================================================================================================================================
# U3 TTL, pin, pressure
# ===================================================================================================================================================================
def test_u3_ttl_exact_expiry_and_sweep():
    t, c = mk()  # host ttl 100 s
    ds = chain(t, "x", 3)
    c.adv(99)
    assert t.lookup_chain(ds).depth == 3
    c.adv(2)
    assert t.lookup_chain(ds).depth == 0  # expired exactly after last_use + ttl, even before the sweep
    t.tick()
    s = t.stats()
    assert s["host_ttl_expire"] == 3 and s["entries"] == 0 and s["arena_bytes"] == 0
    t.close()


def test_u2_memory_guard_turns_the_tier_read_only_and_back(caplog):
    """the runtime memory guard (coordinator 12-26): the arena is sized from an estimate early in the boot and the engine grows after it; inside a cap, with less than ``mem_guard_gib`` of room left (non-reclaimable
    use) the tier admits no new block and serves hits as before, and it resumes 2 GiB above the threshold"""
    import logging

    g = T.GiB
    room = [20 * g]
    t = T.TierStore(
        cfg(mem_guard_gib=3.0), clock=Clock(), mem_available=BIG, mem_probe=lambda: (336 * g, 336 * g - room[0])
    )
    ds = chain(t, "x", 2)
    t.tick()
    assert not t.read_only and t.stats()["memguard_trips"] == 0
    room[0] = 2.5 * g  # inside the guard
    with caplog.at_level(logging.WARNING, logger=T.log.name):
        t.tick()
    assert t.read_only and t.stats()["read_only"] and t.stats()["memguard_trips"] == 1
    assert any("READ-ONLY" in r.getMessage() and "2.50 GiB" in r.getMessage() for r in caplog.records)
    assert not t.put_block(dg("y", 0), pay(dg("y", 0)), parent=None, idx=0)  # nothing new is admitted ...
    assert t.stats()["put_refused_memguard"] >= 1
    assert roundtrip(t, ds) == [pay(d) for d in ds]  # ... hits are served as before
    assert t.lookup_chain(ds).depth == 2
    room[0] = 4.0 * g  # above the guard but inside the hysteresis (guard + 2 GiB)
    t.tick()
    assert t.read_only
    room[0] = 5.5 * g
    t.tick()
    assert not t.read_only and t.stats()["memguard_trips"] == 1
    assert t.put_block(dg("y", 0), pay(dg("y", 0)), parent=None, idx=0)
    room[0] = 1 * g
    t.tick()
    assert t.read_only and t.stats()["memguard_trips"] == 2
    t.close()
    off = T.TierStore(cfg(mem_guard_gib=0), clock=Clock(), mem_available=BIG, mem_probe=lambda: (336 * g, 336 * g))
    off.tick()
    assert not off.read_only  # (0 = off)
    nocap = T.TierStore(cfg(), clock=Clock(), mem_available=BIG, mem_probe=lambda: None)
    nocap.tick()
    assert not nocap.read_only  # (no cap: no guard)
    off.close()
    nocap.close()


def test_u3_touch_refreshes_whole_chain_and_ancestors():
    t, c = mk()
    ds = chain(t, "x", 4)
    c.adv(80)
    assert t.touch_chain(ds[:2]) == 2  # a hit on block 1 also refreshes block 0
    t.touch([(K, ds[3])])  # a hit on the deepest refreshes all its ancestors
    c.adv(60)  # t=140: untouched would be dead
    assert t.lookup_chain(ds).depth == 4
    c.adv(41)
    assert t.lookup_chain(ds).depth == 0
    t.close()


def test_ttl_refresh_on_hit_flag():
    for refresh, alive in ((True, True), (False, False)):
        t, c = mk(ttl_refresh_on_hit=refresh)
        ds = chain(t, "x", 2)
        c.adv(80)
        t.touch_chain(ds)
        c.adv(60)
        assert (t.lookup_chain(ds).depth == 2) is alive
        t.close()


def test_u3_pin_never_evicted_before_deadline_under_pressure():
    t, c = mk(host_block_slots=8, pin_cap=8)
    pinned = chain(t, "pin", 3)
    assert t.pin(pinned[-1], ttl_s=500) == 3
    for i in range(60):  # flood: 20x the arena
        c.adv(0.1)
        t.put_block(dg("f", i), pay(dg("f", i)))
    assert t.lookup_chain(pinned).depth == 3  # all three survived
    c.adv(150)  # beyond the host window (100 s) but within the pin
    t.tick()
    assert t.lookup_chain(pinned).depth == 3
    c.adv(400)  # pin over
    t.tick()
    assert t.lookup_chain(pinned).depth == 0
    t.close()


def test_u3_pin_cap_refusal_and_classes():
    t, c = mk(pin_cap=4, pin_class_caps={2: 2})
    a, b_ = chain(t, "a", 3), chain(t, "b", 3)
    assert t.pin(a[-1]) == 3 and t.pinned_blocks() == 3
    assert t.pin(b_[-1]) == 0 and t.stats()["pin_refused"] == 1  # 3 more would exceed 4: pins nothing
    assert t.pinned_blocks() == 3 and not any(t._index[(K, d)].pin_until for d in b_)
    assert t.pin(b_[0], pin_class=2) == 1  # class 2 has cap 2
    assert t.pin(b_[1], pin_class=2) == 0  # needs b_[0] (already pinned) + b_[1]: total 5 > 4
    t.unpin(a)
    assert t.pinned_blocks() == 1
    assert t.pin(b_[1], pin_class=2) == 2  # now fits: classes 2 holds 2
    assert t.pin(b_[2], pin_class=2) == 0  # class cap 2 exceeded
    assert t.pin(dg("nope")) == 0
    t.close()


def test_u3_capacity_pressure_drops_oldest_and_counts_shortfall():
    t, c = mk(host_block_slots=4, host_halo_slots=2)
    old = [dg("o", i) for i in range(4)]
    for d in old:
        t.put_block(d, pay(d))
        c.adv(1)
    t.put_block(dg("new"), pay(dg("new")))  # arena full: the oldest block goes although younger than the 100 s window
    s = t.stats()
    assert not t.has(K, old[0]) and all(t.has(K, d) for d in old[1:]) and t.has(K, dg("new"))
    assert s["host_evict"] == 1 and s["retention_shortfall"] == 1 and s["host_evict_young"] == 1
    c.adv(500)
    t.put_block(dg("n2"), pay(dg("n2")))  # the victim is past its window: an eviction, not a shortfall
    assert t.stats()["retention_shortfall"] == 1
    t.close()


def test_admission_filter_min_prefix_tokens():
    t, _ = mk(min_prefix_tokens=2048)
    assert t.put_block(dg("s"), pay(dg("s")), prompt_tokens=1000) is False  # short prompt: not admitted
    assert t.put_block(dg("l"), pay(dg("l")), prompt_tokens=4096) is True
    assert t.put_block(dg("u"), pay(dg("u"))) is True  # unknown length is admitted
    pd = dg("p")
    assert t.put_block(pd, pay(pd), prompt_tokens=10, pin_until=float("inf")) is True  # pinned puts bypass the filter
    assert t.stats()["put_refused_admit"] == 1
    t.close()


# ===================================================================================================================================================================
# eviction policies: leaf first, pluggable, cost aware
# ===================================================================================================================================================================
def _evict_scenario(policy):
    t, c = mk(host_block_slots=4, host_policy=policy)
    p, ch = dg("p"), dg("c")
    t.put_block(p, pay(p), idx=0)
    t.put_block(ch, pay(ch), parent=p, idx=1)
    x1, x2 = dg("x1"), dg("x2")
    t.put_block(x1, pay(x1), idx=0)
    t.put_block(x2, pay(x2), idx=0)
    # white-box: make the parent the least recently used block of the arena while its child is live
    t._hlru_k.move_to_end((K, x1))
    t._hlru_k.move_to_end((K, x2))
    t._hlru_k.move_to_end((K, ch))
    assert next(iter(t._hlru_k)) == (K, p)
    t.put_block(dg("y"), pay(dg("y")), idx=0)
    return t, p, ch


def test_leaf_first_parent_never_evicted_before_live_child():
    t, p, ch = _evict_scenario("lru_leaf")
    assert t.has(K, p) and t.has(K, ch)  # the oldest block is the parent of a live child: skipped
    assert not t.has(K, dg("x1"))  # the oldest leaf went instead
    t.close()
    t, p, ch = _evict_scenario(
        "lru"
    )  # plain LRU takes the parent; its descendant goes with it (never reachable without its parent)
    assert not t.has(K, p) and not t.has(K, ch)
    t.close()


def test_leaf_first_invariant_under_random_pressure():
    rng = random.Random(7)
    for pol in ("lru_leaf", "cost", "lru"):
        t, c = mk(host_block_slots=10, host_halo_slots=4, host_policy=pol)
        chains = {}
        for step in range(400):
            c.adv(rng.random())
            n = rng.randrange(6)
            name = f"c{rng.randrange(12)}"
            ds = chains.setdefault(name, [dg(name, i) for i in range(5)])
            k = rng.randrange(5)
            if rng.random() < 0.7:
                for i in range(k + 1):
                    if not t.has(K, ds[i]):
                        t.put_block(ds[i], pay(ds[i]), parent=ds[i - 1] if i else None, idx=i)
            else:
                t.touch_chain(ds[: k + 1])
            with t._lock:
                for e in t._index.values():
                    if e.kind == K and e.parent and not e.orphan:
                        assert (K, e.parent) in t._index, (pol, "child without its parent")
                    if e.kind == K:
                        assert e.hchild == sum(1 for d in e.children if t._index[(K, d)].host_slot >= 0)
                assert t._bk.used == sum(1 for e in t._index.values() if e.kind == K and e.host_slot >= 0)
        t.close()


def test_cost_aware_policy_scores_and_is_pluggable():
    pol = T.CostAwarePolicy(half_life_s=100)
    deep_hot = T.VictimInfo(key=1, depth_tokens=8192, size=100, age_s=1, hits=5)
    shallow_cold = T.VictimInfo(key=2, depth_tokens=512, size=100, age_s=500, hits=0)
    pinned = T.VictimInfo(key=3, depth_tokens=512, size=100, age_s=500, hits=0, pin_class=1)
    big = T.VictimInfo(key=4, depth_tokens=512, size=10000, age_s=1, hits=0)
    assert pol.select([deep_hot, shallow_cold, pinned, big], 0) == 3  # big and shallow: least recompute saved per byte
    assert pol.select([deep_hot, pinned, shallow_cold], 0) == 2
    assert pol.select([], 0) == -1

    class Newest(T.EvictionPolicy):  # a custom picker: evict the NEWEST candidate
        name, leaf_first, sample = "newest", True, 8

        def select(self, cands, now):
            return len(cands) - 1

    t, c = mk(host_block_slots=3, host_policy=Newest())
    ds = [dg("n", i) for i in range(3)]
    for d in ds:
        t.put_block(d, pay(d))
        c.adv(1)
    t.put_block(dg("z"), pay(dg("z")))
    assert not t.has(K, ds[2]) and t.has(K, ds[0]) and t.has(K, ds[1])
    t.close()


def test_cost_policy_leaf_first_switch():
    for leaf_first, child_alive in ((True, True), (False, False)):
        t, c = mk(host_block_slots=3, host_policy=T.CostAwarePolicy(leaf_first=leaf_first))
        p, ch, o = dg("p"), dg("ch"), dg("o")
        t.put_block(p, pay(p), idx=0)
        t.put_block(ch, pay(ch), parent=p, idx=7)  # deep: valuable
        t.put_block(o, pay(o), idx=3)
        t.touch([(K, ch), (K, o)])
        t.put_block(dg("y"), pay(dg("y")), idx=0)  # pressure: the shallow parent scores lowest
        assert t.has(K, ch) is child_alive and t.has(K, p) is child_alive
        t.close()


def test_device_victim_picker():
    t, _ = mk(device_policy="lru_leaf")
    persisted = dg("hp")
    t.put_block(persisted, pay(persisted))
    cands = [
        T.VictimInfo(key="a" * 64, pin_class=1),  # pinned: never offered
        T.VictimInfo(key="b" * 64, has_children=True),  # parent of a live block: skipped (leaf first)
        T.VictimInfo(key="c" * 64),
        T.VictimInfo(key=persisted),  # the tier holds it: a free demotion, preferred
    ]
    assert t.pick_device_victim(cands) == 3
    cands[3] = T.VictimInfo(key="d" * 64)
    assert t.pick_device_victim(cands) == 2
    assert t.pick_device_victim([T.VictimInfo(key="e", pin_class=2)]) == -1
    assert t.persisted(persisted) and not t.persisted("0" * 64)
    t.close()


# ===================================================================================================================================================================
# U4 randomized model check
# ===================================================================================================================================================================
def test_u4_random_ops_match_reference_model():
    rng = random.Random(3)
    t, c = mk(host_block_slots=512, host_halo_slots=64)
    ref = {}  # digest -> last_use (ttl semantics with propagation to ancestors)
    chains = {n: [dg(n, i) for i in range(6)] for n in "abcdefgh"}
    for step in range(1500):
        op = rng.random()
        if op < 0.35:
            n, k = rng.choice("abcdefgh"), rng.randrange(6)
            ds = chains[n]
            for i in range(k + 1):
                if t.lookup_chain(ds[i : i + 1]).depth == 0:
                    t.put_block(ds[i], pay(ds[i]), parent=ds[i - 1] if i else None, idx=i)
                    ref[ds[i]] = c.t
                    for j in range(i):
                        if ds[j] in ref:
                            ref[ds[j]] = c.t
        elif op < 0.6:
            n, k = rng.choice("abcdefgh"), rng.randrange(6)
            ds = chains[n][: k + 1]
            t.touch_chain(ds)
            for d in ds:
                if d in ref and c.t <= ref[d] + 100:
                    ref[d] = c.t
        elif op < 0.9:
            c.adv(rng.random() * 40)
        else:
            t.tick()
        for n in "abcdefgh":
            for d in chains[n]:
                alive = d in ref and c.t <= ref[d] + 100
                assert t.has(K, d) == alive, (step, d[:6], c.t - ref.get(d, 0))
    t.tick()
    with t._lock:
        live = [e for e in t._index.values() if e.kind == K]
        assert t._bk.used == len(live) == len(t._hlru_k)
    t.close()


# ===================================================================================================================================================================
# U5 SSD codec, crash safety, restart
# ===================================================================================================================================================================
def _write_all(t, c, dt=11):
    c.adv(dt)
    t.tick()
    assert t.drain(10)


def test_u5_write_behind_delay_and_file_format(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "w", 3, halos={2})
    c.adv(5)
    t.tick()
    t.drain()
    assert files(tmp_path) == []  # nothing before ssd_delay_s
    _write_all(t, c, 6)
    fs = files(tmp_path)
    assert len(fs) == 4 and all(f.endswith((".blk", ".ha")) for f in fs)
    for f in fs:
        assert os.stat(f).st_mode & 0o777 == 0o600 and os.stat(f).st_size == 4096 + (
            8192 if f.endswith(".blk") else 4096
        )
    assert os.stat(os.path.dirname(os.path.dirname(fs[0]))).st_mode & 0o777 == 0o700
    s = t.stats()
    assert s["ssd_write_ok"] == 4 and s["ssd_entries"] == 4 and s["ssd_bytes"] == sum(os.stat(f).st_size for f in fs)
    assert not any(f.endswith(".tmp") for f in fs)
    t.close()


def test_short_lived_branch_never_hits_ssd(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "s", 2)
    c.adv(5)
    t.wipe()
    _write_all(t, c, 20)
    assert files(tmp_path) == [] and t.stats()["entries"] == 0
    t.close()


def test_u5_restart_rebuilds_the_index_and_serves_from_ssd(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "r", 4, halos={1, 3})
    t.touch_chain(ds[:3])
    other = chain(t, "o", 2)
    pinned = chain(t, "p", 2)
    assert t.pin(pinned[-1], ttl_s=900) == 2
    c.adv(11)
    t.touch_chain(ds[:2])
    assert t.flush_ssd(10)
    t.tick()
    before = {k: (e.parent, e.idx, e.tip, e.pin_until > 0) for k, e in t._index.items()}
    t.close()
    t2 = T.TierStore(cfg(tmp_path), clock=c, mem_available=BIG)  # a restarted server: empty DRAM, same directory
    assert t2.ready() is False
    n = t2.scan()
    assert t2.ready() and n == len(before)
    after = {k: (e.parent, e.idx, e.tip, e.pin_until > 0) for k, e in t2._index.items()}
    assert after == before  # digests, parents, positions, tip flags, pins
    assert all(e.host_slot < 0 and e.ssd == T._SSD_READY for e in t2._index.values())
    assert t2.lookup_chain(ds).tiers == ["ssd"] * 4
    assert roundtrip(t2, ds) == [pay(d) for d in ds]  # promoted from SSD, byte exact
    assert t2.stats()["hit_ssd"] == 4 and t2.lookup_chain(ds).tiers == ["host"] * 4
    ls = t2.acquire([(A, ds[1])])
    assert bytes(ls[0].view) == pay(ds[1] + "a", HP)
    ls[0].release()
    assert t2.pinned_blocks() == 2 and t2._index[(K, pinned[1])].pin_until == pytest.approx(c.t + 900 - 11, abs=1)
    t2.close()


def test_restart_restores_last_use_from_mtime_and_expires_old_entries(tmp_path):
    t, c = mk(tmp_path, ssd_retention_h=300 / 3600)
    old = chain(t, "old", 2)
    c.adv(11)
    new = chain(t, "new", 2)
    assert t.flush_ssd(10)
    t.close()
    c.adv(295)  # old is 306 s old, new 295 s: the 300 s SSD window kills only old
    t2 = T.TierStore(cfg(tmp_path, ssd_retention_h=300 / 3600), clock=c, mem_available=BIG)
    t2.scan()
    assert t2.lookup_chain(old).depth == 0 and t2.lookup_chain(new).depth == 2
    assert t2.stats()["scan_dropped_expired"] == 2
    assert not any(os.path.basename(f).startswith(old[0][:8]) for f in files(tmp_path))
    t2.close()


def test_u5_torn_corrupt_foreign_and_tmp_files_at_scan(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "t", 4)
    assert t.flush_ssd(10)
    root = t._ssd_root
    t.close()
    p = lambda d: os.path.join(root, d[:2], d + ".blk")  # noqa: E731
    with open(p(ds[3]), "r+b") as f:  # torn: truncated payload
        f.truncate(4096 + 100)
    with open(p(ds[2]), "r+b") as f:  # flipped bit inside the header
        f.seek(40)
        b = f.read(1)
        f.seek(40)
        f.write(bytes([b[0] ^ 1]))
    open(os.path.join(root, ds[0][:2], "dead.blk.1.2.tmp"), "wb").write(b"half")  # kill -9 during a write
    t2 = T.TierStore(cfg(tmp_path), clock=c, mem_available=BIG)
    t2.scan()
    s = t2.stats()
    assert s["scan_dropped_corrupt"] == 2 and s["scan_tmp_removed"] == 1
    assert t2.lookup_chain(ds).depth == 2  # blocks 0 and 1 survive; 2 and 3 are gone
    assert not os.path.exists(p(ds[2])) and not os.path.exists(p(ds[3]))
    t2.close()


def _patch_header_version(path, version):
    raw = bytearray(open(path, "rb").read(4096))
    n = T._HDR.size
    struct.pack_into("<I", raw, 8, version)
    struct.pack_into("<I", raw, n, zlib.crc32(bytes(raw[:n])) & 0xFFFFFFFF)
    with open(path, "r+b") as f:
        f.write(raw)


def test_version_mismatch_is_dropped_not_restored(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "v", 2)
    assert t.flush_ssd(10)
    root = t._ssd_root
    t.close()
    _patch_header_version(os.path.join(root, ds[1][:2], ds[1] + ".blk"), T.FORMAT_VERSION + 1)
    t2 = T.TierStore(cfg(tmp_path), clock=c, mem_available=BIG)
    t2.scan()
    assert t2.lookup_chain(ds).depth == 1 and t2.stats()["scan_dropped_version"] == 1
    t2.close()


def test_model_fingerprint_and_layout_change_never_restores(tmp_path):
    t, c = mk(tmp_path, fingerprint=T.model_fingerprint(ckpt="1214", build="a"))
    ds = chain(t, "m", 3)
    assert t.flush_ssd(10)
    t.close()
    for kw in (
        dict(fingerprint=T.model_fingerprint(ckpt="1214", build="b")),
        dict(block_payload_bytes=BP - 100),
        dict(chunk_tokens=256),
    ):
        t2 = T.TierStore(
            cfg(tmp_path, **{"fingerprint": T.model_fingerprint(ckpt="1214", build="a"), **kw}),
            clock=c,
            mem_available=BIG,
        )
        t2.scan()
        assert t2.lookup_chain(ds).depth == 0, kw
        t2.close()
    assert len(files(tmp_path)) == 3  # a foreign fingerprint is not deleted (young); the right one still restores
    t3 = T.TierStore(cfg(tmp_path, fingerprint=T.model_fingerprint(ckpt="1214", build="a")), clock=c, mem_available=BIG)
    t3.scan()
    assert t3.lookup_chain(ds).depth == 3
    t3.close()
    c.adv(25 * 3600)  # foreign files older than foreign_max_age_h are removed at scan
    t4 = T.TierStore(cfg(tmp_path, fingerprint="other"), clock=c, mem_available=BIG)
    t4.scan()
    assert files(tmp_path) == [] or all(t4._ssd_root not in f for f in files(tmp_path))
    t4.close()


def test_header_fingerprint_check_beats_a_copied_file(tmp_path):
    """a file moved into another fingerprint's directory still carries its own fingerprint: dropped"""
    t, c = mk(tmp_path, fingerprint="aaaa")
    ds = chain(t, "cp", 1)
    assert t.flush_ssd(10)
    src_root = t._ssd_root
    t.close()
    t2 = T.TierStore(cfg(tmp_path, fingerprint="bbbb"), clock=c, mem_available=BIG)
    dst = os.path.join(t2._ssd_root, ds[0][:2])
    os.makedirs(dst, exist_ok=True)
    os.replace(os.path.join(src_root, ds[0][:2], ds[0] + ".blk"), os.path.join(dst, ds[0] + ".blk"))
    t2.scan()
    assert t2.lookup_chain(ds).depth == 0 and t2.stats()["scan_dropped_foreign"] == 1
    t2.close()


def test_u5_payload_corruption_is_a_miss_and_the_file_is_removed(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "k", 3)
    assert t.flush_ssd(10)
    t.close()
    t2 = T.TierStore(cfg(tmp_path), clock=c, mem_available=BIG)
    t2.scan()
    f = os.path.join(t2._ssd_root, ds[1][:2], ds[1] + ".blk")
    with open(f, "r+b") as fh:  # one flipped bit in the payload
        fh.seek(4096 + 123)
        b = fh.read(1)
        fh.seek(4096 + 123)
        fh.write(bytes([b[0] ^ 0x10]))
    ls = t2.acquire([(K, d) for d in ds])
    assert len(ls) == 1 and bytes(ls[0].view) == pay(ds[0])  # the chain stops before the corrupt block
    ls[0].release()
    s = t2.stats()
    assert s["ssd_corrupt"] == 1 and s["promote_fail"] == 1 and not os.path.exists(f)
    assert t2.lookup_chain(ds).depth == 1  # the corrupt block and its descendant are gone
    assert t2.stats()["internal_errors"] == 0
    t2.close()


def test_every_checksum_algorithm_roundtrips(tmp_path):
    names = [T._ALGO_NAME[a] for a in sorted(T.available_algos())]
    assert "crc32" in names
    for algo in names:
        sub = tmp_path / algo
        sub.mkdir()
        t, c = mk(sub, checksum=algo)
        ds = chain(t, "a" + algo, 2)
        assert t.flush_ssd(10)
        t.close()
        t2 = T.TierStore(
            cfg(sub, checksum="crc32"), clock=c, mem_available=BIG
        )  # written with one algo, read by another configuration
        t2.scan()
        assert roundtrip(t2, ds) == [pay(d) for d in ds]
        t2.close()


def test_host_verify_detects_arena_bit_flip():
    t, _ = mk(verify=True)
    d = dg("v")
    t.put_block(d, pay(d))
    assert roundtrip(t, [d]) == [pay(d)]
    slot = t._index[(K, d)].host_slot
    t._bk.view(slot)[5] ^= 0xFF
    assert t.acquire([(K, d)]) == [] and not t.has(K, d) and t.stats()["ssd_corrupt"] == 1
    t.close()


def test_u5_disk_full_pauses_writes_keeps_host_and_recovers(tmp_path):
    io = FaultIO()
    t, c = mk(tmp_path, io=io, ssd_retry_s=100, host_retention_h=1.0)
    ds = chain(t, "df", 3)
    io.write_exc = OSError(errno.ENOSPC, "No space left on device")
    io.partial = True
    _write_all(t, c)
    s = t.stats()
    assert s["ssd_write_err"] >= 1 and s["ssd_full"] >= 1 and s["ssd_entries"] == 0
    assert files(tmp_path) == []  # the torn temp file is removed, no final file
    assert roundtrip(t, ds) == [pay(d) for d in ds]  # host tier unaffected
    n_writes = io.writes
    c.adv(10)
    t.tick()
    t.drain()
    assert io.writes == n_writes  # paused for ssd_retry_s: no hammering of a full disk
    io.write_exc = None
    c.adv(101)
    t.tick()
    t.drain()
    c.adv(101)
    t.tick()
    t.drain()
    assert t.stats()["ssd_entries"] >= 1 and t.stats()["internal_errors"] == 0
    t.close()


def test_free_space_reserve_blocks_writes(tmp_path):
    io = FaultIO()
    t, c = mk(tmp_path, io=io)
    io.free = 1000  # the disk fills up after start: below one file
    chain(t, "fs", 2)
    _write_all(t, c)
    assert t.stats()["ssd_entries"] == 0 and t.stats()["ssd_full"] >= 1
    t.close()


def test_permission_errors_degrade_to_miss(tmp_path):
    io = FaultIO()
    t, c = mk(tmp_path, io=io)
    ds = chain(t, "pe", 2)
    io.write_exc = PermissionError(errno.EACCES, "denied")
    _write_all(t, c)
    assert t.stats()["ssd_write_err"] >= 1 and roundtrip(t, ds) == [pay(d) for d in ds]
    io.write_exc = None
    t.close()
    # read side: an SSD-only entry whose file cannot be read is a miss, counted, not an exception
    t, c = mk(tmp_path, io=io, ssd_retry_s=0)
    ds = chain(t, "pr", 2)
    assert t.flush_ssd(10)
    for d in ds:
        t._clear_host(t._index[(K, d)])  # demote both to SSD only
    io.read_exc = PermissionError(errno.EACCES, "denied")
    assert t.acquire([(K, d) for d in ds]) == []
    assert t.stats()["ssd_read_err"] >= 1 and t.stats()["internal_errors"] == 0
    t.close()


def test_unusable_ssd_path_turns_ssd_off_host_continues(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    t = T.TierStore(cfg(None, ssd_path=str(blocker / "sub")), clock=Clock(), mem_available=BIG)
    assert not t._ssd_on and any("unusable" in w for w in t.warnings)
    assert t.put_block(dg("a"), pay(dg("a"))) and t.has(K, dg("a"))
    t.close()


def test_ssd_budget_evicts_oldest_on_ssd(tmp_path):
    per = 4096 + 8192
    t, c = mk(tmp_path, ssd_gib=(3.5 * per) / T.GiB, host_block_slots=32)
    ds = []
    for i in range(6):
        d = dg("b", i)
        t.put_block(d, pay(d))
        c.adv(1)
        ds.append(d)
    _write_all(t, c, 11)
    s = t.stats()
    assert s["ssd_bytes"] <= 3.5 * per and s["ssd_entries"] == 3 and s["ssd_evict"] >= 3
    assert sum(os.stat(f).st_size for f in files(tmp_path)) == s["ssd_bytes"]
    t.close()


def test_ssd_ttl_expiry_removes_files_and_lasts_longer_than_host(tmp_path):
    t, c = mk(tmp_path, host_retention_h=100 / 3600, ssd_retention_h=2.0)
    ds = chain(t, "e", 2)
    _write_all(t, c, 11)
    c.adv(150)  # host window (100 s) over
    t.tick()
    assert t.lookup_chain(ds).tiers == ["ssd", "ssd"] and t.stats()["host_ttl_expire"] == 2
    assert t._bk.used == 0 and roundtrip(t, ds) == [pay(d) for d in ds]  # still restorable from SSD
    c.adv(2 * 3600 + 1)
    t.tick()
    assert t.lookup_chain(ds).depth == 0 and files(tmp_path) == [] and t.stats()["ssd_ttl_expire"] >= 2
    t.close()


def test_long_ssd_retention_has_no_hard_cap(tmp_path):
    t, c = mk(tmp_path, ssd_retention_h=72.0)
    ds = chain(t, "l", 1)
    _write_all(t, c)
    c.adv(71 * 3600)
    t.tick()
    assert t.has(K, ds[0])
    c.adv(2 * 3600)
    t.tick()
    assert not t.has(K, ds[0])
    t.close()


def test_pin_survives_restart_via_sidecar_and_pinned_write_has_no_delay(tmp_path):
    t, c = mk(tmp_path, ssd_delay_s=1000)
    ds = chain(t, "pp", 2, pin=float("inf"))
    t.tick()
    t.drain()
    assert len(files(tmp_path)) >= 2  # pinned entries are written at once
    t.tick()
    assert any(f.endswith(".pin") for f in files(tmp_path))
    t.close()
    t2 = T.TierStore(cfg(tmp_path, ssd_delay_s=1000), clock=c, mem_available=BIG)
    t2.scan()
    assert t2.pinned_blocks() == 2
    c.adv(10 * 3600)
    t2.tick()
    assert t2.lookup_chain(ds).depth == 2  # pinned: outlives the 1000 s SSD window
    t2.close()


def test_pins_over_cap_after_restart_are_dropped(tmp_path):
    t, c = mk(tmp_path, pin_cap=8)
    for n in "abcd":
        chain(t, n, 2, pin=float("inf"))
    t.tick()
    t.drain()
    t.tick()
    t.close()
    t2 = T.TierStore(cfg(tmp_path, pin_cap=3), clock=c, mem_available=BIG)
    t2.scan()
    assert t2.pinned_blocks() <= 3 and t2.stats()["entries"] == 8
    t2.close()


# ===================================================================================================================================================================
# U6 restore planner == apc_paged._lookup_row
# ===================================================================================================================================================================
def test_u6_plan_restore_equals_lookup_row_on_the_same_data():
    _load("apc_paged_for_tier_test", "../tt/apc_paged.py")
    AP = sys.modules["apc_paged_for_tier_test"]
    rng = random.Random(11)
    C = 512
    ntrials = 0
    for trial in range(300):
        idx = AP.BlockIndex(rows=1, users_per_row=2, pages_per_row=400, halo_a=16, halo_b=8, key_slots=64, zone=2560)
        assert idx.hit_fits is None
        nblocks = rng.randrange(1, 14)
        toks = [rng.randrange(1, 10**6) for _ in range(nblocks * C + rng.randrange(0, C))]
        ds = AP.chain_digests(toks)
        n = len(toks)
        row = idx._rows[0]
        t, _ = mk(host_block_slots=64, host_halo_slots=64)
        depth = rng.randrange(0, len(ds) + 1)
        p0 = AP.zone_start(n, 2560)
        halos = {}
        for i, d in enumerate(ds[:depth]):
            blk = AP._Block(i, 0, i, d, ds[i - 1] if i else None, [], -1)
            blk.state = "live"
            has_a = rng.random() < 0.6
            has_b = rng.random() < 0.5
            bz = rng.choice([p0 - 512, p0, p0 + 512, p0 + 1024, T.BZ_NONE])
            blk.halo_a = 1 if has_a else -1
            blk.halo_b = 1 if has_b else -1
            if has_b:
                blk.b_zone = bz
            row.blocks[d] = blk
            t.put_block(d, pay(d), parent=ds[i - 1] if i else None, idx=i)
            if has_a:
                t.put_halo(A, d, pay(d, HP))
            if has_b:
                t.put_halo(B, d, pay(d, HP), b_zone=bz)
            halos[i + 1] = (has_a, has_b, bz)
        max_hit = rng.choice([None, None, rng.randrange(0, n + 1)])
        want, _ = idx._lookup_row(0, ds, n, max_hit)
        plan = t.plan_restore(ds, n, max_hit=max_hit, margin=idx.margin, zone=idx.zone)
        assert (plan.hit_tokens if plan else 0) == want, (trial, n, depth, max_hit)
        if plan:
            ntrials += 1
            k = plan.hit_blocks
            assert [x for x in plan.fetch if x[0] == K] == [(K, d) for d in ds[:k]]
            assert plan.fetch[len(ds[:k])] == (A, ds[k - 1])
            assert ((B, ds[k - 1]) in plan.fetch) == (plan.hit_tokens > p0)
            # partial restore: with the first j blocks (and their halos) resident on the device only the rest is fetched, same hit
            j = rng.randrange(0, k + 1)
            p2 = t.plan_restore(
                ds,
                n,
                max_hit=max_hit,
                margin=idx.margin,
                zone=idx.zone,
                device_depth=j,
                device_halos={i: halos[i] for i in range(1, j + 1)},
            )
            assert p2 is None or p2.hit_tokens == plan.hit_tokens  # (a gain rule is not applied here)
            if p2 is not None:
                assert [x for x in p2.fetch if x[0] == K] == [(K, d) for d in ds[j:k]]
            # gain rule
            assert (
                t.plan_restore(
                    ds, n, max_hit=max_hit, margin=idx.margin, zone=idx.zone, device_hit_tokens=plan.hit_tokens
                )
                is None
            )
            assert (
                t.plan_restore(
                    ds,
                    n,
                    max_hit=max_hit,
                    margin=idx.margin,
                    zone=idx.zone,
                    device_hit_tokens=plan.hit_tokens - 512,
                    min_gain=512,
                )
                is not None
            )
            assert (
                t.plan_restore(
                    ds,
                    n,
                    max_hit=max_hit,
                    margin=idx.margin,
                    zone=idx.zone,
                    device_hit_tokens=plan.hit_tokens - 512,
                    min_gain=1024,
                )
                is None
            )
        t.close()
    assert ntrials > 50  # the random data produced real hits, not only misses


def test_plan_restore_reports_tiers_and_ssd_keys(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "pl", 4, halos={3})
    assert t.put_halo(A, ds[3], pay("x", HP))
    _write_all(t, c, 11)
    t._clear_host(t._index[(K, ds[1])])
    plan = t.plan_restore(ds, 4 * 512 + 128 + 10, zone=0)
    assert (
        plan.hit_tokens == 2048
        and plan.tiers[(K, ds[1])] == "ssd"
        and (K, ds[1]) in plan.ssd_keys
        and plan.tiers[(K, ds[0])] == "host"
    )
    assert t.prefetch(plan.ssd_keys, epoch=plan.epoch) == 1
    t.close()


# ===================================================================================================================================================================
# device interface: demotion / restore with the fake device
# ===================================================================================================================================================================
def test_demote_then_restore_roundtrip_with_fake_device(tmp_path):
    t, c = mk(tmp_path)
    dev = T.FakeDeviceIO()
    ds = [dg("dv", i) for i in range(4)]
    for d in ds:
        dev.blocks[d] = pay(d)
    dev.halos[(A, ds[3])] = pay("ha", HP)
    for i, d in enumerate(ds):
        assert t.demote_block(dev, d, parent=ds[i - 1] if i else None, idx=i, tip=i == 3) is True
        assert t.persisted(d)
    assert t.demote_halo(dev, A, ds[3]) is True
    dev.blocks.clear()
    dev.halos.clear()  # the device evicted everything
    plan = t.plan_restore(ds, 4 * 512 + 200, zone=0)
    res = t.restore(dev, plan)
    assert res.ok and res.blocks == 4 and res.halos == 1
    assert [dev.blocks[d] for d in ds] == [pay(d) for d in ds] and dev.halos[(A, ds[3])] == pay("ha", HP)
    assert all(e.refs == 0 for e in t._index.values())  # leases released


def test_device_failures_are_misses_never_exceptions():
    t, _ = mk()
    dev = T.FakeDeviceIO()
    d = dg("bad")
    assert t.demote_block(dev, d) is False  # the device does not have it
    dev.blocks[d] = pay(d)
    dev.raise_on.add("read_block")
    assert t.demote_block(dev, d) is False
    dev.raise_on.clear()
    assert t.demote_block(dev, d) is True
    ds = [dg("w", i) for i in range(3)]
    for i, x in enumerate(ds):
        t.put_block(x, pay(x), parent=ds[i - 1] if i else None, idx=i)
        t.put_halo(A, x, pay("h", HP))
    plan = t.plan_restore(ds, 3 * 512 + 200, zone=0)
    dev.fail_writes.add(ds[1])
    r = t.restore(dev, plan)
    assert r.ok is False and r.blocks == 1 and r.failed == (K, ds[1])
    dev.fail_writes.clear()
    dev.raise_on.add("write_block")
    assert t.restore(dev, plan).ok is False
    assert all(e.refs == 0 for e in t._index.values())
    assert t.stats()["demote_fail"] == 2 and t.stats()["internal_errors"] == 0
    t.close()


def test_restore_after_wipe_is_refused_by_epoch():
    t, _ = mk()
    ds = chain(t, "ew", 3, halos={2})
    plan = t.plan_restore(ds, 3 * 512 + 200, zone=0)
    assert plan is not None
    t.wipe()
    assert t.acquire(plan.fetch, epoch=plan.epoch) == []
    dev = T.FakeDeviceIO()
    assert t.restore(dev, plan).ok is False and dev.blocks == {}
    t.close()


# ===================================================================================================================================================================
# wipe race, leases
# ===================================================================================================================================================================
def test_wipe_drops_everything_files_included_and_invalidates_reservations(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "wp", 3, halos={2})
    _write_all(t, c)
    assert files(tmp_path)
    r = t.reserve_block(dg("pending"), idx=0)
    assert r is not None
    r.view[:] = pay("pending")
    n = t.wipe()
    assert n == 4 and t.stats()["entries"] == 0 and t._bk.used == 1  # only the reservation still holds a slot
    assert files(tmp_path) == [] and t.lookup_chain(ds).depth == 0 and t.stats()["ssd_bytes"] == 0
    assert (
        r.commit() is False and t.stats()["put_refused_epoch"] == 1 and not t.has(K, dg("pending"))
    )  # a commit racing the wipe is dropped
    assert t._bk.used == 0
    t.close()


def test_wipe_during_an_inflight_ssd_write(tmp_path):
    io = FaultIO()
    io.gate, io.started = threading.Event(), threading.Event()
    t, c = mk(tmp_path, io=io)
    ds = chain(t, "ww", 2)
    c.adv(11)
    t.tick()
    assert io.started.wait(5)
    t.wipe()  # the write is mid-flight
    io.gate.set()
    assert t.drain(10)
    t.tick()
    assert files(tmp_path) == [] and t.stats()["entries"] == 0 and t._bk.used == 0 and t.stats()["ssd_entries"] == 0
    assert t.stats()["ssd_write_cancelled"] >= 1 and t._ssd_reserved == 0
    t.close()


def test_wipe_during_promotion_read(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "wr", 2)
    assert t.flush_ssd(10)
    for d in ds:
        t._clear_host(t._index[(K, d)])
    gate = threading.Event()
    orig = t._io.read_payload

    def slow(path, dst, offset=T.PAGE_BYTES):
        gate.wait(10)
        return orig(path, dst, offset)

    t._io.read_payload = slow
    out = []
    th = threading.Thread(target=lambda: out.append(t.acquire([(K, d) for d in ds])))
    th.start()
    time.sleep(0.2)
    t.wipe()
    gate.set()
    th.join(10)
    deadline = time.time() + 5
    while t._bk.used and time.time() < deadline:  # the other read of the pair is still finishing on the pool
        time.sleep(0.01)
    assert (
        out == [[]] and t._bk.used == 0 and t.stats()["entries"] == 0
    )  # the late read is discarded, its slot returned
    t.close()


def test_lease_pins_entry_during_pressure_and_wipe_keeps_bytes_until_release():
    t, c = mk(host_block_slots=4)
    ds = chain(t, "ls", 2)
    ls = t.acquire([(K, d) for d in ds])
    assert len(ls) == 2
    for i in range(20):
        t.put_block(dg("f", i), pay(dg("f", i)))
        c.adv(0.01)
    assert t.has(K, ds[0]) and t.has(K, ds[1])  # leased: not evictable
    assert bytes(ls[0].view) == pay(ds[0])
    t.wipe()
    assert not ls[0].valid and bytes(ls[0].view) == pay(ds[0])  # readable, flagged invalid
    used = t._bk.used
    ls[0].release()
    ls[1].release()
    assert t._bk.used == used - 2  # slots return at release
    t.close()


# ===================================================================================================================================================================
# U7 concurrency
# ===================================================================================================================================================================
@pytest.mark.parametrize("with_ssd", [False, True])
def test_u7_writers_readers_and_maintenance_race(tmp_path, with_ssd):
    clk = time.time
    c = cfg(
        tmp_path if with_ssd else None,
        host_block_slots=24,
        host_halo_slots=8,
        ssd_delay_s=0.0,
        host_retention_h=2 / 3600,
        ssd_retention_h=6 / 3600,
        tick_s=0.02,
        expire_every_s=0.0,
        ssd_gib=0.02,
    )
    t = T.TierStore(c, clock=clk, mem_available=BIG)
    t.start()
    errors, stop = [], threading.Event()
    chains = {f"c{i}": [dg(f"c{i}", j) for j in range(6)] for i in range(16)}

    def writer(seed):
        rng = random.Random(seed)
        try:
            while not stop.is_set():
                ds = chains[f"c{rng.randrange(16)}"]
                for i in range(rng.randrange(1, 7)):
                    t.put_block(ds[i], pay(ds[i]), parent=ds[i - 1] if i else None, idx=i)
                    if rng.random() < 0.2:
                        t.put_halo(A, ds[i], pay(ds[i] + "a", HP))
        except Exception as ex:  # noqa: BLE001
            errors.append(ex)

    def reader(seed):
        rng = random.Random(seed)
        try:
            while not stop.is_set():
                ds = chains[f"c{rng.randrange(16)}"]
                h = t.lookup_chain(ds)
                ls = t.acquire([(K, d) for d in ds[: max(1, h.depth)]], timeout=2)
                for x in ls:
                    if bytes(x.view) != pay(x.key[1]):  # never a torn or recycled slot
                        errors.append(AssertionError("bad bytes"))
                    assert x.valid or True
                for x in ls:
                    x.release()
                t.touch_chain(ds[:2])
                if rng.random() < 0.02:
                    t.stats()
                if rng.random() < 0.01:
                    t.pin(ds[2], ttl_s=1)
        except Exception as ex:  # noqa: BLE001
            errors.append(ex)

    ths = [threading.Thread(target=writer, args=(i,)) for i in range(3)] + [
        threading.Thread(target=reader, args=(10 + i,)) for i in range(3)
    ]
    for th in ths:
        th.start()
    time.sleep(1.5)
    t.wipe()
    time.sleep(0.5)
    stop.set()
    for th in ths:
        th.join(10)
    assert not errors, errors[:3]
    t._stop.set()  # quiesce the maintenance thread before the accounting checks
    t._maint.join(5)
    assert t.drain(10)
    t.tick()
    assert t.drain(10)
    s = t.stats()
    assert s["internal_errors"] == 0 and not s["disabled"]
    with t._lock:
        assert t._bk.used == sum(1 for e in t._index.values() if e.kind == K and e.host_slot >= 0) + sum(
            1 for e in t._index.values() if e.zslot >= 0 and e.kind == K
        )
        assert t._ha.used == sum(1 for e in t._index.values() if e.kind != K and e.host_slot >= 0)
        assert all(e.refs == 0 for e in t._index.values())
        assert (
            t._ssd_bytes == sum(e.ssd_bytes for e in t._index.values() if e.ssd == T._SSD_READY)
            and t._ssd_reserved == 0
        )
        assert s["wipe"] == 1
    if with_ssd:
        assert s["ssd_write_ok"] > 0
        assert sum(os.stat(f).st_size for f in files(tmp_path) if not f.endswith(".pin")) == s["ssd_bytes"]
    t.close()


# ===================================================================================================================================================================
# never raises, disables itself
# ===================================================================================================================================================================
def test_internal_errors_degrade_to_defaults(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "ie", 2)

    class Boom:
        def get(self, *a):
            raise RuntimeError("boom")

        def __getattr__(self, n):
            raise RuntimeError("boom")

    real = t._index
    t._index = Boom()
    assert t.lookup_chain(ds).depth == 0 and t.acquire([(K, ds[0])]) == [] and t.has(K, ds[0]) is False
    assert (
        t.plan_restore(ds, 5000) is None
        and t.touch([(K, ds[0])]) == 0
        and t.pin(ds[0]) == 0
        and t.put_block(dg("q"), b"x" * 10) is False
    )
    assert t._cnt["internal_errors"] >= 5
    t._index = real
    assert t.lookup_chain(ds).depth == 2
    t.close()


def test_maintenance_thread_failure_disables_the_tier_not_the_caller():
    t, _ = mk(tick_s=0.01)
    chain(t, "m", 1)
    t.tick = lambda now=None: (_ for _ in ()).throw(RuntimeError("tick died"))
    t.start()
    deadline = time.time() + 5
    while not t.disabled and time.time() < deadline:
        time.sleep(0.02)
    assert t.disabled
    assert (
        t.lookup_chain([dg("m", 0)]).depth == 0
        and t.put_block(dg("z"), b"x") is False
        and t.acquire([(K, dg("m", 0))]) == []
    )
    assert t.wipe() >= 0 and isinstance(t.stats(), dict)
    t.close()


def test_pool_shutdown_and_closed_store_do_not_raise(tmp_path):
    t, c = mk(tmp_path)
    ds = chain(t, "cl", 2)
    t.close()
    assert t.put_block(dg("late"), pay(dg("late"))) is False
    assert t.lookup_chain(ds).depth in (0, 2)
    c.adv(11)
    t.tick()
    t.close()


# ===================================================================================================================================================================
# default off, no import side effects
# ===================================================================================================================================================================
def test_default_off_and_no_import_side_effects(tmp_path):
    assert (
        T.TierConfig().enabled is False and T.make_tier() is None and T.make_tier(T.TierConfig(enabled=False)) is None
    )
    code = (
        "import importlib.util, threading, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('tier_store', {os.path.join(_HERE, '../tt/tier_store.py')!r})\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['tier_store'] = m\n"
        "e = dict(os.environ); n0 = threading.active_count(); spec.loader.exec_module(m)\n"
        "assert threading.active_count() == n0 and dict(os.environ) == e\n"
        "assert m.make_tier() is None\n"
        "assert 'numpy' not in sys.modules and 'torch' not in sys.modules and 'ttnn' not in sys.modules\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_from_env_reads_only_when_called():
    e = {
        "DSV41_TIER": "1",
        "DSV41_TIER_HOST_GIB": "12",
        "DSV41_TIER_SSD_PATH": "/x",
        "DSV41_TIER_SSD_TTL_H": "24",
        "DSV41_TIER_RETENTION_H": "1.25",
        "DSV41_TIER_PIN_CAP": "7",
        "DSV41_TIER_VERIFY": "1",
        "DSV41_TIER_HOST_POLICY": "cost",
        "DSV41_TIER_SSD_GIB": "bad",
    }
    c = T.TierConfig.from_env(e)
    assert (
        c.enabled
        and c.host_dram_gib == 12
        and c.ssd_path == "/x"
        and c.ssd_retention_h == 24
        and c.ssd_ttl_s == 86400
        and c.host_retention_h == 1.25
        and c.pin_cap == 7
        and c.verify
    )
    assert c.host_policy == "cost" and c.ssd_gib == 1024.0  # a bad value keeps the default
    assert not T.TierConfig.from_env({}).enabled


# ===================================================================================================================================================================
# budgets: suggest_budgets, over-commit checks
# ===================================================================================================================================================================
def test_suggest_budgets_defaults_and_overrides():
    s8 = T.suggest_budgets(8, 1)
    assert s8["host_gib"] == pytest.approx(19.9) and s8["ssd_gib"] == pytest.approx(19.9) and not s8["assumed"]
    s4, s16 = T.suggest_budgets(4, 2), T.suggest_budgets(16, 2)
    assert (
        s4["host_gib"] == pytest.approx(20.0)
        and s16["ssd_gib"] == pytest.approx(80.0)
        and s4["assumed"]
        and s16["assumed"]
    )  # B=4 / B=16 rates are assumptions
    s = T.suggest_budgets(8, (1.5, 24))
    assert s["host_gib"] == pytest.approx(19.9 * 1.5) and s["ssd_gib"] == pytest.approx(19.9 * 24)
    assert (
        T.suggest_budgets(8, 1, rate_gib_per_h=30)["host_gib"] == 30
        and T.suggest_budgets(8, 1, rate_gib_per_h=30)["source"] == "rate_gib_per_h"
    )
    tph = T.suggest_budgets(
        8, 1, tokens_per_hour=10.3e6
    )  # the measured AgentX hour: 10.3M tokens = 19.9 GiB with halos
    assert tph["host_gib"] == pytest.approx(19.9, rel=0.02) and tph["source"] == "tokens_per_hour"
    assert (
        T.suggest_budgets(8, 1, tokens_per_hour=1e6, rate_gib_per_h=5)["source"] == "rate_gib_per_h"
    )  # explicit rate wins
    assert T.suggest_budgets(8, 1, margin=1.25)["host_gib"] == pytest.approx(19.9 * 1.25)
    s32 = T.suggest_budgets(32, 1)
    assert s32["host_gib"] == pytest.approx(19.9 * 4) and s32["assumed"]


def test_check_fit_clips_host_to_memavailable_rule_and_warns():
    g = T.GiB
    c = T.TierConfig(enabled=True, host_dram_gib=96)
    r = T.check_fit(c, mem_available=300 * g)
    assert r.host_ok and r.host_bytes == 96 * g and not r.warnings
    r = T.check_fit(c, mem_available=130 * g)  # 130 - 40 - 16 = 74
    assert r.host_ok and r.host_bytes == 74 * g and "does not fit" in r.warnings[0]
    r = T.check_fit(c, mem_available=50 * g)
    assert not r.host_ok and r.host_bytes == 0 and any("disabled" in w for w in r.warnings)
    r = T.check_fit(
        T.TierConfig(enabled=True, host_dram_gib=96, mem_reserve_gib=10, mem_slack_gib=2), mem_available=60 * g
    )
    assert r.host_bytes == 48 * g  # the reserve rule is configurable


def test_check_fit_ssd_against_free_disk():
    g = T.GiB
    c = T.TierConfig(enabled=True, host_dram_gib=8, ssd_path="/x", ssd_gib=1024, ssd_min_free_gib=10)
    r = T.check_fit(c, mem_available=BIG, ssd_free=500 * g)
    assert r.ssd_ok and r.ssd_bytes == 490 * g and "does not fit" in r.warnings[0]
    r = T.check_fit(c, mem_available=BIG, ssd_free=500 * g, ssd_used_by_us=100 * g)  # our own files are reusable room
    assert r.ssd_bytes == 590 * g
    r = T.check_fit(c, mem_available=BIG, ssd_free=5 * g)
    assert not r.ssd_ok and r.ssd_bytes == 0 and r.host_ok  # SSD off, host tier continues
    r = T.check_fit(c, mem_available=BIG, ssd_free=2000 * g)
    assert r.ssd_ok and r.ssd_bytes == 1024 * g and not r.warnings


def test_check_fit_warns_when_budgets_cannot_hold_the_retention():
    g = T.GiB
    c = T.TierConfig(
        enabled=True, host_dram_gib=10, ssd_path="/x", ssd_gib=30, batch=8, host_retention_h=1.5, ssd_retention_h=24
    )
    r = T.check_fit(c, mem_available=BIG, ssd_free=BIG)
    assert any("host tier" in w and "retention_shortfall" in w for w in r.warnings)  # 10 GiB < 29.9 needed
    assert any("SSD tier" in w for w in r.warnings)  # 30 GiB < 477 needed
    assert r.suggest["host_gib"] == pytest.approx(19.9 * 1.5)
    c16 = T.TierConfig(enabled=True, host_dram_gib=96, ssd_path="/x", ssd_gib=1024, batch=16, ssd_retention_h=48)
    r = T.check_fit(c16, mem_available=BIG, ssd_free=BIG)  # 40 GiB/h x 48 h = 1920 GiB > 1024
    assert any("SSD tier" in w for w in r.warnings) and r.host_ok and r.suggest["assumed"]
    c16h = T.TierConfig(enabled=True, host_dram_gib=30, batch=16, host_retention_h=1.5)
    r = T.check_fit(c16h, mem_available=BIG)  # 60 GiB needed (assumed rate) > 30
    assert any("assumed rate" in w for w in r.warnings)


def test_store_refuses_to_overcommit_and_degrades_to_the_smaller_tier(tmp_path):
    g = T.GiB
    io = FaultIO()
    io.free = int(0.3 * g)  # a small disk
    c = cfg(
        tmp_path,
        ssd_gib=5,
        ssd_min_free_gib=0.1,
        host_block_slots=None,
        host_halo_slots=None,
        host_dram_gib=1.0,
        mem_reserve_gib=0,
        mem_slack_gib=0,
    )
    t = T.TierStore(c, clock=Clock(), io=io, mem_available=int(0.5 * g))  # 0.5 GiB of memory only
    assert t._bk.total_bytes + t._ha.total_bytes <= 0.5 * g and t._bk.n_slots > 0
    assert abs(t.stats()["ssd_budget"] - 0.2 * g) < 16  # 0.3 free - 0.1 reserve
    assert sum("does not fit" in w for w in t.warnings) == 2
    t.close()
    # host too small: the whole tier is off, make_tier returns None, nothing raised
    c = cfg(tmp_path, host_block_slots=None, host_halo_slots=None, host_dram_gib=1.0)
    assert T.make_tier(c, mem_available=int(30 * g)) is None
    t = T.TierStore(c, clock=Clock(), mem_available=int(30 * g))
    assert t.disabled and t.put_block(dg("a"), b"x") is False and t.lookup_chain([dg("a")]).depth == 0
    t.close()
    # SSD smaller than one file: SSD off, host works
    io2 = FaultIO()
    io2.free = int(0.1 * g)
    t = T.TierStore(cfg(tmp_path, ssd_min_free_gib=0.1), clock=Clock(), io=io2, mem_available=BIG)
    assert not t._ssd_on and t.put_block(dg("b"), pay(dg("b"))) and t.has(K, dg("b"))
    t.close()


def test_real_statvfs_and_meminfo_are_used_when_not_injected(tmp_path):
    free = T.SsdIO().free_bytes(str(tmp_path))
    c = cfg(tmp_path, ssd_gib=(free * 4) / T.GiB, ssd_min_free_gib=0.0)  # asks for 4x the free disk
    t = T.TierStore(c, clock=Clock())
    assert t._ssd_budget <= free + 1 << 20 and any("does not fit" in w for w in t.warnings)
    t.close()


def test_halo_arena_split_follows_halo_fraction():
    t = T.TierStore(
        T.TierConfig(
            enabled=True,
            host_dram_gib=0.05,
            block_payload_bytes=BP,
            halo_payload_bytes=HP,
            host_halo_fraction=0.25,
            mem_reserve_gib=0,
            mem_slack_gib=0,
        ),
        clock=Clock(),
        mem_available=BIG,
    )
    tot = int(0.05 * T.GiB)
    assert abs(t._ha.total_bytes - tot * 0.25) < 4096 and abs(t._bk.total_bytes - tot * 0.75) < 8192
    t.close()


# ===================================================================================================================================================================
# warm start / rebuild
# ===================================================================================================================================================================
def _populate_for_warm(tmp_path):
    """chains written at known times: pinned P (t0), cold C (t0+10), hot H (t0+2000), hottest X (t0+3000); everything on SSD"""
    c = Clock()
    t0 = c.t
    t = T.TierStore(
        cfg(tmp_path, ssd_delay_s=0.0, ssd_retention_h=100.0, host_retention_h=100.0, pin_cap=8, host_block_slots=32),
        clock=c,
        mem_available=BIG,
    )
    out = {}
    for name, dt, n in (("P", 0, 2), ("C", 10, 2), ("H", 2000, 3), ("X", 3000, 2)):
        c.t = t0 + dt
        out[name] = chain(t, name, n, halos={n - 1})
    t.pin(out["P"][-1], ttl_s=10**6, pin_class=1)
    assert t.flush_ssd(10)
    t.tick()
    t.close()
    c.t = t0 + 3500
    t2 = T.TierStore(
        cfg(
            tmp_path,
            ssd_delay_s=0.0,
            ssd_retention_h=100.0,
            host_retention_h=100.0,
            pin_cap=8,
            host_block_slots=32,
            fill_yield_s=0.0,
        ),
        clock=c,
        mem_available=BIG,
    )
    assert t2.scan() == sum(n + 1 for n in (2, 2, 3, 2))
    return t2, c, out


def _host_digests(t):
    return {d for (k, d), e in t._index.items() if k == K and e.host_slot >= 0}


def test_warm_start_lazy_reads_nothing(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    h = t.warm_start("lazy")
    assert h.wait(5) and h.ready.is_set() and h.progress()["state"] == "done"
    assert _host_digests(t) == set() and t._bk.used == 0 and t.stats()["ssd_read_ok"] == 0
    assert t.lookup_chain(ch["H"]).tiers == ["ssd"] * 3  # index only: servable, promoted on first use
    t.close()


def test_warm_start_pins_only(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    h = t.warm_start("pins_only", background=False)
    assert h.progress()["state"] == "done" and _host_digests(t) == set(ch["P"])
    assert h.progress()["entries_done"] == 3  # two blocks and the halo A record
    t.close()


def test_warm_start_eager_host_hottest_first_within_max_bytes(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    budget = (2 + 2) * 8192 + 2 * 4096  # pinned P and hottest X: two blocks and one halo record each
    h = t.warm_start("eager_host", max_bytes=budget, background=False)
    p = h.progress()
    assert p["state"] == "max_bytes" and p["bytes_done"] == budget and p["entries_done"] == 6
    assert _host_digests(t) == set(ch["P"]) | set(
        ch["X"]
    )  # pinned first, then the most recently hit chain; H and C stay on SSD
    assert t.lookup_chain(ch["H"]).tiers == ["ssd"] * 3
    t.close()


def test_warm_start_eager_order_and_unbounded_fill(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    order = [e.digest for e in t._warm_order("eager_host", c.t) if e.kind == K]
    assert order[:2] == ch["P"]  # pinned chain first, parent before child
    assert order[2:4] == ch["X"] and order[4:7] == ch["H"] and order[7:] == ch["C"]  # then hottest first
    h = t.warm_start("eager_host", background=False)
    assert (
        h.progress()["state"] == "done" and h.progress()["entries_done"] == 13 and t._bk.used == 9 and t._ha.used == 4
    )
    assert roundtrip(t, ch["H"]) == [pay(d) for d in ch["H"]]
    t.close()


def test_warm_start_background_progress_rate_cancel_and_ready(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    sleeps, now = [], [0.0]

    def fake_sleep(s):
        sleeps.append(s)
        now[0] += s

    t._mono, t._sleep = (lambda: now[0]), fake_sleep
    rate = 8192 * 10  # 10 blocks per second
    h = t.warm_start("eager_host", rate_bytes_s=rate, background=False)
    p = h.progress()
    assert p["state"] == "done" and p["bytes_done"] > 0
    assert p["bytes_done"] / max(now[0], 1e-9) <= rate * 1.01  # bounded rate: never faster than configured
    assert p["ready"] and p["done"] and p["bytes_total"] == p["bytes_done"]
    t.close()


def test_warm_start_cancel_and_background_ready_before_done(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    gate = threading.Event()
    orig = t._io.read_payload

    def slow(path, dst, offset=T.PAGE_BYTES):
        gate.wait(10)
        return orig(path, dst, offset)

    t._io.read_payload = slow
    h = t.warm_start("eager_host")
    assert h.ready.wait(5) and not h.done.is_set()  # servable while the fill is still running
    assert t.lookup_chain(ch["X"]).depth == 2
    h.cancel()
    gate.set()
    assert h.wait(10) and h.progress()["state"] == "cancelled" and h.progress()["entries_done"] < 12
    t.close()


def test_warm_fill_yields_to_live_restores(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    t._live_enter()  # a restore is running
    h = t.warm_start("eager_host")
    time.sleep(0.4)
    assert h.progress()["bytes_done"] == 0 and not h.done.is_set()  # the fill waits
    t._live_exit()
    assert h.wait(10) and h.progress()["state"] == "done" and h.progress()["bytes_done"] > 0
    t.close()
    # a restore that arrives while filling is served and the fill does not evict live entries to make room
    t, c, ch = _populate_for_warm(tmp_path)
    h = t.warm_start("eager_host", rate_bytes_s=8192 * 2)
    ls = t.acquire([(K, d) for d in ch["C"]])
    assert [bytes(x.view) for x in ls] == [pay(d) for d in ch["C"]]
    for x in ls:
        x.release()
    h.cancel()
    h.wait(10)
    t.close()


def test_warm_fill_does_not_evict_to_make_room(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    live = [dg("live", i) for i in range(29)]  # leave 3 free block slots
    for d in live:
        t.put_block(d, pay(d))
    h = t.warm_start("eager_host", background=False)
    assert h.progress()["state"] == "arena_full" and all(t.has(K, d) for d in live)
    t.close()


def test_iter_warm_chains_pinned_and_hot_for_the_device(tmp_path):
    t, c, ch = _populate_for_warm(tmp_path)
    items = []
    for wc in t.iter_warm_chains("pinned"):
        items.append(
            (
                wc.digests,
                wc.skip,
                [bytes(x.view) for x in wc.leases],
                {d: set(h) for d, h in wc.halos.items()},
                wc.pinned,
            )
        )
        assert all(x.valid for x in wc.leases)
    assert (
        [i[0] for i in items] == [tuple(ch["P"])]
        and items[0][4]
        and items[0][2] == [pay(d) for d in ch["P"]]
        and items[0][3] == {ch["P"][-1]: {A}}
    )
    assert all(e.refs == 0 for e in t._index.values())  # released when the iterator advanced / ended
    t.warm_start("eager_host", background=False)
    seen = [wc.digests for wc in _consume(t.iter_warm_chains("hot"))]
    # the pinned iteration above counted as a hit on P, so P is the hottest; then X (written last), H, C
    assert seen == [tuple(ch[n]) for n in "PXHC"]
    # a branch of H: yielded first (hottest) in full; H's own chain then comes with skip = the blocks already given
    br = dg("branch", 0)
    c.adv(10)
    t.put_block(br, pay(br), parent=ch["H"][1], idx=2)
    c.adv(10)
    t.touch([(K, br)])
    got = [(wc.digests, wc.skip, len(wc.leases)) for wc in _consume(t.iter_warm_chains("hot"))]
    assert got[0] == (tuple(ch["H"][:2]) + (br,), 0, 3)
    assert (tuple(ch["H"]), 2, 1) in got
    # max_bytes bounds what one iteration leases
    got = [wc.digests for wc in _consume(t.iter_warm_chains("hot", max_bytes=2 * 8192 + 4096))]
    assert len(got) == 1
    t.close()


def _consume(it):
    out = []
    for wc in it:
        out.append(wc)
    return out


def test_iter_warm_chains_skips_chains_with_a_missing_ancestor(tmp_path):
    t, c = mk(tmp_path)
    p, ch = dg("p"), dg("ch")
    t.put_block(ch, pay(ch), parent=p, idx=1, pin_until=float("inf"))  # parent never stored (orphan put)
    assert list(t.iter_warm_chains("pinned")) == [] and t.stats()["warm_chain_broken"] == 1
    t.close()
