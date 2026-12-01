# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pfrate 11-30 (host gaps between decode rounds, B=16 ZC arm): the scheduler re-plans every waiting request on every prefill pass; the hook converted vLLM's token list and
re-hashed the whole chain each time (3.1 ms per 100k tokens per request per step). Cached per request: key tokens (ApcPagedHook) and the hashed chain with per-chunk states
(BlockIndex). These tests: cut chains equal fresh chains (also after extending), plans with the caches equal plans without, the cache keys separate length / images / salt."""
import time

import numpy as np

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP

C = 512


def toks(seed, n):
    return np.random.default_rng(seed).integers(1, 100000, size=n, dtype=np.int64)


def test_chain_prefix_equals_fresh_chain_and_extends_the_same():
    t = toks(1, 20000)
    for salt in (b"", b"abc"):
        full = AP.Chain(C, salt).keep_states().extend(t, len(t))
        for k in (0, 1, 5, len(full.digests)):
            p, f = full.prefix(k), AP.Chain(C, salt).extend(t, k * C)
            assert p.digests == f.digests
            p.extend(t, len(t))
            f.extend(t, len(t))
            assert p.digests == f.digests == full.digests


def _scenario(monkeypatch, cached):
    monkeypatch.setenv("DSV41_APC_CHAIN_CACHE", "128" if cached else "0")
    monkeypatch.setenv("DSV41_APC_KT_CACHE", "64" if cached else "0")
    idx = AP.BlockIndex(rows=2, users_per_row=2, pages_per_row=2000, halo_a=16, halo_b=8, key_slots=256, zone=2560)
    hook = AP.ApcPagedHook(idx, lambda tokens, mm: np.asarray(tokens))
    conv = toks(7, 30000)
    # a first turn committed on row 0
    assert idx.bind("t1", 0, user=0) is not None
    idx.restored("t1")
    idx.page_table("t1", 12000)
    for st in range(0, 12000 // C * C, C):
        cp = idx.begin_chunk("t1", st, st + C, conv[:12000], 12000)
        if cp is not None:
            idx.finish_chunk(cp)
    idx.release("t1")
    out = []
    for step in range(5):  # the same waiting request re-planned on every step (+ another one), as the scheduler does
        out.append(hook.plan_hit("w", conv.tolist(), 30000, max_hit=29696))
        out.append(hook.plan_hit("x", toks(8, 9000).tolist(), 9000))
        out.append(hook.plan_hit("w2", conv[:20000].tolist(), 20000, max_hit=10240))
    return out, idx


def test_plans_with_caches_equal_plans_without(monkeypatch):
    a, _ = _scenario(monkeypatch, False)
    b, idx = _scenario(monkeypatch, True)
    assert a == b and a[0][0] == 11776 // C * C or a[0][0] > 0
    assert idx.counters["chain_cached"] >= 10 and idx.counters["chain_hashed"] == 3


def test_kt_cache_keys_length_images_salt(monkeypatch):
    monkeypatch.setenv("DSV41_APC_KT_CACHE", "64")
    calls = []

    def ktf(tokens, mm):
        calls.append(mm)
        return None if mm == "img" else np.asarray(tokens)

    hook = AP.ApcPagedHook(
        AP.BlockIndex(rows=1, users_per_row=2, pages_per_row=500, halo_a=8, halo_b=4, key_slots=64, zone=2560), ktf
    )
    t = toks(3, 4000).tolist()
    hook.plan_hit("r", t, 4000)
    hook.plan_hit("r", t, 4000)
    assert len(calls) == 1
    hook.plan_hit("r", t + [5], 4001)  # longer (a preempted request resumed with output)
    hook.plan_hit("r", t, 4000, salt=b"s")
    assert len(calls) == 3
    assert (
        hook.plan_hit("i", t, 4000, mm="img") == (0, -1)
        and hook.plan_hit("i", t, 4000, mm="img") == (0, -1)
        and len(calls) == 4
    )


def test_cached_plan_is_cheap(monkeypatch):
    monkeypatch.setenv("DSV41_APC_CHAIN_CACHE", "128")
    monkeypatch.setenv("DSV41_APC_KT_CACHE", "64")
    idx = AP.BlockIndex(rows=4, users_per_row=4, pages_per_row=20000, halo_a=64, halo_b=32, key_slots=4096, zone=2560)
    hook = AP.ApcPagedHook(idx, lambda tokens, mm: np.asarray(tokens))
    t = toks(5, 300000).tolist()
    hook.plan_hit("w", t, 300000)
    t0 = time.perf_counter()
    for _ in range(20):
        hook.plan_hit("w", t, 300000)
    ms = (time.perf_counter() - t0) / 20 * 1e3
    assert ms < 1.0, ms  # (uncached: ~9 ms for 300k tokens)
