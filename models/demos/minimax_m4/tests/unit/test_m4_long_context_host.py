# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: 1M-context sizing (reports/1m/prefill_plan.md). No device.

  * the context limit (prompt + output <= 1,048,576, both sides) and the whole-chunk cache that holds it;
  * the bucket ladder and the common runner's chunk contract at that cache length;
  * prefix resume at any cached length (floor to the chunk) and the LRU prefix slot pool;
  * the per-chip DRAM fit that sets the prefill slot count.
"""

from __future__ import annotations

import pytest

from models.demos.common.prefill.prefill_chunk import PrefillChunk, validate_chunks
from models.demos.common.prefill.runners.kv_bank_alignment import check_kv_bank_aligned
from models.demos.minimax_m4.tt import long_context as lc
from models.demos.minimax_m4.tt.chunked import prefix_buckets, prefix_slabs
from models.demos.minimax_m4.tt.prefix_slots import PrefixSlots, chunk_keys

C = 5120
M = 1 << 20


def test_cache_len_holds_exactly_the_limit():
    seq = lc.cache_len(C)
    q = lc.cache_quantum(C)
    assert q == 40960 and seq == 1_064_960 and seq % C == 0 and seq >= M > seq - q
    for s in (seq, seq // 4):  # latent and pooled-key caches: bank-aligned rows per chip (P1 refused 1,049,600)
        check_kv_bank_aligned(s, s // 8, 8)
    assert lc.cache_len(4096) == lc.cache_len(8192) == M
    assert lc.cache_len(C, 163840) == 163840


def test_max_context_env(monkeypatch, expect_error):
    assert lc.max_context() == M
    monkeypatch.setenv("M4_MAX_CONTEXT", "163840")
    assert lc.max_context() == 163840 and lc.cache_len(C) == 163840
    monkeypatch.setenv("M4_MAX_CONTEXT", str(M + 1))
    with expect_error(ValueError, "outside"):
        lc.max_context()


def test_chunk_end_limit(expect_error):
    lc.check_chunk_end(M)  # a 1,048,576-token request is accepted
    lc.check_chunk_end(0)
    with expect_error(ValueError, "context limit"):
        lc.check_chunk_end(M + 1)  # nothing larger


def test_bucket_ladder_at_1m():
    total = lc.cache_len(C) // C
    assert total == 208
    assert prefix_buckets(total) == [1, 2, 4, 8, 16, 32, 64, 128, 208]
    assert prefix_slabs(129, total) == prefix_slabs(205, total) == 208  # every chunk past 655,360 reads it all


def test_runner_chunk_contract_at_1m(expect_error):
    seq = lc.cache_len(C)
    last = PrefillChunk(3, M - M % C, M)  # the final, partial chunk of a full 1M request
    assert last.actual_start == 204 * C and last.actual_end - last.actual_start == 4096
    validate_chunks([last], chunk_size=C, forward_chunks=1, num_users=17, max_seq_len=seq)
    with expect_error(ValueError, "per-user cache"):
        validate_chunks([PrefillChunk(0, seq, seq + 1)], chunk_size=C, forward_chunks=1, num_users=17, max_seq_len=seq)


@pytest.mark.parametrize(
    "cached,expect", [(0, 0), (1, 0), (127, 0), (128, 128), (C - 1, C - 128), (C, C), (5952, 5888), (M, M)]
)
def test_resume_start(cached, expect):
    assert lc.resume_start(cached, C) == expect == lc.resume_start(cached)
    assert expect % lc.START_ALIGN == 0 and cached - expect < lc.START_ALIGN


def test_fit_sets_slot_count():
    seq = lc.cache_len(C)
    assert lc.kv_bytes_per_slot(6, seq) == pytest.approx(0.2316e9, rel=0.01)
    assert lc.kv_bytes_per_slot(68, M, sp=1) == pytest.approx(20.68e9, rel=0.01)  # one 1M request's KV hand-off
    n = lc.max_slots(seq)
    assert 16 <= n <= 17, n  # pessimistic budget; P1 measures the real one
    fits = {k: ok for k, _, _, ok in lc.fit_table()}
    assert fits[16] and not fits[47]
    assert lc.max_slots(163840) > 100  # today's 163840 cache was never slot-limited


# ---------------------------------------------------------------------------------------------- prefix slot pool
def _toks(n, base=0):
    return [(base + i) % 200_000 for i in range(n)]


def test_chunk_keys_chain():
    a, b = _toks(3 * 64), _toks(3 * 64)
    b[70] += 1  # second chunk differs, so every key from it on differs
    ka, kb = chunk_keys(a, 64), chunk_keys(b, 64)
    assert len(ka) == 3 and ka[0] == kb[0] and ka[1] != kb[1] and ka[2] != kb[2]
    assert chunk_keys(_toks(63), 64) == []


def test_slots_reuse_longest_prefix_and_lru():
    pool = PrefixSlots(2, 64)
    u1, u2 = _toks(300, 0), _toks(300, 7)
    s1, st = pool.acquire(u1)
    assert st == 0
    pool.release(s1, u1)
    s2, st = pool.acquire(u2)
    assert s2 != s1 and st == 0
    pool.release(s2, u2)
    # u1's next turn: prompt = u1 + new tokens. Resume at u1's last whole chunk (4 x 64 = 256 of 300 cached).
    t2 = u1 + _toks(100, 9)
    s, st = pool.acquire(t2)
    assert s == s1 and st == 256
    pool.release(s, t2)
    # A third user evicts the least recent (u2's slot); u2 then starts cold.
    s3, st = pool.acquire(_toks(200, 11))
    assert s3 == s2 and st == 0
    pool.release(s3, _toks(200, 11))
    assert pool.acquire(u2)[1] == 0


def test_slots_exact_repeat_recomputes_last_chunk():
    pool = PrefixSlots(1, 64)
    p = _toks(256)
    s, _ = pool.acquire(p)
    pool.release(s, p)
    assert pool.acquire(p) == (s, 192)  # the chunk holding the last token runs again


def test_slots_busy_wait_and_invalidate(expect_error):
    pool = PrefixSlots(1, 64)
    p = _toks(200)
    s, _ = pool.acquire(p)
    assert pool.acquire(_toks(10)) is None  # every slot busy: the caller waits
    pool.invalidate(s)
    assert pool.retained_tokens(s) == 0 and pool.acquire(p) == (s, 0)
    with expect_error(ValueError, "released while idle"):
        PrefixSlots(1, 64).release(0, p)


def test_measured_1m_slot_count():
    """P1 (2026-12-14): 36 slots at the full 1M cache fit the worst-case rank; the runner contract accepts them."""
    assert lc.PREFILL_SLOTS_1M == 36
    seq = lc.cache_len(C)
    validate_chunks([PrefillChunk(35, M - M % C, M)], chunk_size=C, forward_chunks=1, num_users=36, max_seq_len=seq)
