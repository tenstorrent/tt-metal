# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of DSV41_HOSTOPT_PREFETCH: (1) ``FastNgramHash.peek`` + ``commit`` == ``FastNgramHash.__call__`` (same ids, same cache afterwards); (2) the helper thread's
(comp, cat) of a block equals the synchronous feed's rows bit for bit and ``take`` hits only for the identical block / epoch / runner."""

import numpy as np
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import hostopt as H
from models.demos.blackhole.deepseek_v41_flash.tt.engram import HostEngramRows, _MappedTable
from models.demos.blackhole.deepseek_v41_flash.tt.host_model import HostEngram

N = 200_000


class _Tab(_MappedTable):
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randint(0, 256, (N, 256), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
        self.s = torch.randint(100, 150, (N, 8), dtype=torch.uint8, generator=g).view(torch.float8_e8m0fnu)
        self.in_ram = True


def _setup():
    hr = HostEngramRows.__new__(HostEngramRows)
    hr.engram = HostEngram((1, 14), 16, 4096)
    hr.tables = {1: _Tab(1), 14: _Tab(2)}
    return hr


def _blocks(B, n, seed):
    r = np.random.default_rng(seed)
    X = torch.from_numpy(r.integers(0, 129280, (B, n)))
    start = torch.from_numpy(r.integers(0, 3000, (B,)))
    if seed % 5 == 0:
        start[: min(B, 4)] = torch.tensor([0, 1, 2, 3])[:B]  # look-back clamp at the start of a sequence
    return X, start


def test_peek_commit_equals_call():
    hr = _setup()
    st = hr.engram.hash
    fast = H.FastNgramHash(st)
    for it in range(200):
        B, n = (8, 4) if it % 2 == 0 else (8, 6)
        X, start = _blocks(B, n, it)
        rows = None if it % 3 else torch.tensor(list(range(B))[::-1])
        c0 = st.cache.clone()
        h0 = fast(X, start, rows=rows)
        c1 = st.cache.clone()
        st.cache.copy_(c0)
        h1, comp = fast.peek(X, start, rows=rows)
        assert torch.equal(st.cache, c0), "peek wrote the cache"
        fast.commit(comp, start, rows=rows)
        assert np.array_equal(h0, h1), it
        assert torch.equal(c1, st.cache), it


def test_prefetch_job_take_semantics():
    hr = _setup()
    st = hr.engram.hash

    class R:  # the three things the helper uses of a SpecRunner
        phys = None

        def __init__(self):
            self._fh = H.FastNgramHash(st)
            self._fr = H.FastRows(hr, (1, 14))

        def _fast_hash(self):
            return self._fh

        def _fast_rows(self):
            return self._fr

    r1, r2 = R(), R()
    pf = H.RoundPrefetch()
    B, n = 2, 4  # T = 8 rows: the LUT path (np.take mode='clip': the fake table is smaller than the hash range)
    for it in range(40):
        X, start = _blocks(B, n, 1000 + it)
        ref_h = r1._fh(X, start)  # shipped order: hash (writes the cache) then rows
        cache_ref = st.cache.clone()
        ref_cat = r1._fr(ref_h).clone()
        st.cache.zero_()  # undo the reference's writes: the prefetch path must reproduce them at commit
        st.cache.copy_(cache_ref)
        c_before = st.cache.clone()
        pf.submit(r1, X, start)
        res = pf.take(r1, X, start)
        assert res is not None
        comp, cat = res
        assert torch.equal(c_before, st.cache), "helper wrote the cache"
        assert torch.equal(cat.view(torch.int16), ref_cat.view(torch.int16)), it
    assert pf.st["hit"] == 40 and pf.st["miss"] == 0
    # miss: different block, different position, other runner, bumped epoch
    X, start = _blocks(B, n, 5)
    pf.submit(r1, X, start)
    X2 = X.clone()
    X2[1, 1] += 1
    assert pf.take(r1, X2, start) is None
    pf.submit(r1, X, start)
    assert pf.take(r1, X, start + 1) is None
    pf.submit(r1, X, start)
    assert pf.take(r2, X, start) is None
    pf.submit(r1, X, start)
    pf.bump()
    assert pf.take(r1, X, start) is None
    assert pf.st["miss"] == 2 and pf.st["stale"] == 2
    pf.submit(r1, X, start)
    assert pf.take(r1, X, start) is not None  # still works after misses
