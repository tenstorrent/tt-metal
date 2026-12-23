# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lane rf-phost L4 option 2 (tt/ph_l4.py), host side: the served candidates are the handed waiting requests, oldest first, skipping
bound / prepared / expired ones (a request admitted, cancelled or aborted meanwhile is never prepared after it left the queue's
record window, and a prepared one is not prepared twice); the prep is lookup-only (the index's pins / reservations untouched) and its
host tables stay bounded (the views' LRU); the hook records handed requests only under the switch."""

import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import ph_l4 as PL4


class _LC:
    def __init__(self, bound=(), users=()):
        self.bound, self.users = set(bound), set(users)

    def user_of(self, rid):
        return 0 if rid in self.bound else None

    def life(self, u):
        return "x" if u in self.users else None


class _Hook:
    def __init__(self, handed):
        self._ph_handed = OrderedDict(handed)

    def _key_tokens_cached(self, rid, tokens, total, mm, salt):
        return torch.as_tensor(tokens, dtype=torch.long)


def _pp(handed, bound=(), users=()):
    hook = _Hook(handed)
    apc = SimpleNamespace(hook=hook, idx=None)
    return SimpleNamespace(backend=SimpleNamespace(apc=apc, inner=None), lc=_LC(bound, users), stats={}, log=print)


def test_candidates_order_and_skips(monkeypatch):
    now = time.monotonic()
    handed = [("a", (now - 5, 100, [1] * 100, b"")), ("b", (now - 4, 100, [2] * 100, b"")), ("old", (now - 500, 100, [3] * 100, b"")),
              ("c", (now - 3, 100, [4] * 100, b"")), ("d", (now - 2, 100, [5] * 100, b""))]  # fmt: skip
    pp = _pp(handed, bound={"a"})
    PL4._DONE.pop(id(pp), None)
    got = [c[0] for c in PL4.candidates(pp, n=2, max_age=120)]
    assert got == ["b", "c"]  # (a bound, old expired, oldest-first, at most 2)
    PL4._DONE[id(pp)] = {"b": now}
    assert [c[0] for c in PL4.candidates(pp, n=2, max_age=120)] == ["c", "d"]  # (b prepared already)


class _Idx:
    """a lookup-only index stand-in: counts lookups; any pin / reserve / bind call fails the test"""

    def __init__(self):
        self.rows, self.margin, self.chunk, self._lock, self.lookups = 2, 128, 512, threading.RLock(), 0

    def _lookup_row(self, ri, digests, n, max_hit):
        self.lookups += 1
        blk = SimpleNamespace(pages=[10 + ri, 11 + ri])
        return (1024 if ri == 1 else 512), [blk]

    def __getattr__(self, k):
        raise AssertionError(f"prep touched index state: {k}")


class _View:
    def __init__(self):
        self.calls = []

    def prep_rebuild(self, *a):
        self.calls.append(a)
        return 3


def test_prep_auto_lookup_only_and_free_users():
    idx = _Idx()
    kv, kb = _View(), _View()
    st = SimpleNamespace(kv_cache=kv, key_block=kb, U=2)
    pp = SimpleNamespace(
        backend=SimpleNamespace(apc=SimpleNamespace(idx=idx), inner=SimpleNamespace(store=st)), lc=_LC(users={3})
    )
    got = PL4.prep_auto(pp, "r", torch.arange(2000), 2000, b"")
    assert got == dict(h=1024, row=1, pieces=3 + 3)  # (row 1 deepest; its users 2 free, 3 bound: one key prep)
    assert kv.calls[0][:2] == (1024, 0) and torch.equal(kv.calls[0][2], torch.tensor([11, 12])) and kv.calls[0][3] == 1
    assert kb.calls == [(1024, 0, 0)]
    assert idx.lookups == 2


def test_prep_cache_bounded():
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    c = {}
    for i in range(100):
        PV._prep_put(c, i, [i])
    assert len(c) == PV._PREP_MAX and min(c) == 100 - PV._PREP_MAX
