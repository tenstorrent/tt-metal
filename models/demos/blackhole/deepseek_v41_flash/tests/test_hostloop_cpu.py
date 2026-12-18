# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of the DSV41_HOSTLOOP_* levers (tt/hostloop.py): each must give the device the same values as the stock path.

- TABLE: the kept page table equals ``PagedKVPool.table_host``'s stock build after every kind of page-list change (grow, rollback, release,
  admit, a list replaced or edited in place), for page lists up to the per-user limit.
- FILL: the grouped draft copy writes the same verify block as ``lazy_draft.fill_block`` (mixed, cut and zero draft counts, bucket rows).
- PREWAIT: the early ensure covers what the round's own ``_ensure`` then asks for at every k <= K, so that call allocates nothing and
  uploads nothing; rows that are padding or not live are handled as ``_spec_verify`` would.
- the switch file overrides the env flags.
"""

import random
import types

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import hostloop as HLP
from models.demos.blackhole.deepseek_v41_flash.tt import lazy_draft as LZ
from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops
from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageAllocator


def _pool(rows=4, T=4, num_pages=4096, max_pages=600):
    """A PagedKVPool without a device: the host side only (allocators, table, ensure); uploads are counted."""
    p = paged_ops.PagedKVPool.__new__(paged_ops.PagedKVPool)
    p.T, p.rows, p.B, p.max_pages = T, rows, rows * T, max_pages
    p.allocs = [PageAllocator(num_pages, 128, max_pages) for _ in range(rows)]
    p.syncs = 0

    def sync():
        p.syncs += 1

    p.sync_page_table = sync
    return p


def _stock(p):
    return torch.cat([a.page_table(list(range(r * p.T, (r + 1) * p.T)), p.max_pages) for r, a in enumerate(p.allocs)])


@pytest.fixture
def flags(monkeypatch):
    monkeypatch.delenv("DSV41_HOSTLOOP_SWITCH", raising=False)

    def set_(**kw):
        for k in ("PREWAIT", "TABLE", "FILL"):
            monkeypatch.setitem(HLP._ENV, k, bool(kw.get(k, False)))

    return set_


def test_table_kept_equals_stock(flags):
    rng = random.Random(1)
    flags(TABLE=True)
    p = _pool()
    for b in range(p.B):
        p.allocs[b // p.T].admit(b, rng.randrange(1, 20000))
    for step in range(400):
        b = rng.randrange(p.B)
        a = p.allocs[b // p.T]
        op = rng.random()
        if b not in a.pages:
            a.admit(b, rng.randrange(1, 40000))
        elif op < 0.5:
            a.grow(b, a.length[b] + rng.randrange(1, 300), 22)
        elif op < 0.65:
            a.rollback(b, max(1, a.length[b] - rng.randrange(0, 400)), 22)
        elif op < 0.72:
            a.release(b)
        elif op < 0.8:
            a.pages[b] = list(reversed(a.pages[b]))  # (a list replaced: adopt)
        elif op < 0.88 and a.pages[b]:
            a.pages[b][rng.randrange(len(a.pages[b]))] += 0  # (same values in place: nothing to rebuild)
            j = rng.randrange(len(a.pages[b]))
            a.pages[b][j], a.pages[b][0] = a.pages[b][0], a.pages[b][j]  # (edited in place)
        if step % 3 == 0:
            got = p.table_host()
            assert torch.equal(got, _stock(p)), step
            assert got.dtype == torch.int32 and got.data_ptr() != p._tab.data_ptr()  # (callers get their own tensor)
    flags(TABLE=False)
    assert torch.equal(p.table_host(), _stock(p))


def test_table_row_too_long_raises_like_stock(flags):
    flags(TABLE=True)
    p = _pool(max_pages=8)
    p.allocs[0].pages[0] = list(range(9))
    # (the rel CPU suites run pytest with --noconftest: no expect_error fixture there)
    with pytest.raises(RuntimeError):  # allow-pytest.raises: --noconftest
        _stock(p)
    with pytest.raises(RuntimeError):  # allow-pytest.raises: --noconftest
        p.table_host()
    p.allocs[0].pages[0] = list(range(8))
    assert torch.equal(p.table_host(), _stock(p))  # (the row that raised is rebuilt)


def test_table_other_allocator_uses_stock(flags):
    class Own(PageAllocator):
        def page_table(self, users, max_pages=None):
            return torch.zeros(len(users), max_pages, dtype=torch.int32)

    flags(TABLE=True)
    p = _pool(rows=1)
    p.allocs = [Own(64, 128, p.max_pages)]
    assert p._table_inc() is None
    assert torch.equal(p.table_host(), torch.zeros(p.T, p.max_pages, dtype=torch.int32))


@pytest.mark.parametrize("seed", range(20))
def test_fill_grouped_equals_stock(seed):
    rng = random.Random(seed)
    U, K = 16, 5
    n = rng.choice([4, 6])
    drafts = torch.randint(0, 129280, (U, K), dtype=torch.int32)
    users = rng.sample(range(U), rng.randrange(0, U + 1))
    rows, nv = [], {}
    for i, p in enumerate(users):
        rows.append((i, p, rng.randrange(1000), rng.randrange(64) if rng.random() < 0.3 else p))
        nv[i] = rng.choice([0, 1, 2, 3, 5, 5, 5, n - 1])
    rows = list({r[3]: r for r in rows}.values())  # (one block row per runner row)
    nv_l = [nv.get(i, 0) for i in range(len(users))]
    X0 = torch.randint(0, 9, (64, n), dtype=torch.long)
    X1 = X0.clone()
    LZ.fill_block(X0, rows, drafts, nv_l, n)
    HLP.fill_block(X1, rows, drafts, nv_l, n)
    assert torch.equal(X0, X1) and X1.dtype == torch.long


class _Gen:
    def __init__(self, pool, live, phys):
        self.m = types.SimpleNamespace(pool=pool, B=pool.B)
        self.slots = types.SimpleNamespace(live=set(live), phys=list(phys))


def _ensure_as_round(pool, base_users, n):
    """SpecRunner._ensure of the base runner: base over every model user, block width n."""
    pool.ensure(base_users + n, lookahead=n + 16)


@pytest.mark.parametrize("seed", range(10))
def test_prewait_covers_the_round_ensure(seed):
    rng = random.Random(seed)
    pool = _pool(num_pages=8192, max_pages=2000)
    pool.ensure = types.MethodType(paged_ops.PagedKVPool.ensure, pool)
    W = 16
    phys = list(range(pool.B))
    rng.shuffle(phys)
    live = rng.sample(range(pool.B), 12)
    for p in range(pool.B):
        pool.allocs[p // pool.T].admit(p, 1)
    gen = _Gen(pool, live, phys)
    K = 5
    for _ in range(30):
        sp = torch.full((W, K + 1), -1, dtype=torch.long)
        base = torch.zeros(pool.B, dtype=torch.long)
        for i in range(W):
            if phys[i] in live:
                pos = rng.randrange(0, 200000)
                sp[i] = pos + torch.arange(K + 1)
                base[phys[i]] = pos
        tokens = torch.zeros(W, K + 1, dtype=torch.long)
        assert HLP.prewait_ensure(gen, tokens, sp)
        before = [list(a.pages.get(b, [])) for b in range(pool.B) for a in [pool.allocs[b // pool.T]]]
        s0 = pool.syncs
        for k in (1, 3, 5):  # whatever k the drafter's confidences pick
            _ensure_as_round(pool, base, k + 1)
        after = [list(a.pages.get(b, [])) for b in range(pool.B) for a in [pool.allocs[b // pool.T]]]
        assert after == before and pool.syncs == s0


def test_prewait_leaves_a_dead_row_to_the_verify():
    pool = _pool()
    calls = []
    pool.ensure = lambda *a, **k: calls.append(a)
    gen = _Gen(pool, live=[0, 1], phys=list(range(pool.B)))
    sp = torch.tensor([[5], [7], [9], [-1]])
    assert not HLP.prewait_ensure(
        gen, torch.zeros(4, 4), sp
    )  # row 2 -> user 2 is not live: the verify raises, nothing done here
    assert calls == []
    sp = torch.tensor([[5], [7], [-1], [-1]])
    assert HLP.prewait_ensure(gen, torch.zeros(4, 4), sp)
    (pos,) = calls[0]
    assert pos[:3].tolist() == [9, 11, 4] and int(pos[3:].max()) == 4


def test_switch_file(tmp_path, monkeypatch, flags):
    flags(PREWAIT=False, TABLE=True, FILL=False)
    sw = tmp_path / "sw"
    monkeypatch.setenv("DSV41_HOSTLOOP_SWITCH", str(sw))
    monkeypatch.setitem(HLP._SW, "t", -1.0)
    assert HLP.on("TABLE") and not HLP.on("PREWAIT")  # (missing file: the env values)
    sw.write_bytes(b"1\n")
    monkeypatch.setitem(HLP._SW, "t", -1.0)
    assert HLP.on("PREWAIT") and HLP.on("FILL") and HLP.on("TABLE")
    sw.write_bytes(b"0")
    monkeypatch.setitem(HLP._SW, "t", -1.0)
    assert not HLP.on("TABLE")


def test_prefeed_copy_traces(monkeypatch):
    """PREFEED's copy traces (SpecRunner.pf_capture / pf_upload / release, ttnn stubbed): one trace per (B2 pack of the source runner,
    prepared runner); pf_upload replays the pair's trace, runs the eager program for a pair without one; a runner's release frees the
    traces it is the source of and only those."""
    from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM

    log = []
    ids = iter(range(100, 1000))
    cap = {
        "on": False,
        "cache": set(),
    }  # (a program cache: a program first seen inside a capture fails, as on the device)

    def begin(md, cq_id=0):
        cap["on"] = True
        log.append("begin")
        return next(ids)

    def end(md, tid, cq_id=0):
        cap["on"] = False
        log.append(("end", tid))

    def copy(ctrl, pack, params, U, n, U_src):
        key = (U_src, U, n)
        if cap["on"] and key not in cap["cache"]:
            raise RuntimeError("Cannot load new binaries during trace capture")
        cap["cache"].add(key)
        log.append(("eager", id(pack)) if not cap["on"] else ("captured", id(pack)))

    monkeypatch.setattr(SM.ttnn, "begin_trace_capture", begin, raising=False)
    monkeypatch.setattr(SM.ttnn, "end_trace_capture", end, raising=False)
    monkeypatch.setattr(SM.ttnn, "synchronize_device", lambda md: None, raising=False)
    monkeypatch.setattr(
        SM.ttnn, "execute_trace", lambda md, tid, cq_id=0, blocking=False: log.append(("exec", tid)), raising=False
    )
    monkeypatch.setattr(SM.ttnn, "release_trace", lambda md, tid: log.append(("release", tid)), raising=False)
    monkeypatch.setattr(SM.ttnn, "copy_host_to_device_tensor", lambda h, d: log.append("write"), raising=False)
    monkeypatch.setattr(SM.ttnn, "from_torch", lambda t, **k: object(), raising=False)
    monkeypatch.setattr(SM.ttnn, "ShardTensor2dMesh", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(HLP, "prefeed_ok", lambda *a, **k: True)
    monkeypatch.setattr(HLP, "prefeed_copy", copy)
    m = types.SimpleNamespace(log=print)

    def runner(k, U):
        r = SM.SpecRunner.__new__(SM.SpecRunner)
        r.m, r.md, r.k, r.n, r.U, r.rows, r.cols, r.B, r.split_tail = m, None, k, k + 1, U, 4, 8, 4 * U, True
        r.log = lambda s: None
        r.dec = types.SimpleNamespace(ctrl=types.SimpleNamespace(shape=(4 * U * (k + 1), 32)))
        r.pf_params = object()
        r.tr = {None: {"pack_b2": object()}, 1024: {"pack_b2": object(), "pack_b2m": object()}}
        return r

    r3, r5, r1 = runner(3, 4), runner(5, 4), runner(3, 1)
    m._pf_runners = [r3, r5]
    r3.pf_capture()
    r5.pf_capture()
    assert len(m._pf_tids) == 3 * 2 * 2
    m._pf_runners.append(
        r1
    )  # (a bucket runner prepared and captured later: no program of its pairs compiled beforehand)
    r1.pf_capture()
    tids = m._pf_tids
    assert (
        len(tids) == 12 + 3 * 3 + 2 * 3
    )  # (+ r1's packs into all three, + r3's / r5's packs into r1; every pair warmed first)
    pk = r3.tr[1024]["pack_b2m"]
    X, base, params = (
        torch.zeros(16, 6, dtype=torch.long),
        torch.zeros(16, dtype=torch.long),
        torch.zeros(16, 2, dtype=torch.int32),
    )
    log.clear()
    r5.pf_upload(X, base, params, pk, 4, src_runner=r3)
    assert ("exec", tids[(id(pk), id(r5), id(r3))]) in log and not any(
        isinstance(e, tuple) and e[0] == "eager" for e in log
    )
    log.clear()
    other = object()
    r5.pf_upload(X, base, params, other, 4, src_runner=r3)
    assert ("eager", id(other)) in log
    r3.release = SM.SpecRunner.release.__get__(r3)
    log.clear()
    r3.release()
    rel = [e[1] for e in log if isinstance(e, tuple) and e[0] == "release"]
    assert len(rel) == 9 and all(k[2] != id(r3) for k in tids) and len(tids) == 18
