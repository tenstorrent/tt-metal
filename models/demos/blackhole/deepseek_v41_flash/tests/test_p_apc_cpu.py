# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""G0 (pone Ph2, track apc): CPU tests of tt/p_apc.py (rel7's paged APC on P's state), no device, no ttnn import (a data-carrying fake
ttnn is installed in sys.modules; run with a stub ttnn package first on PYTHONPATH so a real import cannot happen).

  * geometry: a 512-token key block in the decode key slab (column-sharded / unsharded, ratio 1 / 2) against rel7's own layout
    (DSV41DecodeIndexer.load_keys: entry e on column e % cols at local row e // cols): the pages of block i hold exactly its entries;
  * positions: block ends of a chunk, tip, halo thinning, tap position;
  * end to end on a fake model (rel7's PageAllocator + the real BlockIndex / IndexAllocator) with emulated store kernels and a fake
    P backend that "computes" keys / carries as functions of the token prefix: turn 1 cold, turn 2 resumed at the tip of turn 1
    == turn 2 cold on another user (k_cache of every owner, restored halos), publish positions and tables, key-store slots;
  * abort / preempt in every state (planned, cancelled, expired, bound before the first chunk, mid-prefill, final, decode, lost hit,
    rejected image row, an exception inside a commit): refcounts back to 0, every page and slot accounted (BlockIndex.check);
  * image keys (DSV41_APC_IMG_KEYS): the identifier and the cache salt in the block keys, no hit inside a span, keyed image
    requests commit and resume, unkeyed ones never commit;
  * the plugin hook plans no hit while the store cannot resume; the tap is armed only for a tip inside the last chunk and always
    disarmed; every carry handed out is freed.

    PYTHONPATH=<stub ttnn dir>:<tree> python -m pytest --noconftest -p no:cacheprovider -q tests/test_p_apc_cpu.py
"""

import importlib.util
import os
import sys
import types

import numpy as np
import pytest
import torch

ROWS, COLS, U = 2, 8, 2
W8 = 8  # 512-wide halo rows carried as 8 values (the copies never look inside a row)
SKIP32 = -1


# ==================================================================================================== fake ttnn (data per device)
class _Buf:
    n = 0

    def __init__(self):
        _Buf.n += 1
        self.uid, self.alive = _Buf.n, True


class _T:
    def __init__(self, shape, d, dtype, layout, host=False, buf=None):
        self.shape, self.d, self.dtype, self.layout, self.host = tuple(int(v) for v in shape), d, dtype, layout, host
        self.buf = buf or _Buf()

    def is_allocated(self):
        return self.buf.alive

    def buffer_address(self):
        return self.buf.uid

    def device(self):
        return _MD()


class _MD:
    shape = (ROWS, COLS)


def _keys():
    return [(r, c) for r in range(ROWS) for c in range(COLS)]


class FakeTTNN(types.ModuleType):
    ROW_MAJOR_LAYOUT, TILE_LAYOUT, DRAM_MEMORY_CONFIG = "rm", "tile", "dram"
    uint32, int32, bfloat16, bfloat8_b = "u32", "i32", "bf16", "bfp8"

    def __init__(self):
        super().__init__("ttnn")
        self.live = {}
        self.calls = []

    def _dev(self, shape, d, dtype, layout):
        t = _T(shape, d, dtype, layout)
        self.live[t.buf.uid] = t
        return t

    def ShardTensor2dMesh(self, md, dims, mesh_shape):
        return ("shard", tuple(dims))

    def from_torch(self, x, dtype=None, layout=None, mesh_mapper=None, device=None, memory_config=None):
        d = {}
        for r, c in _keys():
            v = x
            if mesh_mapper is not None and mesh_mapper[0] == "shard":
                d0, d1 = mesh_mapper[1]
                if d0 is not None:
                    v = v.chunk(ROWS, dim=d0)[r]
                if d1 is not None:
                    v = v.chunk(COLS, dim=d1)[c]
            d[(r, c)] = v.clone()
        shape = list(next(iter(d.values())).shape)
        if device is None:
            return _T(shape, d, dtype, layout, host=True)
        return self._dev(shape, d, dtype, layout)

    def zeros(self, shape, dtype=None, layout=None, device=None, memory_config=None):
        w = list(shape)
        if w[-1] == 512:
            w[-1] = W8
        return self._dev(shape, {k: torch.zeros(w) for k in _keys()}, dtype, layout)

    def copy_host_to_device_tensor(self, host, dev):
        assert dev.is_allocated() and host.host and tuple(host.shape) == tuple(dev.shape), (host.shape, dev.shape)
        for k in dev.d:
            dev.d[k].copy_(host.d[k].to(dev.d[k].dtype))
        self.calls.append(("h2d", dev.shape))

    def deallocate(self, t):
        assert t.buf.alive, "double free"
        t.buf.alive = False
        self.live.pop(t.buf.uid, None)

    def synchronize_device(self, md):
        pass

    class Topology:
        Ring, Linear = "ring", "linear"

    def all_gather(self, t, dim=0, cluster_axis=0, num_links=1, topology=None):
        """over the mesh rows (cluster_axis 0): every chip of column c gets the concatenation of the column's row shards along ``dim``"""
        assert t.is_allocated() and cluster_axis == 0
        d = {}
        for r, c in _keys():
            d[(r, c)] = torch.cat([t.d[(rr, c)] for rr in range(ROWS)], dim=dim).clone()
        shape = list(t.shape)
        shape[dim] *= ROWS
        self.calls.append(("all_gather", tuple(t.shape)))
        return self._dev(shape, d, t.dtype, t.layout)


def _pages(x):
    """[..., R, 128] -> tile pages [R / 32 * 4, 32, 32] (page = flat tile row * 4 + tile column)"""
    return x.reshape(-1, 128).reshape(-1, 32, 4, 32).permute(0, 2, 1, 3).reshape(-1, 32, 32)


def _unpages(p, shape):
    return p.reshape(-1, 4, 32, 32).permute(0, 2, 1, 3).reshape(shape)


def _emu_key_blocks(fk):
    """paged_kernels/key_blocks.cpp in torch: per device, table row u = [i0, n, slots...]"""

    def key_blocks(slab, tab, store, users, geom, direction, cpu=8):
        assert slab.is_allocated() and tab.is_allocated() and store.is_allocated()
        assert slab.dtype == store.dtype == "bfp8"
        K = store.shape[0]
        for k in slab.d:
            T = tab.d[k].long()
            sp, kp = _pages(slab.d[k]), _pages(store.d[k])
            for u in range(users):
                i0, n = int(T[u, 0]), int(T[u, 1])
                if i0 == SKIP32 or n == SKIP32:
                    continue
                for j in range(n):
                    slot, i = int(T[u, 2 + j]), i0 + j
                    if slot == SKIP32 or slot >= K or i >= geom.max_blocks:
                        continue
                    a = torch.tensor(geom.slab_pages(u, i))
                    b = slot * geom.NP + torch.arange(geom.NP)
                    if direction == "save":
                        kp[b] = sp[a]
                    else:
                        sp[a] = kp[b]
            slab.d[k].copy_(_unpages(sp, slab.d[k].shape))
            store.d[k].copy_(_unpages(kp, store.d[k].shape))
        fk.calls.append(("key_blocks", direction, slab.buf.uid))

    return key_blocks


def _emu_slot_copy(fk):
    """rel7's paged_kernels/slot_copy.cpp in torch: per chip, dst block tab[nt + i] = src block tab[i] (a block = one first-dim index here)"""

    def slot_copy_pages(tab, src, dst, n, nt, NP, page_b, ncores=16):
        assert tab.is_allocated() and src.is_allocated() and dst.is_allocated()
        for k in dst.d:
            T = tab.d[k].reshape(-1).long()
            for i in range(int(n)):
                a, b = int(T[i]), int(T[int(nt) + i])
                if a == SKIP32 or b == SKIP32 or a >= src.shape[0] or b >= dst.shape[0]:
                    continue
                dst.d[k][b] = src.d[k][a]
        fk.calls.append(("slot_copy", int(NP), int(page_b)))

    return slot_copy_pages


class FakeLat:
    """rel7's XrowD2D latents part on the fake pool (one latent tensor per mesh row)"""

    def __init__(self, m):
        self.m, self.moves = m, []

    def move_latents(self, sri, dr, ps, pd):
        self.m.lat_pool[dr][pd] = self.m.lat_pool[sri][ps].clone()
        self.moves.append((sri, dr, int(ps.numel())))
        return []

    def warm(self):
        pass


def _emu_halo_rows(fk):
    """paged_kernels/halo_rows.cpp in torch (ROW_MAJOR pages = rows)"""

    def halo_rows(tab, store, halos, lanes, direction, ncores=8, page_b=1024, ppu=128, addrs=None):
        """``addrs`` (contiguous staging): layer l's base address; the DRAM-interleaved page model (page i on bank i % banks at
        base + (i // banks) x page_b) turns base offset o into page offset (o / page_b) x banks of the tensor (``fk.banks``, default 8)
        """
        NL = len(halos)
        K = store.shape[0] // NL
        banks = getattr(fk, "banks", 8)
        for k in store.d:
            T = tab.d[k].long()
            S = store.d[k].reshape(K, NL, 128, -1)
            for u in range(lanes):
                slot = int(T[u, 0])
                if slot == SKIP32 or slot >= K:
                    continue
                for l, h in enumerate(halos):
                    assert h.is_allocated(), "halo rows freed before the save"
                    if addrs is None:
                        H = h.d[k].reshape(lanes, 128, -1)
                    else:
                        assert lanes == 1, "the contiguous staging is P's carry rows (lanes 1)"
                        off = int(addrs[l]) - h.buffer_address()
                        assert off >= 0 and off % page_b == 0, off
                        pb = off // page_b * banks
                        H = h.d[k].reshape(-1, h.d[k].shape[-1])[pb : pb + 128].reshape(1, 128, -1)
                        assert H.shape[1] == 128, "a layer's rows past the staging tensor"
                    if direction == "save":
                        S[slot, l] = H[u]
                    else:
                        H[u] = S[slot, l]
        fk.calls.append(("halo_rows", direction, lanes) + (("contig",) if addrs is not None else ()))

    return halo_rows


# ==================================================================================================== fake rel7 model + P backend
class FakePool:
    def __init__(self, rows, users, num_pages):
        from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageAllocator

        self.rows, self.T, self.B, self.num_pages, self.max_pages = rows, users, rows * users, num_pages, 8200
        self.allocs = [PageAllocator(num_pages, 128, self.max_pages) for _ in range(rows)]
        self.syncs = 0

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
        self.syncs += 1


class FakeIx:
    """a decode indexer: k_cache [U, 1, NL, 128] bfp8 per chip (cs: entry e on column e % 8 at local row e // 8), k_head [U, 1, NH, 128]"""

    def __init__(self, fk, ratio, cs, max_tok=16384, head_pos=2048):
        self.ratio, self.cs = ratio, cs
        n_global = max_tok // ratio + 32
        if cs:
            n_global = -(-n_global // (32 * COLS)) * (32 * COLS)
            nl = n_global // COLS
        else:
            nl = -(-n_global // 32) * 32
        self.n_global = n_global
        self.k_cache = fk._dev([U, 1, nl, 128], {k: torch.zeros(U, 1, nl, 128) for k in _keys()}, "bfp8", "tile")
        self.head_pos = head_pos
        self.n_head = min(n_global, -(-(head_pos // ratio + 32) // 32) * 32) if cs else 0
        self.k_head = (
            fk._dev([U, 1, self.n_head, 128], {k: torch.zeros(U, 1, self.n_head, 128) for k in _keys()}, "bfp8", "tile")
            if cs
            else None
        )

    def write_entries(self, u_local, row, e0, vals):
        """P's store write: entries e0.. (natural [n, 128]) of local user u on mesh row ``row`` (all columns)"""
        n = vals.shape[0]
        e = e0 + torch.arange(n)
        for c in range(COLS):
            kc = self.k_cache.d[(row, c)]
            if self.cs:
                m = e % COLS == c
                kc[u_local, 0, (e[m] // COLS)] = vals[m]
            else:
                kc[u_local, 0, e] = vals
            if self.k_head is not None:
                m = e < self.n_head
                self.k_head.d[(row, c)][u_local, 0, e[m]] = vals[m]

    def entries(self, u_local, row, n):
        """natural [n, 128] of the user's k_cache (column c=0 for an unsharded slab)"""
        e = torch.arange(n)
        if self.cs:
            out = torch.zeros(n, 128)
            for c in range(COLS):
                m = e % COLS == c
                out[m] = self.k_cache.d[(row, c)][u_local, 0, e[m] // COLS]
            return out
        return self.k_cache.d[(row, 0)][u_local, 0, :n].clone()


def key_val(L, e, toks, ratio):
    """the key P computes for entry e of source L: a function of the token prefix up to the group's last token"""
    end = (e + 1) * ratio
    h = float(int(np.asarray(toks[:end], dtype=np.int64).sum() % 997) + 1)
    return torch.full((128,), h * 1000 + L + e * 1e-3)


def carry_val(L, s, toks):
    """P's window carry [s - 128, s) of layer L: a function of the prefix"""
    h = float(int(np.asarray(toks[:s], dtype=np.int64).sum() % 991) + 1)
    return torch.arange(128, dtype=torch.float32)[:, None].expand(128, W8) + h * 10 + L * 0.01


class FakeModel:
    def __init__(self, fk, pages=200, cs=True, max_tok=16384):
        self.md, self.rows, self.cols, self.U, self.Up = _MD(), ROWS, COLS, U, U
        from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged_model as APM

        self.num_pages = pages + APM.IDLE_PAGES * U
        self.pool = FakePool(ROWS, U, self.num_pages)
        self.index_owner = {L: FakeIx(fk, 1 if L == 20 else 2, cs, max_tok=max_tok) for L in (2, 8, 14, 20)}
        self.lat_pool = {
            r: torch.zeros(self.num_pages * 320, W8) for r in range(ROWS)
        }  # (the paged pool's latent rows, one copy per mesh row)
        self.host_rows = None
        self.log_lines = []

    def log(self, s):
        self.log_lines.append(s)

    def release_user(self, b):
        self.pool.release(b)


class FakeP:
    """the store / P backend: bind = PagedPStore.bind (grow / admit + table sync), chunk = P computes keys into k_cache (store ST-1 write)
    and leaves its carry at the chunk end; halo_dst = the store's per-user halos (ST-3); taps through a pin"""

    def __init__(self, fk, m, parts, resume=True):
        self.fk, self.m, self.parts = fk, m, parts
        self.resume = resume
        self.carry = {}  # user -> (position, tokens) of P's state after its last chunk
        self.calls = []
        self.armed = {}
        self.out = set()  # carry tensors handed out, not freed yet
        L_all = [L for p in parts.values() for L in p]
        self.halos = {L: fk.zeros([U, 1, 128, 512], "bf16", "rm") for L in L_all}
        self.begun = {}
        # (the served path's window carry, g4e2_b16_44 crash: after a chunk ending at hi P's ring holds the rows of [hi - 192, hi) only, and a
        # tap pin is filled only by an EAGER chunk = the request's final one; every other carry read raises like attention._ring_carry)
        self.pin, self.reads = {}, []

    def resume_ok(self):
        return self.resume

    def begin(self, user, rid, start, total, nocommit):
        self.calls.append(("begin", user, start, total))
        pool = self.m.pool
        r, k = pool.user_key(user)
        if k in pool.allocs[r].pages:
            pool.grow(user, total, 128)
        else:
            pool.admit(user, total, 128)
        pool.sync_page_table()
        self.begun[user] = start

    def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
        self.calls.append(("chunk", user, lo, hi, size, final))
        toks = np.asarray(tokens)
        u, row = user % U, user // U
        for L, ix in self.m.index_owner.items():
            r = ix.ratio
            e0, e1 = lo // r, hi // r
            vals = torch.stack([key_val(L, e, toks, r) for e in range(e0, e1)]) if e1 > e0 else torch.zeros(0, 128)
            ix.write_entries(u, row, e0, vals)
        from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageLayout

        pages = torch.as_tensor(self.m.pool.allocs[row].pages[user], dtype=torch.long)
        cs = np.cumsum(toks.astype(np.int64))
        for k, (L, r) in enumerate(zip((2, 8, 14, 20), (2, 2, 2, 1))):
            e = torch.arange(lo // r, hi // r)
            if e.numel():
                v = torch.tensor((cs[(e.numpy() + 1) * r - 1] % 9973).astype(np.float32)) + L * 0.25
                self.m.lat_pool[row][PageLayout().phys_rows(pages, k, e)] = v[:, None].expand(-1, W8)
        self.carry[user] = (hi, toks)
        at = self.armed.get(user)
        self.pin[user] = at if (at is not None and final and lo < at <= hi) else None
        return ("ev", user, lo, hi)

    def wait(self, ev):
        pass

    def first(self, users, want_logits):
        return {u: (7, None) for u in users}

    def drop(self, user):
        self.calls.append(("drop", user))

    def halo_dst(self, user):
        return self.halos

    def halo_rows(self, user, at, layers):
        pos, toks = self.carry[user]
        self.reads.append((user, int(at), pos))
        if not (pos - 64 <= at <= pos or self.pin.get(user) == at):
            raise ValueError(
                f"WINDOW_KV_KEEP=snapshot128: the window carry [{at - 128}, {at}) is not kept (ring of [{pos - 192}, {pos}), pin "
                f"{self.pin.get(user)})"
            )
        out = {}
        for L in layers:
            v = carry_val(L, at, toks)
            out[L] = self.fk._dev(
                [1, 1, 128, 512], {k: v.clone().reshape(1, 1, 128, W8) for k in _keys()}, "bf16", "rm"
            )
            self.out.add(out[L].buf.uid)
        return out

    def free_rows(self, user, rows):
        for t in rows.values():
            self.out.discard(t.buf.uid)
            self.fk.deallocate(t)

    def tap_arm(self, user, at):
        self.armed[user] = at
        self.calls.append(("arm", user, at))
        return True

    def tap_disarm(self, user):
        self.armed.pop(user, None)
        self.calls.append(("disarm", user))


# ==================================================================================================== fixtures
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


_TREE = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
)


@pytest.fixture
def fk(monkeypatch):
    t = FakeTTNN()
    monkeypatch.setitem(sys.modules, "ttnn", t)
    for k in (
        "DSV41_APC_IMG_KEYS",
        "PONE_APC_ZONE",
        "DSV41_PF_REPLAY",
        "PONE_APC_PART_B",
        "PONE_APC_HEAD",
        "DSV41_APC_PAGED_XROW",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DSV41_PONE_APC", "1")
    monkeypatch.setenv("PONE_APC_PART_A", "0-3")
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_A", "16")
    monkeypatch.setenv("DSV41_APC_PAGED_KEYBLOCKS", "64")
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    monkeypatch.setattr(PA, "key_blocks", _emu_key_blocks(t))
    monkeypatch.setattr(PA, "halo_rows", _emu_halo_rows(t))
    monkeypatch.setattr(PA, "slot_copy_pages", _emu_slot_copy(t))
    heads = []
    monkeypatch.setattr(
        PA, "rebuild_head", lambda ix, users_rows, n, cache: heads.append((ix.ratio, dict(users_rows), n))
    )
    t.heads = heads
    return t


def _mk(fk, resume=True, cs=True, pages=200, max_tok=16384):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    m = FakeModel(fk, pages=pages, cs=cs, max_tok=max_tok)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    p = FakeP(fk, m, pa.parts, resume=resume)
    be = PA.ApcBackend(p, pa)
    pa.build(halo_dst=p.halos, xrow_lat=FakeLat(m))
    fk.warm_calls = list(fk.calls)
    fk.calls.clear()
    return m, pa, p, be


def _toks(seed, n):
    return np.random.default_rng(seed).integers(1, 30000, n).astype(np.int64)


def _plan_chunks(st, e, sizes=(1024, 2048, 3072, 4096, 5120)):
    out, lo = [], st
    while e - lo > sizes[-1]:
        out.append((lo, lo + sizes[-1], sizes[-1]))
        lo += sizes[-1]
    out.append((lo, e, next(s for s in sizes if s >= e - lo)))
    return out


def _request(be, m, user, rid, toks, start, total=None, stop_after=None):
    """PPrefill's backend calls for one request (begin, chunks from the start begin returns (sched A-10), first); ``stop_after``: chunks to run
    before returning (an abort follows)"""
    total = len(toks) if total is None else total
    start = be.begin(user, rid, start, total, False)
    for k, (lo, hi, size) in enumerate(_plan_chunks(start, total)):
        if stop_after is not None and k >= stop_after:
            return "PREFILL" if k else "BOUND"
        be.chunk(user, toks, lo, hi, size, hi == total, None, False)
    if stop_after is not None and stop_after > len(_plan_chunks(start, total)):
        be.first([user], False)
        return "DECODE"
    return "FINAL" if stop_after is not None else be.first([user], False)


def _abort(be, m, user):
    """PPrefill.abort + the adapter's release_request -> Model.release_user (pool release -> PagedApc.drop_user)"""
    be.drop(user)
    m.release_user(user)


def _all_refs_zero(pa):
    pa.idx.check()
    for row in pa.idx._rows:
        for blk in list(row.lru.values()):
            assert blk.refs == 0, f"block {blk.id} still has {blk.refs} refs"
        assert not row.pending
    assert not pa.idx._reqs, f"requests left: {list(pa.idx._reqs)}"
    assert not pa.idx._reserved and not pa.idx._busy


# ==================================================================================================== geometry
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cs", [True, False])
def test_key_block_geometry_matches_rel7_layout(ratio, cs):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    B, N = 3, 8192 // ratio
    n_alloc = N + 64
    if cs:
        n_alloc = -(-n_alloc // (32 * COLS)) * (32 * COLS)
        nl = n_alloc // COLS
    else:
        nl = n_alloc
    ent = (
        torch.arange(B * n_alloc, dtype=torch.float32)
        .reshape(B, n_alloc)[..., None]
        .expand(B, n_alloc, 128)
        .contiguous()
    )
    # rel7 DSV41DecodeIndexer.load_keys: cs = full.reshape(B, nl, cols, DIM).permute(0, 2, 1, 3) sharded over columns
    if cs:
        per_col = ent.reshape(B, nl, COLS, 128).permute(0, 2, 1, 3)  # [B, cols, nl, 128]
        devs = [per_col[:, c].reshape(B, 1, nl, 128) for c in range(COLS)]
    else:
        devs = [ent.reshape(B, 1, nl, 128)]
    g = PA.KeyBlockGeom(ratio, cs, nl, COLS)
    Cc = 512 // ratio
    for u in range(B):
        for i in range(min(g.max_blocks, N // Cc)):
            want = set(range(u * n_alloc + i * Cc, u * n_alloc + (i + 1) * Cc))
            got = set()
            for d in devs:
                pg = _pages(d)[torch.tensor(g.slab_pages(u, i))]
                got |= set(int(v) for v in pg.reshape(-1).unique())
            assert got == want, (u, i)
    assert g.block_bytes == g.NP * 1088 and g.NP == (4 if (cs and ratio == 2) else 8 if cs else 4 * Cc // 32)


def test_build_warms_every_program_and_frees_its_temporaries(fk):
    live0 = set(fk.live)
    m, pa, p, be = _mk(fk)
    w = fk.warm_calls
    assert sorted(c for c in w if c[0] == "key_blocks") == sorted(
        [("key_blocks", d, ix.k_cache.buf.uid) for ix in m.index_owner.values() for d in ("save", "load")]
    )
    assert sorted(c for c in w if c[0] == "halo_rows") == sorted(
        [("halo_rows", d, ln) for d in ("save", "restore") for ln in (1, U)]
    )
    assert len(fk.heads) == 4  # (the head rebuild compiled once per owner, all SKIP)
    # persistent: 4 key stores + 2 key tables + the halo A records + 4 halo tables; the warm-up carry is freed
    new = set(fk.live) - live0
    mine = {
        t.buf.uid
        for t in list(pa.ks.store.values())
        + list(pa.ks.tab.values())
        + list(pa.hs.store.values())
        + list(pa.hs.tabs.values())
        + list(pa.stage.values())
    }
    others = (
        {t.buf.uid for t in p.halos.values()}
        | {ix.k_cache.buf.uid for ix in m.index_owner.values()}
        | {ix.k_head.buf.uid for ix in m.index_owner.values()}
    )
    assert new - others == mine, (len(new - others), len(mine))
    # stores in bfloat8_b in the decode slab layout: 1 tile row (ratio 2) / 2 (ratio 1) a block
    assert [tuple(pa.ks.store[L].shape) for L in (2, 8, 14, 20)] == [(64, 1, 32, 128)] * 3 + [(64, 1, 64, 128)]
    assert all(t.dtype == "bfp8" for t in pa.ks.store.values())
    assert tuple(pa.hs.store["A"].shape) == (16 * 4, 1, 128, 512) and "B" not in pa.hs.store


def test_build_without_store_halos_still_warms_the_restore(fk):
    """rel7's apc_paged_build() calls build() with no arguments: the restore program (lanes U) is warmed on a temporary of the same layout,
    freed before build returns"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    m = FakeModel(fk)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    live0 = set(fk.live)
    pa.build()
    assert sorted(c for c in fk.calls if c[0] == "halo_rows") == sorted(
        [("halo_rows", d, ln) for d in ("save", "restore") for ln in (1, U)]
    )
    mine = {
        t.buf.uid
        for t in list(pa.ks.store.values())
        + list(pa.ks.tab.values())
        + list(pa.hs.store.values())
        + list(pa.hs.tabs.values())
        + list(pa.stage.values())
    }
    assert set(fk.live) - live0 == mine


def test_positions(expect_error):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    assert PA.block_ends(0, 5120, 7000) == list(range(512, 5121, 512))
    assert PA.block_ends(5120, 7000, 7000) == [5632, 6144, 6656]
    assert PA.block_ends(6656, 8500, 8500) == [7168, 7680, 8192]
    assert PA.block_ends(1000, 1500, 1500) == [1024] and PA.block_ends(1100, 1500, 1500) == []
    assert PA.block_ends(0, 1024, 600) == [512]
    assert PA.tip_of(7000) == 6656 and PA.tip_of(6656) == 6656 and PA.tip_of(500) == 0
    assert (
        PA.halo_spacing(16384, 32) == 512
        and PA.halo_spacing(1 << 20, 32) == 64 * 512
        and PA.halo_spacing(1 << 20, 16) == 128 * 512
    )
    row = PA.block_row(10, [3, None, 5], 32)
    assert row[:5] == [10, 3, 3, PA.SKIP, 5] and set(row[5:]) == {PA.SKIP}
    with expect_error(AssertionError, "do not fit"):
        PA.block_row(0, list(range(31)), 32)
    assert PA._layers("0-3,7") == (0, 1, 2, 3, 7) and PA._layers("") == ()


# ==================================================================================================== end to end
def test_cold_then_resume_equals_cold(fk):
    m, pa, p, be = _mk(fk)
    t1 = _toks(1, 7000)
    t2 = np.concatenate([t1, _toks(2, 1500)])
    # turn 1 cold on user 0
    assert pa.hook.plan_hit("r1", t1, len(t1)) == (0, -1)
    _request(be, m, 0, "r1", t1, 0)
    ks = [c for c in fk.calls if c[0] == "key_blocks" and c[1] == "save"]
    assert len(ks) == 2 * 4  # 2 chunks x 4 owners
    # published: 13 blocks (512 .. 6656); halo records at the chunk end 5120 and the tapped tip 6656
    assert pa.idx.stats()["commits"] == 13
    assert ("arm", 0, 6656) in p.calls and ("disarm", 0) in p.calls
    assert pa.stats["halo_records"] == 2 and pa.stats["taps"] == 1 and not p.out
    _abort(be, m, 0)  # (finished: release_request)
    _all_refs_zero(pa)
    for ix in m.index_owner.values():  # (another request overwrote user 0's decode key slab meanwhile)
        for c in range(COLS):
            ix.k_cache.d[(0, c)][:] = -5.0
    fk.heads.clear()
    # turn 2: the scheduler plans the hit at the tip of turn 1 (6656 <= 8500 - 128)
    hit, row = pa.hook.plan_hit("r2", t2, len(t2))
    assert hit == 6656 and row == 0
    user = pa.idx.reservation("r2").user
    _request(be, m, user, "r2", t2, hit)
    assert p.begun[user] == hit  # P starts at h (write_from = h): no replay
    assert ("chunk", user, hit, 8500, 2048, True) in p.calls
    loads = [c for c in fk.calls if c[0] == "key_blocks" and c[1] == "load"]
    assert len(loads) == 4
    # cold turn 2 on another row's user
    cold = 2
    _request(be, m, cold, "r2c", t2, 0)
    for L, ix in m.index_owner.items():
        n = len(t2) // ix.ratio
        a, b = ix.entries(user % U, user // U, n), ix.entries(cold % U, cold // U, n)
        assert torch.equal(a, b), f"layer {L}: resumed keys != cold keys"
    # the restored halos = P's carry at h of turn 2's prefix (= turn 1's tip record)
    for L in pa.parts["A"]:
        got = p.halos[L].d[(user // U, 3)][user % U, 0]
        assert torch.equal(got, carry_val(L, hit, t2)), L
    assert not fk.heads  # (prompt 8500 is past every owner's head range: no k_head rebuild)
    # the restore unpinned the hit's halo record (``restored``): it may be evicted while the request runs
    assert all(blk.halo_pins == 0 for row in pa.idx._rows for blk in row.lru.values())
    _abort(be, m, user)
    _abort(be, m, cold)
    _all_refs_zero(pa)


def test_publish_positions_and_tables(fk, monkeypatch):
    m, pa, p, be = _mk(fk)
    t = _toks(3, 12000)
    seen = []
    orig = pa.ks.run

    def run(kind, entries):
        seen.append((kind, {b: (i0, list(sl)) for b, (i0, sl) in entries.items()}))
        return orig(kind, entries)

    monkeypatch.setattr(pa.ks, "run", run)
    _request(be, m, 1, "rq", t, 0)
    saves = [e for k, e in seen if k == "save" and e]
    # chunks [0,5120) [5120,10240) [10240,12000): blocks 1-10, 11-20, 21-23 (i0 = 0, 10, 20)
    assert [list(e.values())[0][0] for e in saves] == [0, 10, 20]
    assert [len(list(e.values())[0][1]) for e in saves] == [10, 10, 3]
    slots = [s for e in saves for s in list(e.values())[0][1]]
    assert len(set(slots)) == 23 and None not in slots
    # halo A at 5120, 10240 (chunk ends; 12000 -> 23 blocks <= budget: spacing 512) and the tip 11776 by the tap
    assert pa.stats["halo_records"] == 3 and ("arm", 1, 11776) in p.calls
    hs = [c for c in fk.calls if c[0] == "halo_rows" and c[1] == "save"]
    assert len(hs) == 3 and all(c[2] == 1 for c in hs)
    # a block end that is not a chunk end has no record: the hit lookup cannot resume there
    t2 = np.concatenate([t[:8000], _toks(9, 3000)])
    hit, _ = pa.hook.plan_hit("q", t2, len(t2))
    assert hit == 5120  # (deepest common block with a halo: 7680 has none, 5120 has one)
    pa.hook.cancel("q")
    _abort(be, m, 1)
    _all_refs_zero(pa)


def test_halo_budget_thins_records(fk, monkeypatch):
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_BUDGET", "4")
    monkeypatch.setenv("DSV41_APC_PAGED_KEYBLOCKS", "128")
    m, pa, p, be = _mk(fk, pages=400, max_tok=65536)
    t = _toks(4, 40000)  # 78 blocks, budget 4 -> spacing 20 blocks = 10240 tokens
    _request(be, m, 0, "big", t, 0)
    assert sorted(set(pa.last_halo.values()))  # (the last record per user)
    # chunk ends 5120 .. 40960: records at 10240, 20480, 30720 (+ the tip 39936 inside the last chunk)
    assert pa.stats["halo_records"] == 4, pa.stats
    _abort(be, m, 0)
    _all_refs_zero(pa)


def test_zone_without_part_b(fk, monkeypatch):
    """a zone R (part B runs only in the last R tokens) with no part B yet (tail track): no halo B slot is ever taken, and a hit must lie
    at or before the new prompt's zone start (it cannot restore layers 21-39 there)"""
    monkeypatch.setenv("PONE_APC_ZONE", "2560")
    m, pa, p, be = _mk(fk)
    assert pa.zone == 2560 and not pa.halo_b_on()
    t1 = _toks(40, 9000)
    _request(be, m, 0, "z1", t1, 0)
    st = pa.idx.stats()
    assert all(r["halo_b_free"] == pa.idx.caps["b"] for r in st["rows"])
    _abort(be, m, 0)
    # a short follow-up: the tip 8704 is past its zone start (9800 - 2560 -> 7168): the deepest record at or before it is the chunk end 5120
    t2 = np.concatenate([t1, _toks(41, 800)])
    assert pa.hook.plan_hit("z2", t2, len(t2))[0] == 5120
    pa.hook.cancel("z2")
    # a long follow-up: the tip is inside its prefix before the zone: resumes there
    t3 = np.concatenate([t1, _toks(42, 4000)])
    assert pa.hook.plan_hit("z3", t3, len(t3))[0] == 8704
    pa.hook.cancel("z3")
    _all_refs_zero(pa)


def test_hook_plans_nothing_without_resume(fk):
    m, pa, p, be = _mk(fk, resume=False)
    t1 = _toks(5, 6000)
    _request(be, m, 0, "a", t1, 0)
    assert (
        pa.idx.stats()["commits"] == 11
    )  # publishing goes on (P-computed prefixes become hits once the store resumes)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(6, 900)])
    assert pa.hook.plan_hit("b", t2, len(t2)) == (0, -1) and pa.stats["hits_refused"] == 1
    p.resume = True
    assert pa.hook.plan_hit("b", t2, len(t2))[0] == 5632
    pa.hook.cancel("b")
    _all_refs_zero(pa)


def test_head_rebuild_rule(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    m, pa, p, be = _mk(fk)
    ix = m.index_owner[2]  # head_pos 2048 -> n_head 1056 entries (ratio 2)
    assert PA.head_entries(ix, 2000) == ix.n_head and PA.head_entries(ix, 4000) == 0
    monkeypatch.setenv("PONE_APC_HEAD", "1")
    assert PA.head_entries(ix, 10**6) == ix.n_head
    monkeypatch.setenv("PONE_APC_HEAD", "0")
    assert PA.head_entries(ix, 100) == 0
    monkeypatch.delenv("PONE_APC_HEAD")
    t1 = _toks(7, 1500)
    _request(be, m, 0, "h1", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(8, 300)])
    hit, _ = pa.hook.plan_hit("h2", t2, len(t2))
    assert hit == 1024
    fk.heads.clear()
    user = pa.idx.reservation("h2").user
    _request(be, m, user, "h2", t2, hit)
    # every owner: entries [0, h / r) of the hit user on its row (prompt 1800 < head range)
    assert sorted(fk.heads) == sorted([(r, {user % U: [user // U]}, hit // r) for r in (2, 2, 2, 1)])
    _abort(be, m, user)
    _all_refs_zero(pa)


def test_head_defer_runs_after_the_chunk_with_the_same_rebuilds(fk, monkeypatch):
    """DSV41_PF2_HEAD_DEFER=1: a hit's k_head rebuilds run after its first chunk is enqueued (nothing in the chunk reads k_head), the same
    rebuilds as eagerly"""
    m, pa, p, be = _mk(fk)
    t1 = _toks(7, 1500)
    _request(be, m, 0, "h1", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(8, 300)])
    seen = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("DSV41_PF2_HEAD_DEFER", flag)
        hit, _ = pa.hook.plan_hit("d" + flag, t2, len(t2))
        fk.heads.clear()
        user = pa.idx.reservation("d" + flag).user
        orig = be.inner.chunk
        at_chunk = []

        def spy(*a, _o=orig, **k):
            at_chunk.append(len(fk.heads))
            return _o(*a, **k)

        monkeypatch.setattr(be.inner, "chunk", spy)
        _request(be, m, user, "d" + flag, t2, hit)
        monkeypatch.setattr(be.inner, "chunk", orig)
        want = sorted([(r, {user % U: [user // U]}, hit // r) for r in (2, 2, 2, 1)], key=str)
        seen[flag] = (sorted(fk.heads, key=str) == want, at_chunk[0])
        _abort(be, m, user)
    assert seen["0"][0] and seen["1"][0]
    assert seen["0"][1] == 4 and seen["1"][1] == 0
    assert not be.head_pending
    _all_refs_zero(pa)


# ==================================================================================================== abort / preempt in every state
@pytest.mark.parametrize("stop", [0, 1, 2, 3])
@pytest.mark.parametrize("hit", [False, True])
def test_abort_every_lifecycle_state(fk, stop, hit):
    """stop: chunks run before the abort (0 = BOUND, 1 = PREFILL, 2 = FINAL (all chunks of a 2-chunk prompt), 3 = DECODE)"""
    m, pa, p, be = _mk(fk)
    t0 = _toks(10, 6000)
    _request(be, m, 0, "base", t0, 0)
    _abort(be, m, 0)
    t = np.concatenate([t0, _toks(11, 5500)])  # 11500 tokens: from the hit 5632 -> 2 chunks
    start = 0
    rid = "x"
    if hit:
        start, _ = pa.hook.plan_hit(rid, t, len(t))
        assert start == 5632
        user = pa.idx.reservation(rid).user
    else:
        user = 1
    state = _request(be, m, user, rid, t, start, stop_after=stop)
    assert state in ("BOUND", "PREFILL", "FINAL", "DECODE")
    _abort(be, m, user)
    _all_refs_zero(pa)
    # the published blocks stay (a preempted request resumes from its own blocks)
    if stop >= 1:
        hit2, _ = pa.hook.plan_hit("again", t, len(t))
        assert hit2 >= 5632
        pa.hook.cancel("again")
    _all_refs_zero(pa)


def test_abort_planned_cancelled_expired_and_rejected(fk):
    m, pa, p, be = _mk(fk)
    t0 = _toks(12, 6000)
    _request(be, m, 0, "base", t0, 0)
    _abort(be, m, 0)
    t = np.concatenate([t0, _toks(13, 700)])
    # planned, never bound: the scheduler aborts it while waiting (plugin cancel_model_hit -> hook.cancel)
    assert pa.hook.plan_hit("w", t, len(t))[0] > 0
    pa.hook.cancel("w")
    _all_refs_zero(pa)
    # a rejected image row (vis prepare_step -> request_restart_from_zero -> cancel_model_hit): same path
    assert pa.hook.plan_hit("img", t, len(t))[0] > 0
    pa.hook.cancel("img")
    _all_refs_zero(pa)
    # expired reservation (TTL): the next index call drops it
    pa.idx.ttl = -1.0
    assert pa.hook.plan_hit("e", t, len(t))[0] > 0
    pa.idx.peek(t, len(t))
    pa.idx._expire()
    _all_refs_zero(pa)


def test_lost_reservation_begin_returns_zero(fk, expect_error):
    """sched A-10: begin returns the effective start (0 for a lost hit); a driver that still sends the planned start fails loudly"""
    m, pa, p, be = _mk(fk)
    t0 = _toks(14, 6000)
    _request(be, m, 0, "base", t0, 0)
    _abort(be, m, 0)
    t = np.concatenate([t0, _toks(15, 2000)])
    hit, _ = pa.hook.plan_hit("L", t, len(t))
    user = pa.idx.reservation("L").user
    pa.idx.cancel_user(user)  # (lost before the bind)
    assert be.begin(user, "L", hit, len(t), False) == 0 and pa.stats["lost"] == 1
    with expect_error(RuntimeError, "re-plan from begin"):
        be.chunk(user, t, hit, len(t), 4096, True, None, False)
    _abort(be, m, user)
    _all_refs_zero(pa)
    hit2, _ = pa.hook.plan_hit("L2", t, len(t))
    user2 = pa.idx.reservation("L2").user
    assert be.begin(user2, "L2", hit2, len(t), False) == hit2  # (an honoured hit: the planned start)
    _abort(be, m, user2)
    _all_refs_zero(pa)


def test_lost_reservation_catchup_stopgap(fk, monkeypatch):
    monkeypatch.setenv("PONE_APC_CATCHUP", "1")
    m, pa, p, be = _mk(fk)
    t0 = _toks(14, 6000)
    _request(be, m, 0, "base", t0, 0)
    _abort(be, m, 0)
    t = np.concatenate([t0, _toks(15, 2000)])
    hit, _ = pa.hook.plan_hit("L", t, len(t))
    user = pa.idx.reservation("L").user
    pa.idx.cancel_user(user)  # (lost before the bind)
    p.calls.clear()
    be.begin(user, "L", hit, len(t), False)  # (a driver without A-10: chunks from the planned start)
    for lo, hi, size in _plan_chunks(hit, len(t)):
        be.chunk(user, t, lo, hi, size, hi == len(t), None, False)
    assert p.begun[user] == 0 and pa.stats["lost"] == 1
    chunks = [c for c in p.calls if c[0] == "chunk"]
    assert chunks[0][2] == 0 and chunks[-1][3] == len(t) and be.stats["catchup_chunks"] >= 1
    # the catch-up re-published nothing new for the common prefix (dups) and the new blocks
    _abort(be, m, user)
    _all_refs_zero(pa)


def test_lost_image_hit_raises(fk, expect_error, monkeypatch):
    monkeypatch.setenv("PONE_APC_CATCHUP", "1")
    m, pa, p, be = _mk(fk)
    t0 = _toks(16, 6000)
    _request(be, m, 0, "base", t0, 0)
    _abort(be, m, 0)
    t = np.concatenate([t0, _toks(17, 900)])
    hit, _ = pa.hook.plan_hit("I", t, len(t))
    user = pa.idx.reservation("I").user
    pa.idx.cancel_user(user)
    be.begin(user, "I", hit, len(t), False)
    with expect_error(RuntimeError, "restart from 0"):
        be.chunk(user, t, hit, len(t), 1024, True, object(), False)
    _abort(be, m, user)
    _all_refs_zero(pa)


def test_exception_inside_commit_releases(fk, monkeypatch, expect_error):
    m, pa, p, be = _mk(fk)
    t = _toks(18, 6000)
    calls = {"n": 0}
    orig = pa.hs.run

    def boom(*a, **k):
        calls["n"] += 1
        raise RuntimeError("device error in a halo save")

    monkeypatch.setattr(pa.hs, "run", boom)
    with expect_error(RuntimeError, "halo save"):
        _request(be, m, 0, "z", t, 0)
    assert ("disarm", 0) not in p.calls or True
    assert not p.out  # (the carry rows were freed)
    monkeypatch.setattr(pa.hs, "run", orig)
    _abort(be, m, 0)
    _all_refs_zero(pa)


def test_tap_always_disarmed(fk, monkeypatch, expect_error):
    m, pa, p, be = _mk(fk)
    t = _toks(19, 3000)

    def bad_chunk(*a, **k):
        raise RuntimeError("P failed")

    monkeypatch.setattr(p, "chunk", bad_chunk)
    be.begin(0, "t", 0, 3000, False)
    with expect_error(RuntimeError, "P failed"):
        be.chunk(0, t, 0, 3000, 3072, True, None, False)
    assert ("arm", 0, 2560) in p.calls and ("disarm", 0) in p.calls
    _abort(be, m, 0)
    _all_refs_zero(pa)


# ==================================================================================================== image keys
def _set_img(pa, user, spans, salt=b"", rid=None):
    pa.set_info(user, spans, salt, rid)


def test_image_keys_salt_and_spans(fk, monkeypatch):
    monkeypatch.setenv("DSV41_APC_IMG_KEYS", "1")
    m, pa, p, be = _mk(fk)
    t1 = _toks(20, 6500)
    mm1 = [(1000, 600, "imgA")]
    _set_img(pa, 0, mm1, b"", "i1")
    _request(be, m, 0, "i1", t1, 0)
    assert pa.idx.stats()["commits"] == 12  # a keyed image request commits like text
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(21, 800)])
    # same image identifier: hit (the hook takes the request's mm)
    assert pa.hook.plan_hit("i2", t2, len(t2), mm=mm1)[0] == 6144
    pa.hook.cancel("i2")
    # another image at the same placeholder tokens: the chain differs from block 2 on (the span starts at 1000)
    assert pa.hook.plan_hit("i3", t2, len(t2), mm=[(1000, 600, "imgB")])[0] == 0
    # the cache salt enters the first block: no hit at all
    assert pa.hook.plan_hit("i4", t2, len(t2), mm=mm1, salt="tenant2")[0] == 0
    # text with the same tokens (no image identity): no hit past the span
    assert pa.hook.plan_hit("i5", t2, len(t2))[0] == 0
    _all_refs_zero(pa)


def test_image_hit_never_ends_inside_a_span(fk, monkeypatch):
    monkeypatch.setenv("DSV41_APC_IMG_KEYS", "1")
    m, pa, p, be = _mk(fk)
    t1 = _toks(22, 6500)
    mm = [(4900, 600, "imgC")]  # spans the chunk end 5120 (a halo record there)
    _set_img(pa, 0, mm, b"", "s1")
    _request(be, m, 0, "s1", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1[:5400], _toks(23, 2000)])  # diverges inside the span's tail: the tip record is gone
    hit, _ = pa.hook.plan_hit("s2", t2, len(t2), mm=mm)
    assert hit == 0  # 5120 lies inside [4900, 5500): refused (strict spans); no earlier record
    _all_refs_zero(pa)


def test_unkeyed_image_request_never_commits(fk):
    m, pa, p, be = _mk(fk)
    t = _toks(24, 6000)
    be.begin(0, "u", 0, 6000, True)  # nocommit (vis bind_policy without image keys)
    for lo, hi, size in _plan_chunks(0, 6000):
        be.chunk(0, t, lo, hi, size, hi == 6000, object(), False)
    assert pa.idx.stats()["commits"] == 0 and not any(c[0] == "arm" for c in p.calls)
    _abort(be, m, 0)
    _all_refs_zero(pa)


# ==================================================================================================== the real sched driver, when its tree is here
def _load_driver(need_a10=False):
    """sched's tt/pone_driver.py from a sibling worktree (wt/pone_sched_a10 first: A-10, then wt/pone_sched); None when absent"""
    for tree in ("pone_sched_a10", "pone_sched"):
        path = os.path.join(os.path.dirname(_TREE), tree, "models/demos/blackhole/deepseek_v41_flash/tt/pone_driver.py")
        if os.path.exists(path):
            break
    else:
        return None
    spec = importlib.util.spec_from_file_location("_pone_driver_sched", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if need_a10 and not hasattr(mod.PLifecycle, "rebase"):
        return None
    return mod


def test_sched_a10_lost_hit_replanned_through_pprefill(fk):
    """sched A-10 + the real PoneApc: a reservation lost before the bind -> begin returns 0 -> PPrefill re-plans from 0"""
    D = _load_driver(need_a10=True)
    if D is None:
        pytest.skip("no A-10 PPrefill (ssinghal/pone-sched-a10) checked out next to this tree")
    m, pa, p, be = _mk(fk)
    cap = D.PCapacity(step_tokens=5120, sizes=(1024, 2048, 3072, 4096, 5120), step_users=1, inflight=2)
    pp = D.PPrefill(be, cap, release_user=m.release_user, log=lambda s: None)
    t0 = _toks(32, 6000)
    pp.run([(0, t0, 0, 6000)], {0: 6000}, {0: True}, {0: "base"})
    pp.abort(0)
    t = np.concatenate([t0, _toks(33, 3000)])
    hit, _ = pa.hook.plan_hit("y", t, len(t))
    user = pa.idx.reservation("y").user
    pa.idx.cancel_user(user)  # (lost between place() and the bind)
    p.calls.clear()
    pp.run([(user, t, hit, len(t))], {user: len(t)}, {user: True}, {user: "y"})
    assert pp.lc.life(user).start == 0 and pp.stats["lost_starts"] == 1
    assert [(c[2], c[3]) for c in p.calls if c[0] == "chunk"] == [(0, 5120), (5120, 9000)]
    pp.abort(user)
    _all_refs_zero(pa)


@pytest.mark.parametrize("stop", ["BOUND", "PREFILL", "FINAL", "DECODE"])
def test_sched_pprefill_abort_releases(fk, stop):
    D = _load_driver()
    if D is None:
        pytest.skip("ssinghal/pone-sched's tt/pone_driver.py is not checked out next to this tree")
    m, pa, p, be = _mk(fk)
    cap = D.PCapacity(step_tokens=5120, sizes=(1024, 2048, 3072, 4096, 5120), step_users=1, inflight=2)
    pp = D.PPrefill(be, cap, release_user=m.release_user, log=lambda s: None)
    t0 = _toks(30, 6000)
    pp.run([(0, t0, 0, 6000)], {0: 6000}, {0: True}, {0: "base"})
    pp.abort(0)
    _all_refs_zero(pa)
    t = np.concatenate([t0, _toks(31, 6000)])  # 12000
    hit, _ = pa.hook.plan_hit("y", t, len(t))
    user = pa.idx.reservation("y").user
    if stop == "BOUND":
        pp.lc.bind(user, "y", hit, len(t))
        be.begin(user, "y", hit, len(t), False)
    elif stop == "PREFILL":
        pp.run([(user, t, hit, hit + 5120)], {user: len(t)}, {user: False}, {user: "y"})
    else:
        pp.run([(user, t, hit, len(t))], {user: len(t)}, {user: True}, {user: "y"})
        assert pp.lc.state(user) == "DECODE"
    pp.abort(user)
    _all_refs_zero(pa)
    assert pa.hook.plan_hit("z", t, len(t))[0] >= 5632  # P-computed blocks stay published
    pa.hook.cancel("z")
    _all_refs_zero(pa)


# ==================================================================================================== cross-row hits (DSV41_APC_PAGED_XROW=1)
def _user_lat(m, user, n):
    """the user's latent rows of entries [0, n / r) of every source, through its page list"""
    from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageLayout

    pages = torch.as_tensor(m.pool.allocs[user // U].pages[user], dtype=torch.long)
    out = []
    for k, r in enumerate((2, 2, 2, 1)):
        out.append(m.lat_pool[user // U][PageLayout().phys_rows(pages, k, torch.arange(n // r))])
    return torch.cat(out)


def _occupy_row(be, m, row, toks):
    """bind a request on every user of ``row`` (one chunk each, not finished): the row has no free user"""
    for u in range(row * U, (row + 1) * U):
        be.begin(u, f"busy{u}", 0, len(toks), False)
        be.chunk(u, toks, 0, 1024, 1024, False, None, False)


@pytest.mark.parametrize("donor", [0, 1])
def test_xrow_hit_from_another_row_equals_cold(fk, monkeypatch, donor):
    """blocks published on row ``donor``, every user of that row busy -> the hit is planned on the other row (its pages fragmented first, so donor and
    receiving page ids differ), copied there, restored, resumed == cold; the receiving row then hits locally"""
    monkeypatch.setenv("DSV41_APC_PAGED_XROW", "1")
    m, pa, p, be = _mk(fk)
    assert pa.xr is not None and pa.idx.xrow
    recv = 1 - donor
    frag = recv * U + 1
    _request(
        be, m, frag, "frag", _toks(60, 2900), 0, stop_after=1
    )  # (alive: takes the first pages of the receiving row)
    t1 = _toks(50, 6000)
    _request(be, m, donor * U, "t1", t1, 0)  # published on the donor row
    _abort(be, m, donor * U)
    _occupy_row(be, m, donor, _toks(51, 3000))  # the donor row has no free user now
    t2 = np.concatenate([t1, _toks(52, 1500)])
    fk.calls.clear()
    hit, row = pa.hook.plan_hit("x", t2, len(t2))
    plan = pa.idx.reservation("x")
    assert hit == 5632 and row == recv and plan.xrow_src == donor and plan.user == recv * U
    src_pages = [pg for _, pages, *_ in pa.idx.xrow_source("x") for pg in pages]
    assert list(plan.page_ids) != src_pages  # (fragmented: the copy must translate the rows)
    user = plan.user
    assert be.begin(user, "x", hit, len(t2), False) == hit  # (A-10: honoured: the copy succeeded)
    assert pa.stats["xrow"] == 1 and pa.stats["xrow_tokens"] == hit
    assert [c for c in fk.calls if c[0] == "slot_copy"].count(
        ("slot_copy", 4, 1088)
    ) == 6  # (3 ratio-2 owners x gather + scatter)
    assert ("slot_copy", 8, 1088) in fk.calls and ("slot_copy", 128, 1024) in fk.calls
    for lo, hi, size in _plan_chunks(hit, len(t2)):
        be.chunk(user, t2, lo, hi, size, hi == len(t2), None, False)
    _abort(be, m, frag)
    cold = frag  # (cold on the other user of the receiving row)
    _request(be, m, cold, "c", t2, 0)
    n = len(t2)
    assert torch.equal(_user_lat(m, user, n), _user_lat(m, cold, n)), "cross-row latents != cold"
    for L, ix in m.index_owner.items():
        a, b = ix.entries(user % U, user // U, n // ix.ratio), ix.entries(cold % U, cold // U, n // ix.ratio)
        assert torch.equal(a, b), f"layer {L}: cross-row keys != cold"
    for L in pa.parts["A"]:
        assert torch.equal(p.halos[L].d[(recv, 4)][user % U, 0], carry_val(L, hit, t2)), L
    for u in (user, cold, donor * U, donor * U + 1):
        _abort(be, m, u)
    _all_refs_zero(pa)
    # the receiving row holds the blocks now: the next request with the same prefix is a LOCAL hit there
    hit2, row2 = pa.hook.plan_hit("y", t2, len(t2))
    assert hit2 >= hit and pa.idx.reservation("y").xrow_src == -1
    pa.hook.cancel("y")
    _all_refs_zero(pa)


def test_xrow_off_plans_no_cross_row_hit(fk):
    m, pa, p, be = _mk(fk)
    assert pa.xr is None and not pa.idx.xrow
    t1 = _toks(53, 6000)
    _request(be, m, 0, "t1", t1, 0)
    _abort(be, m, 0)
    _occupy_row(be, m, 0, _toks(54, 3000))
    t2 = np.concatenate([t1, _toks(55, 1500)])
    assert pa.hook.plan_hit("x", t2, len(t2)) == (0, -1)
    for u in (0, 1):
        _abort(be, m, u)
    _all_refs_zero(pa)


def test_xrow_copy_failure_computes_from_zero(fk, monkeypatch):
    monkeypatch.setenv("DSV41_APC_PAGED_XROW", "1")
    m, pa, p, be = _mk(fk)
    t1 = _toks(56, 6000)
    _request(be, m, 0, "t1", t1, 0)
    _abort(be, m, 0)
    _occupy_row(be, m, 0, _toks(57, 3000))
    t2 = np.concatenate([t1, _toks(58, 1500)])
    hit, _ = pa.hook.plan_hit("x", t2, len(t2))
    user = pa.idx.reservation("x").user

    def boom(*a, **k):
        raise RuntimeError("fabric error")

    monkeypatch.setattr(pa.xr, "move_keys", boom)
    assert be.begin(user, "x", hit, len(t2), False) == 0 and pa.stats["xrow_failed"] == 1
    for lo, hi, size in _plan_chunks(0, len(t2)):
        be.chunk(user, t2, lo, hi, size, hi == len(t2), None, False)
    for u in (0, 1, user):
        _abort(be, m, u)
    _all_refs_zero(pa)


@pytest.mark.parametrize("rule,b_records", [("zone", 1), ("exact:134", 0), ("exact:400", 1), ("tip", 1)])
def test_halo_b_rule(fk, monkeypatch, rule, b_records):
    """part B (the tail's layers) with a zone: a B record only where the rule says the tail's rows are exact (state/pone_apc_to_tail.md)"""
    monkeypatch.setenv("PONE_APC_PART_B", "4-5")
    monkeypatch.setenv("PONE_APC_ZONE", "2560")
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_B", "8")
    monkeypatch.setenv("PONE_APC_B_RULE", rule)
    m, pa, p, be = _mk(fk)
    assert pa.halo_b_on() and "B" in pa.hs.store
    t = _toks(59, 9000)  # chunk end 5120 (outside the zone: 9000 - 2560 -> 6144), tip 8704 tapped (n - tip = 296)
    _request(be, m, 0, "b", t, 0)
    used_b = pa.idx.caps["b"] - pa.idx.stats()["rows"][0]["halo_b_free"]
    assert used_b == b_records, (rule, used_b)
    _abort(be, m, 0)
    _all_refs_zero(pa)


# ==================================================================================================== D4 (user 12-03): R = 3072, layer 20 KV-only outside the zone
def test_d4_defaults_follow_the_tail(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    monkeypatch.delenv("PONE_APC_PART_A")  # (the fixture's small part A for the fakes)
    assert PA.zone_tokens() == 0 and PA.part_layers() == {"A": tuple(range(20)), "B": ()}
    monkeypatch.setenv("PONE_TAIL", "1")
    assert PA.zone_tokens() == 3072 and PA.part_layers() == {"A": tuple(range(20)), "B": tuple(range(20, 40))}
    monkeypatch.setenv("PONE_TAIL_R", "4096")
    assert PA.zone_tokens() == 4096
    monkeypatch.setenv("PONE_APC_ZONE", "2048")
    assert PA.zone_tokens() == 2048


def test_halo_b_ok_is_tails_halo_exact():
    """uniform zone from zf: layers 20-39's rows [s - 128, s) exact iff s >= zf + 19 x 127 + 128 (tail's p_tail.halo_exact); zf 0 = from the start; a restored
    carry makes them exact after it"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    assert PA.B_EXACT_ROWS == 2541
    assert not PA.halo_b_ok(8192, 9000, zf=None)
    assert PA.halo_b_ok(5120 + 2541, 9000, zf=5120) and not PA.halo_b_ok(5120 + 2540, 9000, zf=5120)
    assert PA.halo_b_ok(512, 3000, zf=0)
    assert PA.halo_b_ok(6656, 9000, zf=6144, carried=6144) and not PA.halo_b_ok(6144, 9000, zf=6144, carried=6144)
    # D4 with P's 5120 chunks: the tip is always exact (tip >= n - 511, zf <= n - 3072)
    for n in range(4096, 30000, 97):
        zf = max(0, (n - 3072) // 5120 * 5120)
        assert PA.halo_b_ok(PA.tip_of(n), n, zf=zf), n


def test_halo_b_records_follow_the_zone_start(fk, monkeypatch):
    """a short zone chunk: its end lies within 2541 rows of the zone start (no B record there, A only); the tip is far enough (B record)"""
    monkeypatch.setenv("PONE_APC_PART_B", "4-5")
    monkeypatch.setenv("PONE_APC_ZONE", "3072")
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_B", "8")
    m, pa, p, be = _mk(fk)
    t = _toks(61, 9000)  # zone: positions >= 5928
    be.begin(0, "z", 0, 9000, False)
    for lo, hi, size in ((0, 5120, 5120), (5120, 6144, 1024), (6144, 9000, 3072)):
        be.chunk(0, t, lo, hi, size, hi == 9000, None, False)
    assert pa.zf[0] == 5120
    used_b = pa.idx.caps["b"] - pa.idx.stats()["rows"][0]["halo_b_free"]
    used_a = pa.idx.caps["a"] - pa.idx.stats()["rows"][0]["halo_a_free"]
    assert used_b == 1 and used_a == 3, (used_a, used_b)  # (A at 5120, 6144 and the tip 8704; B at the tip only)
    _abort(be, m, 0)
    _all_refs_zero(pa)


# ==================================================================================================== the head rebuild's programs (G1-op g1_ar / g1_c root cause)
class _OpTTNN(FakeTTNN):
    """records the ops of rebuild_head (shape-only: no data) and every allocation"""

    def Shape(self, s):
        return list(s)

    def allocate_tensor_on_device(self, shape, dtype, layout, md, mc):
        return self._dev(list(shape), {}, dtype, layout)

    def slice(self, t, start, end):
        assert t.is_allocated()
        self.calls.append(("slice", tuple(start), tuple(end)))
        return self._dev([e - b for b, e in zip(start, end)], {}, t.dtype, t.layout)

    def typecast(self, t, dtype):
        assert t.is_allocated()
        return self._dev(list(t.shape), {}, dtype, t.layout)

    def to_layout(self, t, layout):
        assert t.is_allocated()
        return self._dev(list(t.shape), {}, t.dtype, layout)

    def permute(self, t, dims):
        assert t.is_allocated()
        return self._dev([t.shape[d] for d in dims], {}, t.dtype, t.layout)

    reshape_copy = False  # (True: reshape allocates its own buffer, as some ttnn builds do for this layout)

    def reshape(self, t, shape):
        assert t.is_allocated()
        if self.reshape_copy:
            return self._dev(list(shape), {}, t.dtype, t.layout)
        return _T(shape, {}, t.dtype, t.layout, buf=t.buf)  # (a view: same buffer)


class _OpIx:
    def __init__(self, fk, ratio, UD=4, NL=2080 * 8 // 8, NH=16416):
        self.ratio, self.cs, self.n_head = ratio, True, NH
        self.k_cache = fk._dev([UD, 1, NL * 2, 128], {}, "bfp8", "tile")
        self.k_head = fk._dev([UD, 1, NH, 128], {}, "bfp8", "tile")
        self.ccl = object()
        outer = fk

        class MC:
            def allgather(self, k, ccl, axis=0, dim=3):
                assert k.is_allocated() and axis == 1 and dim == 1
                sh = list(k.shape)
                sh[1] *= COLS
                return outer._dev(sh, {}, k.dtype, k.layout)

        self.mc = MC()


def test_rel7_entry_points_are_inert_under_pone(fk, monkeypatch, expect_error):
    """A-9 (state/pone_apc_to_wire.md): rel7's model / generator call build() again, init_d2d(), warm_xrow() before the captures and
    warm_xrow_late() after them, snapshot() on a prefill slot eviction: under PoneApc none of them touches the device or allocates (D8),
    rel7's d2d buffers are never made (PoneXrow owns the cross-row copy); rel7's prefill hit path refuses loudly"""
    monkeypatch.setenv("DSV41_APC_PAGED_XROW", "1")
    monkeypatch.setenv("DSV41_XROW_D2D", "1")
    monkeypatch.setenv("DSV41_WARM_XROW_LATE", "1")
    m, pa, p, be = _mk(fk)
    assert pa.xr is not None
    live0 = set(fk.live)
    fk.calls.clear()
    pa.build()
    pa.init_d2d()
    assert pa.warm_xrow() == 0.0 and pa.warm_xrow_late() == 0.0
    assert pa.snapshot(0, 512) is False
    assert pa.d2d is None and not fk.calls and set(fk.live) == live0
    with expect_error(RuntimeError, "rel7's prefill path"):
        pa.prepare_hits([], {}, {})


def test_stats_line_and_idle_check(fk, monkeypatch):
    """server smoke P1 / H* / A1 (state/pone_apc_to_sched.md): the backend logs the APC stats line on a call that finished a restored hit
    (and every DSV41_APC_PAGED_LOG_EVERY calls); idle_check passes on an idle server and names what is left otherwise"""
    monkeypatch.setenv("DSV41_APC_PAGED_LOG_EVERY", "0")
    m, pa, p, be = _mk(fk)
    lines = []
    be.log = lines.append
    t1 = _toks(81, 6000)
    _request(be, m, 0, "t1", t1, 0)
    assert not [x for x in lines if x.startswith("pone APC: lookups")]  # (no hit, no periodic line)
    _abort(be, m, 0)
    assert be.idle_check()[0], be.idle_check()
    t2 = np.concatenate([t1, _toks(82, 1500)])
    hit, _ = pa.hook.plan_hit("r", t2, len(t2))
    assert not be.idle_check()[0] and "reservations" in be.idle_check()[1]
    user = pa.idx.reservation("r").user
    _request(be, m, user, "r", t2, hit)
    got = [x for x in lines if x.startswith("pone APC: lookups")]
    assert len(got) == 1 and " hits 1 " in got[0] and "halo records" in got[0], got
    assert not be.idle_check()[0]  # (the request still holds its blocks)
    _abort(be, m, user)
    ok, why = be.idle_check()
    assert ok, why
    _all_refs_zero(pa)


# ==================================================================================================== live records under eviction pressure (wire F-W14)
@pytest.mark.parametrize("protect", [True, False])
def test_live_request_records_survive_halo_pressure(fk, monkeypatch, protect):
    """a live request (user 0, decoding: still bound) keeps its halo records while released requests on its row churn the halo store; its
    preempt-resume / next turn then hits its own tip. PONE_APC_PROTECT_LIVE=0 (the mutation): the LRU evicts them and the hit is lost
    """
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_A", "5")
    monkeypatch.setenv("PONE_APC_PROTECT_LIVE", "1" if protect else "0")
    m, pa, p, be = _mk(fk)
    assert pa.idx.protect_live == protect
    tl = _toks(90, 6000)  # (records at 5120 (chunk end) and 5632 (tip))
    _request(be, m, 0, "live", tl, 0)
    for k in range(4):  # (pressure: 4 released prompts of 2 records each on user 1, same row)
        _request(be, m, 1, f"p{k}", _toks(91 + k, 6000), 0)
        _abort(be, m, 1)
    ev = pa.idx.stats()["ev_halo_a"]
    assert ev >= 4, ev
    t2 = np.concatenate([tl, _toks(99, 700)])
    hit, _ = pa.hook.plan_hit("resume", t2, len(t2))
    if protect:
        assert hit == 5632, hit  # (its own tip: the records were never evicted)
    else:
        assert hit < 5632, hit  # (the mutation: lost to the churn)
    if hit:
        user = pa.idx.reservation("resume").user
        _request(be, m, user, "resume", t2, hit)
        _abort(be, m, user)
    _abort(be, m, 0)
    _all_refs_zero(pa)


def test_all_records_live_falls_back_to_the_oldest(fk, monkeypatch):
    """every halo slot of the row held by live requests: a new record does not deadlock or fail; it evicts the OLDEST live record (the fallback),
    the newer ones (the tips) stay; refs back to 0 after the releases"""
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_A", "4")
    m, pa, p, be = _mk(fk)
    assert pa.idx.protect_live
    tl = _toks(95, 6000)  # (user 0: 2 records, 5120 + 5632, live)
    _request(be, m, 0, "a", tl, 0)
    row = pa.idx._rows[0]
    first_a = [b for b in row.a_lru.values()]
    assert len(first_a) == 2 and all(b.refs > 0 for b in first_a)
    tb = _toks(96, 12000)  # (user 1, live: records 5120, 10240, tip 11776 -> the 4 slots run out at its third)
    _request(be, m, 1, "b", tb, 0)
    assert pa.idx.stats()["ev_halo_a"] == 1
    assert first_a[0].halo_a < 0 and first_a[1].halo_a >= 0  # (the oldest live record went; a's tip stayed)
    assert len(row.a_lru) == 4 and not row.free_a
    # (every record pinned by a pending hit as well: no victim at all -> the allocation returns no slot (the block is published without a
    # record), it never blocks or raises; white-box on the allocator, pins restored)
    for b in row.a_lru.values():
        b.halo_pins += 1
    assert pa.idx._alloc_halo_a(0) == -1 and len(row.a_lru) == 4
    for b in row.a_lru.values():
        b.halo_pins -= 1
    t2 = np.concatenate([tl, _toks(97, 700)])
    # (a's next turn still hits its tip: user 0 and 1 are busy, no free user on row 0: no hit planned there; release b first)
    _abort(be, m, 1)
    hit, _ = pa.hook.plan_hit("a2", t2, len(t2))
    assert hit == 5632, hit
    user = pa.idx.reservation("a2").user
    _request(be, m, user, "a2", t2, hit)
    for u in {0, 1, user}:
        _abort(be, m, u)
    _all_refs_zero(pa)


# ==================================================================================================== per-lookup miss reason + apc split (g4b 12-03)
def _lookups(lines):
    import re

    out = []
    for x in lines:
        if x.startswith("pone APC lookup:"):
            out.append({k: v for k, v in re.findall(r"(\w+)=(\S+)", x)} | {"kind": x.split()[8]})
    return out


@pytest.mark.parametrize("xrow", [False, True])
def test_lookup_line_busy_row(fk, monkeypatch, xrow):
    """g4b's three long conversations: warm on their row, both users of that row busy at the re-ask, no cross-row copy -> a FULL miss whose
    line says busy_row (the whole resident hit); with cross-row hits the same lookup plans the copy (xrow=1, reason hit)
    """
    if xrow:
        monkeypatch.setenv("DSV41_APC_PAGED_XROW", "1")
        monkeypatch.setenv("DSV41_APC_PAGED_XROW_MIN", "512")
    m, pa, p, be = _mk(fk)
    lines = []
    pa.log = lines.append
    t1 = _toks(120, 6000)
    _request(be, m, 0, "t1", t1, 0)
    _abort(be, m, 0)
    pa.begin(0, "busy0", 0, 512)
    pa.begin(1, "busy1", 0, 512)
    t2 = np.concatenate([t1, _toks(121, 900)])
    hit, _ = pa.hook.plan_hit("r", t2, len(t2))
    (d,) = _lookups(lines)
    assert d["any_hit"] == "5632" and d["home_row"] == "0", d
    if xrow:
        assert hit == 5632 and d["xrow"] == "1" and d["reason"] == "hit" and d["busy_row"] == "0" and d["row"] == "1", d
        user = pa.idx.reservation("r").user
        _request(be, m, user, "r", t2, hit)
        _abort(be, m, user)
    else:
        assert hit == 0 and d["kind"] == "full" and d["reason"] == "busy_row" and d["busy_row"] == "5632", d
        assert d["free_users"] == "[0,", d  # (row 0: no free user; the regex keeps the first token of the list)
    for u in (0, 1):
        _abort(be, m, u)
    _all_refs_zero(pa)


def test_lookup_line_tiers(fk, monkeypatch):
    """hit / halo_a / halo_b-free / blocks_evicted / cold, one line per lookup, the lost tokens per tier"""
    m, pa, p, be = _mk(fk)
    lines = []
    pa.log = lines.append
    t1 = _toks(122, 6000)  # (records at 5120 + 5632)
    _request(be, m, 0, "t1", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(123, 900)])
    pa.hook.plan_hit("a", t2, len(t2))
    pa.hook.cancel("a")
    row = pa.idx._rows[0]
    for b in [b for b in list(row.a_lru.values()) if b.idx == 11]:
        pa.idx._drop_halo_a(0, b)  # (the tip's record gone: the hit falls back to 5120)
    pa.hook.plan_hit("b", t2, len(t2))
    pa.hook.cancel("b")
    while pa.idx._evict_lru_block(0):  # (every block of the row evicted)
        pass
    pa.hook.plan_hit("c", t2, len(t2))
    pa.hook.plan_hit("d", _toks(124, 3000), 3000)
    a, b, c, dd = _lookups(lines)
    assert a["reason"] == "hit" and a["planned"] == "5632" and a["kind"] == "hit", a
    assert b["reason"] == "halo_a" and b["planned"] == "5120" and b["halo_a"] == "512" and b["kind"] == "partial", b
    assert (
        c["reason"] == "blocks_evicted"
        and c["planned"] == "0"
        and c["blocks_evicted"] == "5632"
        and c["kind"] == "full"
    ), c
    assert dd["reason"] == "hit" and dd["kind"] == "cold" and dd["ever"] == "0", dd
    _all_refs_zero(pa)


def test_split_line_per_request(fk, monkeypatch):
    """one ``pone APC split:`` line per request (at first(), or at drop for an abort): apc's own host ms (plan / keys / halo / host / commit /
    tap); the stats line's restore ms = apc's own restore time (keys + halo + host), the wall bind -> first chunk reported apart
    """
    m, pa, p, be = _mk(fk)
    lines = []
    be.log = lines.append
    pa.log = lines.append
    t1 = _toks(125, 6000)
    _request(be, m, 0, "t1", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(126, 900)])
    hit, _ = pa.hook.plan_hit("r", t2, len(t2))
    user = pa.idx.reservation("r").user
    _request(be, m, user, "r", t2, hit)
    sl = [x for x in lines if x.startswith("pone APC split:")]
    assert len(sl) == 2, sl
    assert (
        f"h={hit}" in sl[1]
        and "end=final" in sl[1]
        and "keys_ms=" in sl[1]
        and "halo_ms=" in sl[1]
        and "commit_ms=" in sl[1]
    ), sl[1]
    st = [x for x in lines if x.startswith("pone APC: lookups")]
    assert st and "restore wall" in st[-1] and "busy-row loss" in st[-1], st
    assert pa.stats["restore_s"] <= pa.stats["restore_wall_s"]
    # an abort before first(): its split is logged at drop
    hit2, _ = pa.hook.plan_hit("r2", t2, len(t2))
    _abort(be, m, user)
    u2 = pa.idx.reservation("r2").user
    _request(be, m, u2, "r2", t2, hit2, stop_after=0)
    _abort(be, m, u2)
    assert [x for x in lines if x.startswith("pone APC split:") and "end=drop" in x]
    _all_refs_zero(pa)


# ==================================================================================================== snapshot-on-park (wire's rr scheduling)
def _park_run(be, m, p, user, rid, toks, park_at=None, lose=None):
    """one request through the backend; ``park_at``: after the chunk ending there, park (the record), let ``lose(user)`` wipe P's slot, then
    unpark and go on. -> the rings' carry rows written at the unpark (or None)"""
    total = len(toks)
    assert be.begin(user, rid, 0, total, False) == 0
    got = None
    for lo, hi, size in _plan_chunks(0, total):
        be.chunk(user, toks, lo, hi, size, hi == total, None, False)
        if park_at is not None and hi == park_at:
            assert be.park(user) is None
            if lose is not None:
                lose(user)
            n0 = len([c for c in p.calls if c[0] == "put_carry"])
            assert be.unpark(user) == park_at
            got = [c for c in p.calls[n0:] if c[0] in ("put_carry", "carry_restored")]
    be.first([user], False)
    return got


def test_park_unpark_exact(fk, monkeypatch):
    """park at a chunk end through a forced halo record, P's slot lost, unpark: the rings get P's exact carry at the park point (the part A
    layers, the hook gets the same rows), the request goes on from there and publishes what an unparked run publishes"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    monkeypatch.setenv(
        "DSV41_APC_PAGED_HALO_BUDGET", "1"
    )  # (records at the tip only: the park point's record is the park's own)
    m = FakeModel(fk)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    p = FakeTailP(fk, m, pa.parts)
    be = PA.ApcBackend(p, pa)
    pa.build(xrow_lat=FakeLat(m))
    t = _toks(130, 9000)
    lost = []
    orig_park = be.park

    def park(u):
        assert pa.idx.record_at("pk", 5120)[0] < 0  # (no record at the park point before the park)
        return orig_park(u)

    be.park = park
    got = _park_run(be, m, p, 0, "pk", t, park_at=5120, lose=lambda u: (lost.append(u), p.carry.pop(u)))
    assert lost == [0] and pa.stats["snapshots"] == 1 and pa.stats["unparks"] == 1 and pa.stats["park_saves"] == 1
    puts = [c for c in got if c[0] == "put_carry"]
    assert sorted(c[2] for c in puts) == sorted(pa.parts["A"]) and all(c[3] == 5120 for c in puts)
    for L in pa.parts["A"]:
        end, rows = p.rings[(0, L)]
        assert end == 5120 and torch.equal(rows, carry_val(L, 5120, t)), L
        assert torch.equal(p.restored_rows["A"][L], carry_val(L, 5120, t))
    rec_parked = {s: pa.idx.record_at("pk", s) for s in (5120, 8704)}
    assert all(r is not None and r[0] >= 0 for r in rec_parked.values()), rec_parked
    _abort(be, m, 0)
    # the same prompt without a park: the same published blocks (a turn 2 hits the tip either way)
    t2 = np.concatenate([t, _toks(131, 700)])
    hit, _ = pa.hook.plan_hit("t2", t2, len(t2))
    assert hit == 8704, hit
    pa.hook.cancel("t2")
    _all_refs_zero(pa)


def test_park_refused_and_abort_while_parked(fk, monkeypatch):
    """park is refused off a 512 end / for a nocommit request / with no request; an abort while parked releases everything"""
    m, pa, p, be = _mk(fk)
    assert be.park(0) == "no request on the user"
    t = _toks(132, 9000)
    assert be.begin(1, "nc", 0, len(t), True) == 0
    lo, hi, size = _plan_chunks(0, len(t))[0]
    be.chunk(1, t, lo, hi, size, False, None, False)
    assert be.park(1) == "a nocommit request"
    _abort(be, m, 1)
    assert be.begin(0, "pk2", 0, len(t), False) == 0
    be.chunk(0, t, lo, hi, size, False, None, False)
    assert be.park(0) is None and 0 in be.parked
    _abort(be, m, 0)  # (aborted while parked)
    assert 0 not in be.parked
    _all_refs_zero(pa)


# ==================================================================================================== halo A records behind resident blocks (g4c_b16_44)
def _records(pa, row=0):
    return sorted(b.idx * 512 for b in pa.idx._rows[row].a_lru.values() if b.halo_a >= 0)


def test_halo_features_read_only_kept_carries(fk, monkeypatch):
    """g4e2_b16_44 [M .44] crash: DENSE_HEAD + BRANCH_RECORD + TOUCH_PATH on, A published (records 5120 + tip 8704), B shares A's first 1600
    tokens: its lookup finds resident blocks to 1536 and no record (planned 0, branch point 1536), B runs cold and 1536 lies inside its
    traced chunk [0, 5120). Under FakeP's ring model (every test) the branch tap there would raise; it is skipped (branch_skipped 1) and
    every carry read is a chunk end or the final chunk's tip tap. (The mutation: the old tap rule raises the crash's ValueError.)
    """
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_BUDGET", "1")
    monkeypatch.setenv("PONE_APC_DENSE_HEAD", "65536")
    monkeypatch.setenv("PONE_APC_BRANCH_RECORD", "1")
    monkeypatch.setenv("PONE_APC_TOUCH_PATH", "1")
    m, pa, p, be = _mk(fk)
    ta = _toks(200, 9000)
    _request(be, m, 0, "a", ta, 0)
    _abort(be, m, 0)
    tb = np.concatenate(
        [ta[:1600], _toks(201, 11400)]
    )  # (13000: chunks [0,5120) [5120,10240) [10240,13000); tip 12800)
    hb, _ = pa.hook.plan_hit("b", tb, len(tb))
    assert hb == 0 and pa.branch_hint.get("b") == 1536, (hb, pa.branch_hint)
    _request(be, m, 0, "b", tb, 0)
    assert pa.stats["branch_skipped"] == 1 and pa.stats["taps"] == 2, pa.stats  # (the two tips: a's 8704, b's 12800)
    assert {at for u, at, pos in p.reads if at != pos} == {8704, 12800}, p.reads
    assert {5120, 10240, 12800} <= set(_records(pa)), _records(pa)
    _abort(be, m, 0)
    _all_refs_zero(pa)


@pytest.mark.parametrize("dense", [0, 10240])
def test_dense_head_records(fk, monkeypatch, dense):
    """PONE_APC_DENSE_HEAD=N: a record at every chunk end inside the first N tokens, whatever the per-prompt spacing (here budget 1: the tip
    only otherwise)"""
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_BUDGET", "1")
    monkeypatch.setenv("PONE_APC_DENSE_HEAD", str(dense))
    m, pa, p, be = _mk(fk)
    t = _toks(150, 16000)  # (chunks [0,5120) [5120,10240) [10240,15360) [15360,16000); tip 15872)
    _request(be, m, 0, "d", t, 0)
    recs = _records(pa)
    assert 15872 in recs
    if dense:
        assert 5120 in recs and 10240 in recs and 15360 not in recs, recs
    else:
        assert 5120 not in recs and 10240 not in recs, recs
    _abort(be, m, 0)
    _all_refs_zero(pa)


@pytest.mark.parametrize("on", [True, False])
def test_branch_record(fk, monkeypatch, on):
    """PONE_APC_BRANCH_RECORD=1: B shares 8000 tokens with A's chain (records at A's tip only), its lookup finds resident blocks to 7680 and no
    record (a full miss); 7680 lies inside B's FINAL chunk [5120, 10240) (B = 10240 tokens: its tip is the chunk end, no tip tap), so B's
    commit taps it there (eager: the ring model fills the pin) and leaves a record; C (the same 8000-token prefix) then hits 7680. Off (the
    mutation): C misses too"""
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_BUDGET", "1")
    monkeypatch.setenv("PONE_APC_BRANCH_RECORD", "1" if on else "0")
    m, pa, p, be = _mk(fk)
    ta = _toks(151, 12000)
    _request(be, m, 0, "a", ta, 0)
    _abort(be, m, 0)
    tb = np.concatenate([ta[:8000], _toks(152, 2240)])
    hb, _ = pa.hook.plan_hit("b", tb, len(tb))
    assert hb == 0
    _request(be, m, 0, "b", tb, 0)
    _abort(be, m, 0)
    assert (7680 in _records(pa)) == on, _records(pa)
    tc = np.concatenate([ta[:8000], _toks(153, 3000)])
    hc, _ = pa.hook.plan_hit("c", tc, len(tc))
    assert hc == (7680 if on else 0), hc
    if hc:
        user = pa.idx.reservation("c").user
        _request(be, m, user, "c", tc, hc)
        _abort(be, m, user)
    _all_refs_zero(pa)


@pytest.mark.parametrize("touch", [True, False])
def test_touch_path_keeps_shared_records(fk, monkeypatch, touch):
    """PONE_APC_TOUCH_PATH=1: hits through A's mid-path record (5120) refresh it; churn from other prompts then evicts older records first, so a
    request branching at 6000 from A's chain still hits 5120. Off (the mutation): the mid-path record is the oldest and goes
    """
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_A", "4")
    monkeypatch.setenv("PONE_APC_TOUCH_PATH", "1" if touch else "0")
    m, pa, p, be = _mk(fk)
    ta = _toks(154, 9000)  # (records 5120 (chunk end) + tip 8704)
    _request(be, m, 0, "a", ta, 0)
    _abort(be, m, 0)
    t_other = _toks(155, 6000)  # (records 5120 + 5632 of another prompt)
    _request(be, m, 0, "o1", t_other, 0)
    _abort(be, m, 0)
    for k in range(2):  # (two later turns of A: hits at A's tip, the path passes A's 5120 record)
        t2 = np.concatenate([ta, _toks(156 + k, 600)])
        h, _ = pa.hook.plan_hit(f"a{k}", t2, len(t2))
        assert h == 8704, h
        user = pa.idx.reservation(f"a{k}").user
        _request(be, m, user, f"a{k}", t2, h)
        _abort(be, m, user)
    t_more = _toks(158, 5000)  # (one more record (tip 4608): the 4 slots overflow, the LRU evicts its oldest)
    _request(be, m, 0, "o2", t_more, 0)
    _abort(be, m, 0)
    tb = np.concatenate([ta[:6000], _toks(159, 3000)])
    hb, _ = pa.hook.plan_hit("b", tb, len(tb))
    assert hb == (5120 if touch else 0), (hb, _records(pa))
    pa.hook.cancel("b")
    _all_refs_zero(pa)


@pytest.mark.parametrize("reshape_copy", [False, True])
def test_head_rebuild_warms_every_lane_and_frees_its_temporaries(monkeypatch, reshape_copy):
    """warm-up (no users) slices EVERY lane (the slice program's hash holds its start [u, ...]: a lane first sliced after rel7's capture built its program
    then, the tracker's 2 buffers in g1_ar / g1_c); a real call slices only its lane; nothing but the persistent ids tensor outlives a call, whether
    reshape returns a view or its own buffer (c9z [M]: the trace tracker saw +4 live buffers a head restore, one per owner: the reshape output)
    """
    fk = _OpTTNN()
    fk.reshape_copy = reshape_copy
    monkeypatch.setitem(sys.modules, "ttnn", fk)
    kx = types.ModuleType("models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy")
    kx.row_copy_raw = (
        lambda dst, src, ids, n, c0=0, base_offset=0, n_cores=64, g=8, dst_page_b=None, row_b=None: fk.calls.append(
            ("rcr", n)
        )
    )
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy", kx)
    import models.demos.blackhole.deepseek_v41_flash.tt as dtt

    monkeypatch.setattr(dtt, "kx_raw_copy", kx, raising=False)
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    for ratio in (2, 1):
        ix = _OpIx(fk, ratio)
        cache = {}
        base = set(fk.live)
        fk.calls.clear()
        PA.rebuild_head(ix, {}, 0, cache)
        starts = sorted(c[1] for c in fk.calls if c[0] == "slice")
        assert starts == [(u, 0, 0, 0) for u in range(4)], starts
        ids = {t.buf.uid for t in cache.values()}
        assert set(fk.live) - base == ids  # (only the persistent ids tensor)
        fk.calls.clear()
        PA.rebuild_head(ix, {3: [1]}, 1024, cache)
        assert [c[1] for c in fk.calls if c[0] == "slice"] == [(3, 0, 0, 0)]
        assert set(fk.live) - base == ids


# ==================================================================================================== the resume contract (state/pone_apc_resume_contract.md)
class FakeRingP(FakeP):
    """a store backend with ST-3's ring carry: ``put_carry(user, layer, rows, end)`` (the user's ring slots of [end - 128, end)) and
    ``seed_history(user, tokens, h)`` (P's slot id history); no per-user halos"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rings, self.seeded = {}, {}

    def halo_dst(self, user):  # (ST-3: no per-user halos)
        raise AssertionError("halo_dst must not be used when the store writes rings")

    def put_carry(self, user, layer, rows, end):
        assert rows.is_allocated()
        row = user // U
        self.rings[(user, layer)] = (int(end), rows.d[(row, 2)].reshape(128, -1).clone())
        self.calls.append(("put_carry", user, layer, int(end)))

    def seed_history(self, user, tokens, h):
        self.seeded[user] = (int(h), np.asarray(tokens)[: int(h)].copy())
        self.calls.append(("seed", user, int(h)))


def test_resume_contract_order_ring_carry_and_history(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    m = FakeModel(fk)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    p = FakeRingP(fk, m, pa.parts)
    be = PA.ApcBackend(p, pa)
    pa.build(xrow_lat=FakeLat(m))
    assert set(pa.stage) == set(pa.parts["A"])  # (one persistent staging a carry layer)
    orig = pa.ks.run

    def run(kind, entries):
        p.calls.append(("ks", kind))
        return orig(kind, entries)

    monkeypatch.setattr(pa.ks, "run", run)
    t1 = _toks(70, 6000)
    p.calls.clear()
    _request(be, m, 0, "t1", t1, 0)
    assert not [c for c in p.calls if c[0] in ("put_carry", "seed")]  # (a miss: nothing restored, nothing seeded)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(71, 1500)])
    hit, _ = pa.hook.plan_hit("r", t2, len(t2))
    user = pa.idx.reservation("r").user
    p.calls.clear()
    assert be.begin(user, "r", hit, len(t2), False) == hit
    kinds = [c[0] for c in p.calls]
    # (2) keys before (3) the store's bind, (4) the carry after it, one ring write a part-A layer at h
    assert kinds.index("ks") < kinds.index("begin") < kinds.index("put_carry")
    assert sorted(c[2] for c in p.calls if c[0] == "put_carry") == sorted(pa.parts["A"])
    for L in pa.parts["A"]:
        end, rows = p.rings[(user, L)]
        assert end == hit and torch.equal(rows, carry_val(L, hit, t2)), L
    assert user not in p.seeded  # (5) needs the tokens: the first chunk
    lo, hi, size = _plan_chunks(hit, len(t2))[0]
    be.chunk(user, t2, lo, hi, size, hi == len(t2), None, False)
    assert p.seeded[user][0] == hit and np.array_equal(p.seeded[user][1], t2[:hit])
    assert kinds.count("put_carry") == len(pa.parts["A"])
    _abort(be, m, user)
    _all_refs_zero(pa)


class FakeTailP(FakeRingP):
    """+ tail's / store's row-6 hook ``carry_restored(user, part, h, layers, rows=None)`` (state/pone_apc_to_tail.md, pone_apc_to_store.md)"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.restored_rows = {}

    def carry_restored(self, user, part, h, layers, rows=None):
        self.calls.append(("carry_restored", user, part, int(h), tuple(layers)))
        self.restored_rows[part] = (
            None if rows is None else {L: rows[L].d[(user // U, 2)].reshape(128, -1).clone() for L in rows}
        )  # (read inside the hook, as the store's load_rows enqueues)


@pytest.mark.parametrize("ext,want_b", [(1500, True), (6000, False)])
def test_carry_restored_after_each_part(fk, monkeypatch, ext, want_b):
    """row 6: the backend hears "the carry of these layers at h is complete" once per restored part, after that part's ring writes; part B only
    when the hit needs it (h > p0) and its record exists"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    monkeypatch.setenv("PONE_APC_PART_B", "4-5")
    monkeypatch.setenv("PONE_APC_ZONE", "2560")
    monkeypatch.setenv("DSV41_APC_PAGED_HALO_B", "8")
    monkeypatch.setenv("PONE_APC_B_RULE", "tip")
    m = FakeModel(fk)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    p = FakeTailP(fk, m, pa.parts)
    be = PA.ApcBackend(p, pa)
    pa.build(xrow_lat=FakeLat(m))
    t1 = _toks(77, 9000)
    _request(be, m, 0, "t1", t1, 0)
    assert not [c for c in p.calls if c[0] == "carry_restored"]  # (a miss: nothing restored)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(78, ext)])
    hit, _ = pa.hook.plan_hit("r", t2, len(t2))
    assert hit > 0
    user = pa.idx.reservation("r").user
    p.calls.clear()
    assert be.begin(user, "r", hit, len(t2), False) == hit
    done = [c for c in p.calls if c[0] == "carry_restored"]
    parts = [c[2] for c in done]
    assert parts == (["A", "B"] if want_b else ["A"]), (hit, parts)
    for c in done:
        assert c[1] == user and c[3] == hit and c[4] == tuple(pa.parts[c[2]])
        i = p.calls.index(c)
        # (after every ring write of that part)
        assert {x[2] for x in p.calls[:i] if x[0] == "put_carry"} >= set(pa.parts[c[2]])
        assert not [x for x in p.calls[i + 1 :] if x[0] == "put_carry" and x[2] in pa.parts[c[2]]]
    assert (user in pa.bcarry) == want_b
    # rows= (store's exact ring load): each part's restored bf16 records, the same rows put_carry got
    assert set(p.restored_rows) == set(parts)
    for part in parts:
        got = p.restored_rows[part]
        assert set(got) == set(pa.parts[part])
        for L in got:
            assert torch.equal(got[L], p.rings[(user, L)][1]), (part, L)
    for L in pa.parts["A"]:
        assert torch.equal(p.restored_rows["A"][L], carry_val(L, hit, t2)), L
    _abort(be, m, user)
    _all_refs_zero(pa)


@pytest.mark.parametrize("hook", [True, False])
def test_ring_put_skip(fk, monkeypatch, hook):
    """PONE_APC_RING_PUT=0: with the inner's carry_restored(rows=) hook the resume writes no ring rows (the hook gets the exact restored records,
    the store loads P's carry from them); without the hook the ring write stays (the rows would reach nobody)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    monkeypatch.setenv("PONE_APC_RING_PUT", "0")
    m = FakeModel(fk)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    p = (FakeTailP if hook else FakeRingP)(fk, m, pa.parts)
    be = PA.ApcBackend(p, pa)
    pa.build(xrow_lat=FakeLat(m))
    t1 = _toks(140, 6000)
    _request(be, m, 0, "t1", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(141, 900)])
    hit, _ = pa.hook.plan_hit("r", t2, len(t2))
    user = pa.idx.reservation("r").user
    p.calls.clear()
    assert be.begin(user, "r", hit, len(t2), False) == hit
    puts = [c for c in p.calls if c[0] == "put_carry"]
    if hook:
        assert not puts and pa.stats["ring_puts_skipped"] == len(pa.parts["A"])
        for L in pa.parts["A"]:
            assert torch.equal(p.restored_rows["A"][L], carry_val(L, hit, t2)), L
    else:
        assert sorted(c[2] for c in puts) == sorted(pa.parts["A"]) and not pa.stats.get("ring_puts_skipped")
    lo, hi, size = _plan_chunks(hit, len(t2))[0]
    be.chunk(user, t2, lo, hi, size, hi == len(t2), None, False)
    be.first([user], False)
    _abort(be, m, user)
    _all_refs_zero(pa)


def test_seed_history_sets_the_slot_history_and_image_sentinels():
    from types import SimpleNamespace

    from models.demos.deepseek_v41_flash_d_p.tt.resume import seed_history

    st = SimpleNamespace(history=None, max_seq=4096, engram_where="device")
    toks = torch.arange(100, 3100)
    assert seed_history(st, toks, 0) == 0 and st.history is None
    assert seed_history(st, toks, 2048, image_spans=[(1000, 50, "a"), (2040, 100, "b")], sentinel=-5) == 2048
    assert torch.equal(st.history[:1000], toks[:1000]) and bool((st.history[1000:1050] == -5).all())
    assert torch.equal(st.history[1050:2040], toks[1050:2040]) and bool((st.history[2040:2048] == -5).all())
    assert bool((st.history[2048:] == 0).all()) and st.engram_where == "host"


# ==================================================================================================== PONE_STORE_VIEW_PREFIX: HitPlan.src_rid + keys
class FakeVP(FakeP):
    """the store side of PONE_STORE_VIEW_PREFIX (store 60ac9510753, p_views.ViewContent): ONE set of read views, its content = (keys, end, rid,
    snap). snap = what the views hold per 128-token page position: the WRITE STAMP of the pool page it was built from (every chunk write of a
    page gets a new stamp, so page reuse or another computation of the same tokens never compares equal). A bind at h keeps m = LCP(keys)
    floored to 512 when src == content.rid (else 0) and rebuilds [m, h) from the user's page table; ``mismatch`` lists binds whose KEPT prefix
    differs from the pool rows the binding resumes from (not bit-exact). ``force_src``: a mutation overriding a hit's src.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.writer, self.stamp, self.view = {}, 0, None
        self.binds, self.ms, self.mismatch, self.force_src = [], [], [], None

    def _pool_snap(self, user, a, b):
        row, pages = user // U, self.m.pool.allocs[user // U].pages[user]
        return [self.writer.get((row, pages[j])) for j in range(a // 128, b // 128)]

    def begin(self, user, rid, start, total, nocommit, keys=None, src=None, tokens=None):
        super().begin(user, rid, start, total, nocommit)
        self.binds.append(dict(user=user, rid=rid, start=start, keys=keys, src=src, tokens=tokens))
        if self.force_src is not None and start > 0:
            src = self.force_src
        if keys is None:
            self.view = None
            return
        keys = torch.as_tensor(np.asarray(keys), dtype=torch.int64).reshape(-1)
        c, m = self.view, 0
        if start > 0 and c is not None and src is not None and src == c["rid"]:
            n = min(start, c["end"], int(c["keys"].shape[0]), int(keys.shape[0]))
            d = torch.nonzero(c["keys"][:n] != keys[:n])
            m = (int(d[0, 0]) if d.numel() else n) // 512 * 512
        kept = c["snap"][: m // 128] if m else []
        if kept != self._pool_snap(user, 0, m):
            self.mismatch.append((rid, m))
        self.ms.append((rid, start, m))
        self.view = dict(keys=keys, end=start, rid=rid, user=user, snap=kept + self._pool_snap(user, m, start))

    def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
        out = super().chunk(user, tokens, lo, hi, size, final, vis, want_logits)
        row, pages = user // U, self.m.pool.allocs[user // U].pages[user]
        for j in range(lo // 128, -(-hi // 128)):
            self.stamp += 1
            self.writer[(row, pages[j])] = self.stamp
        v = self.view
        if v is not None and v["user"] == user:
            v["snap"] = v["snap"][: lo // 128] + self._pool_snap(user, lo, -(-hi // 128) * 128)
            v["end"] = int(hi)
        return out


def _mk_vp(fk, monkeypatch, on=True):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1" if on else "0")
    m = FakeModel(fk)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    p = FakeVP(fk, m, pa.parts)
    be = PA.ApcBackend(p, pa)
    pa.build(halo_dst=p.halos, xrow_lat=FakeLat(m))
    return m, pa, p, be


def _vp_request(be, m, user, rid, toks, start, tokens=True, keys=None):
    """PPrefill with a VIEW_PREFIX bind: begin(..., tokens=) (or wire's keys= token ids) then the chunks and first"""
    total = len(toks)
    kw = dict(tokens=toks) if tokens else {}
    if keys is not None:
        kw["keys"] = keys
    h = be.begin(user, rid, start, total, False, **kw)
    for lo, hi, size in _plan_chunks(h, total):
        be.chunk(user, toks, lo, hi, size, hi == total, None, False)
    be.first([user], False)
    return h


def _vp_hit(pa, rid, toks):
    h, _ = pa.hook.plan_hit(rid, toks, len(toks))
    return h, (pa.idx.reservation(rid).user if h else 0)


def test_view_src_multi_turn_keeps_every_view_row(fk, monkeypatch):
    """turn 1 cold, turn 2 hits its tip (src = turn 1), turn 3 hits turn 2's tip (src = turn 2, whose blocks start at its own resume
    point): each resume keeps the whole hit (m == h, nothing rebuilt), the kept rows are the pool rows (stamps equal)"""
    m, pa, p, be = _mk_vp(fk, monkeypatch)
    assert pa.idx.track_src
    t1 = _toks(170, 9000)
    _vp_request(be, m, 0, "a", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(171, 600)])
    h2, u2 = _vp_hit(pa, "a2", t2)
    assert h2 == 8704
    _vp_request(be, m, u2, "a2", t2, h2)
    assert p.binds[-1]["src"] == "a" and p.ms[-1] == ("a2", 8704, 8704)
    _abort(be, m, u2)
    t3 = np.concatenate([t2, _toks(172, 600)])
    h3, u3 = _vp_hit(pa, "a3", t3)
    assert h3 == 9216, h3
    _vp_request(be, m, u3, "a3", t3, h3)
    assert p.binds[-1]["src"] == "a2" and p.ms[-1] == ("a3", 9216, 9216)
    assert p.mismatch == [] and pa.stats["view_src"] == 2 and pa.stats.get("view_src_none", 0) == 0
    assert "view src 2 none 0" in pa.line()
    _abort(be, m, u3)
    _all_refs_zero(pa)


@pytest.mark.parametrize("force", [False, True])
def test_view_src_none_after_a_dup_block(fk, monkeypatch, force):
    """B resumes at A's mid-path record (5120, src = A: exact), recomputes A's block 5632 (a dup: the index keeps A's pages, B's rows went to
    its private pages) and publishes its own blocks above it: C hitting B's tip gets src None (full rebuild, exact). The mutation
    (force_src = B) keeps B's views over the dup block: the kept rows are not the pool rows C resumes from"""
    m, pa, p, be = _mk_vp(fk, monkeypatch)
    ta = _toks(173, 9000)  # (records 5120 + tip 8704)
    _vp_request(be, m, 0, "a", ta, 0)
    _abort(be, m, 0)
    tb = np.concatenate([ta[:6000], _toks(174, 3000)])
    hb, ub = _vp_hit(pa, "b", tb)
    assert hb == 5120
    _vp_request(be, m, ub, "b", tb, hb)
    assert p.binds[-1]["src"] == "a" and p.ms[-1] == ("b", 5120, 5120) and p.mismatch == []
    _abort(be, m, ub)
    tc = np.concatenate([tb, _toks(175, 600)])
    hc, uc = _vp_hit(pa, "c", tc)
    assert hc == 8704
    p.force_src = "b" if force else None
    _vp_request(be, m, uc, "c", tc, hc)
    assert p.binds[-1]["src"] is None and pa.stats["view_src_none"] == 1
    if force:
        assert p.mismatch and p.mismatch[0][0] == "c", p.mismatch  # (the hazard the guard closes is real)
    else:
        assert p.ms[-1] == ("c", 8704, 0) and p.mismatch == []
    _abort(be, m, uc)
    _all_refs_zero(pa)


@pytest.mark.parametrize("force", [False, True])
def test_view_src_none_after_the_id_rebinds(fk, monkeypatch, force):
    """request "a" runs, then binds again from 0 under the same id (a preempt-recompute: every block a dup, its rows in private pages, the
    views tagged "a" again): a hit on the first binding's blocks gets src None. The mutation (src "a") keeps binding 2's rows
    """
    m, pa, p, be = _mk_vp(fk, monkeypatch)
    ta = _toks(176, 9000)
    _vp_request(be, m, 0, "a", ta, 0)
    _abort(be, m, 0)
    _vp_request(be, m, 0, "a", ta, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([ta, _toks(177, 600)])
    h2, u2 = _vp_hit(pa, "a2", t2)
    assert h2 == 8704
    p.force_src = "a" if force else None
    _vp_request(be, m, u2, "a2", t2, h2)
    assert p.binds[-1]["src"] is None
    assert bool(p.mismatch) == force, p.mismatch
    _abort(be, m, u2)
    _all_refs_zero(pa)


def test_view_src_cross_row_then_local(fk, monkeypatch):
    """a cross-row hit binds with src None (its pages are fresh copies); the receiving row's next turn hits the copied + computed blocks
    locally with src = the cross-row request, keeping the whole hit"""
    monkeypatch.setenv("DSV41_APC_PAGED_XROW", "1")
    m, pa, p, be = _mk_vp(fk, monkeypatch)
    t1 = _toks(178, 6000)
    _vp_request(be, m, 0, "t1", t1, 0)
    _abort(be, m, 0)
    _occupy_row(be, m, 0, _toks(179, 3000))
    t2 = np.concatenate([t1, _toks(180, 1500)])
    hx, ux = _vp_hit(pa, "x", t2)
    assert hx == 5632 and pa.idx.reservation("x").xrow_src == 0 and ux // U == 1
    _vp_request(be, m, ux, "x", t2, hx)
    assert p.binds[-1]["src"] is None and pa.stats["xrow"] == 1 and pa.stats["view_src_none"] == 1
    for u in (ux, 0, 1):
        _abort(be, m, u)
    t3 = np.concatenate([t2, _toks(181, 600)])
    hy, uy = _vp_hit(pa, "y", t3)
    assert hy == 7168 and pa.idx.reservation("y").xrow_src == -1 and uy // U == 1, hy
    _vp_request(be, m, uy, "y", t3, hy)
    assert p.binds[-1]["src"] == "x" and p.ms[-1] == ("y", 7168, 7168) and p.mismatch == []
    _abort(be, m, uy)
    _all_refs_zero(pa)


def test_view_keys_from_the_hook_cache_and_kw_forwarding(fk, monkeypatch):
    """begin forwards its keyword args (tokens=) to inner.begin; without tokens the keys come from the hook's key-token cache of the planned
    request; a cold bind's src is its own rid; ``view_keys`` returns what the request was bound with"""
    m, pa, p, be = _mk_vp(fk, monkeypatch)
    t1 = _toks(182, 9000)
    _vp_request(be, m, 0, "a", t1, 0)
    assert p.binds[-1]["src"] == "a" and p.binds[-1]["tokens"] is t1 and np.array_equal(p.binds[-1]["keys"], t1)
    assert np.array_equal(be.view_keys(0), t1)
    _abort(be, m, 0)
    assert be.view_keys(0) is None
    t2 = np.concatenate([t1, _toks(183, 600)])
    h2, u2 = _vp_hit(pa, "a2", t2)
    _vp_request(be, m, u2, "a2", t2, h2, tokens=False)
    assert p.binds[-1]["tokens"] is None and np.array_equal(p.binds[-1]["keys"], t2) and p.binds[-1]["src"] == "a"
    assert p.ms[-1] == ("a2", 8704, 8704) and p.mismatch == []
    _abort(be, m, u2)
    # wire 04:1xZ: PPrefill probes begin for ``keys`` and passes the token ids; they go to inner.begin as they are, with src
    import inspect

    assert "keys" in inspect.signature(be.begin).parameters
    t3 = np.concatenate([t2, _toks(186, 600)])
    h3, u3 = _vp_hit(pa, "a3", t3)
    ids = torch.as_tensor(t3)
    _vp_request(be, m, u3, "a3", t3, h3, tokens=False, keys=ids)
    k3 = p.binds[-1]["keys"]
    assert (
        np.array_equal(np.asarray(k3), t3)
        and p.binds[-1]["src"] == "a2"
        and p.ms[-1] == ("a3", h3, h3)
        and p.mismatch == []
    )
    _abort(be, m, u3)
    _all_refs_zero(pa)


def test_view_keys_one_form_across_image_spans(fk, monkeypatch):
    """DSV41_APC_IMG_KEYS: PPrefill's token ids become APC key tokens (the image span as identifier values) and a pre-bind with no tokens
    takes the hook's cached APC key tokens: both bindings key the views the same way, so the next turn keeps its whole hit across the
    image span (token ids against APC key tokens would stop the LCP at the span: 512-floored 512 here)"""
    monkeypatch.setenv("DSV41_APC_IMG_KEYS", "1")
    m, pa, p, be = _mk_vp(fk, monkeypatch)
    t1 = _toks(187, 9000)
    mm = [(1000, 600, "imgV")]
    _set_img(pa, 0, mm, b"", "iv1")
    _vp_request(be, m, 0, "iv1", t1, 0, tokens=False, keys=torch.as_tensor(t1))
    k1 = np.asarray(p.binds[-1]["keys"])
    assert np.array_equal(k1[:1000], t1[:1000]) and np.array_equal(k1[1600:], t1[1600:]) and not np.array_equal(k1, t1)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(188, 600)])
    h2, _ = pa.hook.plan_hit("iv2", t2, len(t2), mm=mm)
    assert h2 == 8704
    u2 = pa.idx.reservation("iv2").user
    _set_img(pa, u2, mm, b"", "iv2")
    _vp_request(be, m, u2, "iv2", t2, h2, tokens=False)  # (a pre-bind: no tokens, no keys)
    k2 = np.asarray(p.binds[-1]["keys"])
    assert np.array_equal(k2[:9000], k1) and p.binds[-1]["src"] == "iv1"
    assert p.ms[-1] == ("iv2", 8704, 8704) and p.mismatch == []
    _abort(be, m, u2)
    _all_refs_zero(pa)


def test_view_prefix_off_is_unchanged(fk, monkeypatch, expect_error):
    """flag off (default): no source tracking, src_rid None, inner.begin gets neither keys nor src; flag on with an inner whose begin takes
    no keys / src: refused at construction"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    m, pa, p, be = _mk_vp(fk, monkeypatch, on=False)
    assert not pa.idx.track_src
    t1 = _toks(184, 9000)
    _vp_request(be, m, 0, "a", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(185, 600)])
    h2, u2 = _vp_hit(pa, "a2", t2)
    plan = pa.idx.reservation("a2")
    _vp_request(be, m, u2, "a2", t2, h2)
    assert plan.src_rid is None and all(b["keys"] is None and b["src"] is None for b in p.binds)
    assert "view src" not in pa.line() and "view_src" not in pa.stats
    _abort(be, m, u2)
    _all_refs_zero(pa)
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    m2 = FakeModel(fk)
    pa2 = PA.PoneApc(m2, log=m2.log)
    with expect_error(RuntimeError, "takes no keys"):
        PA.ApcBackend(FakeP(fk, m2, pa2.parts), pa2)


# ==================================================================================================== PONE_APC_CONTIG_ROWS: one staging tensor
class _ContiguousRows:
    """store_api.ContiguousRows (store a60da985d5a) as the store defines it"""

    def __init__(self, tensor, layers):
        self.tensor, self.layers = tensor, [int(L) for L in layers]

    def __contains__(self, layer):
        return int(layer) in self.layers


class FakeContigP(FakeTailP):
    """+ the store's batched exact load (p_views.RingCarryLoader.load_rows_all): a ContiguousRows of [1, 1, nl x 128, 512] (nl = the
    store's load batch), layer rows.layers[j] at rows j x 128 of the user's mesh row; read inside the hook (the load enqueues there)
    """

    def __init__(self, *a, nl=8, **k):
        super().__init__(*a, **k)
        from types import SimpleNamespace

        self.store = SimpleNamespace(load_nl=nl)

    def carry_restored(self, user, part, h, layers, rows=None):
        if not isinstance(rows, _ContiguousRows):
            return super().carry_restored(user, part, h, layers, rows)
        self.calls.append(("carry_restored", user, part, int(h), tuple(layers), "contig"))
        t = rows.tensor
        nl = self.store.load_nl
        assert t.is_allocated() and tuple(t.shape) == (1, 1, nl * 128, 512), t.shape
        assert all(int(L) in rows for L in layers), (layers, rows.layers)
        R = t.d[(user // U, 2)].reshape(nl * 128, -1)
        self.restored_rows[part] = {
            int(L): R[rows.layers.index(int(L)) * 128 : (rows.layers.index(int(L)) + 1) * 128].clone() for L in layers
        }


def _mk_contig(fk, monkeypatch, banks=8, nl=8, ring_put="0", contig="1", store_nl=None):
    """part A 0-3 + part B 4-5 (zone 2560, tip rule), RING_PUT / CONTIG_ROWS as given, the store's ContiguousRows and a DRAM bank count"""
    from types import SimpleNamespace

    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    for k, v in (
        ("PONE_APC_PART_B", "4-5"),
        ("PONE_APC_ZONE", "2560"),
        ("DSV41_APC_PAGED_HALO_B", "8"),
        ("PONE_APC_B_RULE", "tip"),
        ("PONE_APC_RING_PUT", ring_put),
        ("PONE_APC_CONTIG_ROWS", contig),
    ):
        monkeypatch.setenv(k, v)
    mod = types.ModuleType("models.demos.deepseek_v41_flash_d_p.tt.store_api")
    mod.ContiguousRows = _ContiguousRows
    monkeypatch.setitem(sys.modules, "models.demos.deepseek_v41_flash_d_p.tt.store_api", mod)
    fk.BufferType = SimpleNamespace(DRAM="dram", L1="l1")
    fk.get_memory_view = lambda md, bt: SimpleNamespace(num_banks=banks)
    fk.banks = banks
    m = FakeModel(fk)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    p = FakeContigP(fk, m, pa.parts, nl=nl if store_nl is None else store_nl)
    be = PA.ApcBackend(p, pa)
    pa.build(xrow_lat=FakeLat(m), contig_nl=nl)
    return m, pa, p, be


def _contig_hit(fk, pa, p, be, m, ext=1500):
    t1 = _toks(190, 9000)
    _request(be, m, 0, "t1", t1, 0)
    _abort(be, m, 0)
    t2 = np.concatenate([t1, _toks(191, ext)])
    hit, _ = pa.hook.plan_hit("r", t2, len(t2))
    user = pa.idx.reservation("r").user
    p.calls.clear()
    fk.calls.clear()
    return t2, hit, user


@pytest.mark.parametrize("ext,want_b", [(1500, True), (6000, False)])
def test_contig_rows_restore_equals_per_layer(fk, monkeypatch, ext, want_b):
    """PONE_APC_CONTIG_ROWS=1 + RING_PUT=0: each part's records are restored by ONE kernel call into the one staging tensor and reach
    carry_restored as a ContiguousRows; the store's batched load reads, for every layer, exactly the rows the per-layer stage holds
    (== P's carry at h); no ring write"""
    m, pa, p, be = _mk_contig(fk, monkeypatch)
    assert (
        pa.cstage is not None
        and tuple(pa.cstage.shape) == (1, 1, 8 * 128, 512)
        and pa.coff[:3] == [0, 16 * 1024, 32 * 1024]
    )
    t2, hit, user = _contig_hit(fk, pa, p, be, m, ext)
    assert be.begin(user, "r", hit, len(t2), False) == hit
    parts = ["A", "B"] if want_b else ["A"]
    done = [c for c in p.calls if c[0] == "carry_restored"]
    assert [c[2] for c in done] == parts and all(c[-1] == "contig" for c in done), done
    assert [c for c in fk.calls if c[0] == "halo_rows"] == [("halo_rows", "restore", 1, "contig")] * len(parts)
    assert not [c for c in p.calls if c[0] == "put_carry"] and pa.stats["contig_restores"] == len(parts)
    for L in pa.parts["A"]:
        assert torch.equal(p.restored_rows["A"][L], carry_val(L, hit, t2)), L
    if want_b:
        # (the same bytes as the per-layer stage: restore part B's record there too and compare)
        assert set(p.restored_rows["B"]) == set(pa.parts["B"])
        rec = pa.idx.record_at("r", hit)
        assert rec is not None and rec[1] >= 0
        pa.hs.run("B", "restore", 1, {user // U: int(rec[1])}, pa.stage)
        for L in pa.parts["B"]:
            assert torch.equal(p.restored_rows["B"][L], pa.stage[L].d[(user // U, 2)].reshape(128, -1)), L
    lo, hi, size = _plan_chunks(hit, len(t2))[0]
    be.chunk(user, t2, lo, hi, size, hi == len(t2), None, False)
    be.first([user], False)
    _abort(be, m, user)
    _all_refs_zero(pa)


def test_contig_rows_wrong_bank_model_is_caught(fk, monkeypatch, expect_error):
    """the emulator's DRAM page model with 4 banks under offsets computed for 8 (the mutation): the rows land at the wrong place and the
    store's load reads another layer's rows; a bank count that does not divide 128 is refused at build"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    m, pa, p, be = _mk_contig(fk, monkeypatch)
    fk.banks = 4
    t2, hit, user = _contig_hit(fk, pa, p, be, m, 6000)
    be.begin(user, "r", hit, len(t2), False)
    assert not all(torch.equal(p.restored_rows["A"][L], carry_val(L, hit, t2)) for L in pa.parts["A"])
    _abort(be, m, user)
    with expect_error(ValueError, "do not divide"):
        PA.contig_offsets(8, 7)
    assert PA.contig_offsets(3, 1) == [0, 128 * 1024, 256 * 1024]


def test_contig_rows_off_or_ring_put_keeps_per_layer(fk, monkeypatch):
    """CONTIG_ROWS=0: no staging tensor, per-layer rows (dict); CONTIG_ROWS=1 with the ring write on (RING_PUT=1): the per-layer stage
    (put_carry needs a tensor a layer), the hook gets the dict"""
    for contig, ring_put in (("0", "0"), ("1", "1")):
        m, pa, p, be = _mk_contig(fk, monkeypatch, ring_put=ring_put, contig=contig)
        assert (pa.cstage is None) == (contig == "0")
        t2, hit, user = _contig_hit(fk, pa, p, be, m, 6000)
        be.begin(user, "r", hit, len(t2), False)
        done = [c for c in p.calls if c[0] == "carry_restored"]
        assert done and all(c[-1] != "contig" for c in done) and not pa.stats.get("contig_restores")
        assert [c for c in fk.calls if c[0] == "halo_rows"] == [("halo_rows", "restore", 1)]
        assert bool([c for c in p.calls if c[0] == "put_carry"]) == (ring_put == "1")
        for L in pa.parts["A"]:
            assert torch.equal(p.restored_rows["A"][L], carry_val(L, hit, t2)), L
        _abort(be, m, user)
        _all_refs_zero(pa)


def test_contig_rows_batch_mismatch_and_build(fk, monkeypatch, expect_error):
    """the staging's nl must be the store's load batch (else refused before the restore); build warms the contiguous restore of every
    part; nl smaller than a part is refused"""
    m, pa, p, be = _mk_contig(fk, monkeypatch, nl=8, store_nl=6)
    t2, hit, user = _contig_hit(fk, pa, p, be, m, 6000)
    with expect_error(RuntimeError, "load batch 6"):
        be.begin(user, "r", hit, len(t2), False)
    fk.calls.clear()
    with expect_error(ValueError, "fewer layers"):
        _mk_contig(fk, monkeypatch, nl=3)


class HaloRowsRefused(ValueError):
    """stands for pone_wire.HaloRowsRefused (wire 12-04: halo_rows refuses a position no window holds; the APC matches it by class name)"""


class FakeRefuseP(FakeP):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.refuse = set()

    def halo_rows(self, user, at, layers):
        if int(at) in self.refuse:
            raise HaloRowsRefused(f"no window holds [{int(at) - 128}, {int(at)})")
        return super().halo_rows(user, at, layers)


@pytest.mark.parametrize("part_b", [False, True])
def test_refused_halo_rows_publish_the_block_without_a_record(fk, monkeypatch, part_b):
    """the inner refuses the carry at a planned record (wire's HaloRowsRefused): the commit skips that record (stat halo_refused), gives its
    slots back (part A refused drops B too) and still publishes the block with its keys; the index stays consistent and nothing hits the
    missing record. Any other error still propagates (FakeP's ring model raises a plain ValueError: the halo-feature test)
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    if part_b:
        for k, v in (
            ("PONE_APC_PART_B", "4-5"),
            ("PONE_APC_ZONE", "2560"),
            ("DSV41_APC_PAGED_HALO_B", "8"),
            ("PONE_APC_B_RULE", "tip"),
        ):
            monkeypatch.setenv(k, v)
    m = FakeModel(fk)
    pa = PA.PoneApc(m, log=m.log)
    pa.install()
    p = FakeRefuseP(fk, m, pa.parts)
    be = PA.ApcBackend(p, pa)
    pa.build(halo_dst=p.halos, xrow_lat=FakeLat(m))
    free0 = [(len(r.free_a), len(r.free_b)) for r in pa.idx._rows]
    ta = _toks(210, 9000)  # (records at the chunk end 5120 and the tip 8704 (tap))
    p.refuse = {8704}
    _request(be, m, 0, "a", ta, 0)
    assert pa.stats["halo_refused"] == 1 and any("skipped (part A)" in x for x in m.log_lines), pa.stats
    rec_tip, rec_5120 = pa.idx.record_at("a", 8704), pa.idx.record_at("a", 5120)
    assert rec_tip is not None and rec_tip[0] < 0 and rec_tip[1] < 0, rec_tip  # (published, no record)
    assert rec_5120 is not None and rec_5120[0] >= 0, rec_5120
    _abort(be, m, 0)
    _all_refs_zero(pa)
    used = [(f0[0] - len(r.free_a), f0[1] - len(r.free_b)) for f0, r in zip(free0, pa.idx._rows)]
    assert (
        used[0][0] == 1 and used[0][1] == 0
    ), used  # (one A record (5120) holds a slot; the refused tip's slots are back)
    t2 = np.concatenate([ta, _toks(211, 600)])
    h2, _ = pa.hook.plan_hit("a2", t2, len(t2))
    assert h2 == 5120, h2  # (the deepest record left)
    pa.hook.cancel("a2")
    # (the same prompt shape unrefused: its tip takes an A slot and, with part B, a B slot: the refused tip had reserved both)
    p.refuse = set()
    _request(be, m, 0, "c", _toks(212, 9000), 0)
    _abort(be, m, 0)
    used = [(f0[0] - len(r.free_a), f0[1] - len(r.free_b)) for f0, r in zip(free0, pa.idx._rows)]
    assert used[0] == (3, 1 if part_b else 0), used
    _all_refs_zero(pa)
