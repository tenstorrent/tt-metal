# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""G0 (pone Ph1 ST-1, track store): CPU tests of tt/p_store.py (PagedPStore, rel7's store as P's store: the write path) and P's
tt/store_api.py, no device, no ttnn import (a fake ttnn is installed in sys.modules).

  * id math against rel7's OWN layout code: PagedKVPool.phys_rows (pages fragmented by interleaved admits / grows of several users), the
    column-sharded key slab of DSV41DecodeIndexer.load_keys (entry e on column e % cols at slot e // cols) and its replicated head slab, the
    rings (slot p % ring_rows); per user, source layer, ratio 1 / 2, page edges, 64-aligned chunk starts, chunk sizes 1024 / 2048 / 3072 / 5120;
  * a data-carrying, ALIASING fake ttnn (a reshape is a view of its parent's buffer; deallocate frees the buffer; every consumer asserts its
    inputs are alive, a second free of a buffer fails): PagedPStore driven through store_api.publish as P's compressor drives it, chunk after
    chunk, then the pool / key slabs / rings compared with the layouts above, everything outside the user's rows untouched, no temporary
    left allocated, the caller's rows never freed;
  * PInProc.store_steps (pf_two_node/p7_inproc.py) with a fake runtime: bind / chunk / carries / finish order, ids from the caller.

    cd models/demos/blackhole/deepseek_v41_flash/tests && PYTHONPATH=<tree>:. pytest --noconftest -q test_p_store_cpu.py
"""

import os
import sys
import types

import pytest
import torch

ROWS, COLS = 4, 8
SENT = -7.0  # every slab / pool row starts at this value: a write outside the user's rows shows up


# ==================================================================================================== fake ttnn
class _Buf:
    n = 0

    def __init__(self):
        _Buf.n += 1
        self.uid, self.alive = _Buf.n, True


class _Shape(tuple):
    """ttnn.Shape as the store may use it: int indices, iteration, len; NO slices (ttnn.Shape.__getitem__ takes an int)"""

    def __getitem__(self, i):
        assert isinstance(i, int), "ttnn.Shape takes no slice"
        return tuple.__getitem__(self, i)


class _T:
    """A mesh tensor: logical ``shape`` (per device), per-device data ``d`` {(r, c): torch tensor} (512-wide rows are carried as 8 values to keep
    the test small: the row copies never look inside a row). ``buf`` is shared by views."""

    def __init__(self, shape, d, dtype="bf16", layout="rm", buf=None, host=False):
        self.shape, self.d, self.dtype, self.layout = _Shape(int(v) for v in shape), d, dtype, layout
        self.buf, self.host = buf or _Buf(), host

    def is_allocated(self):
        return self.buf.alive

    def buffer_address(self):
        return self.buf.uid

    def buffer_unique_id(self):  # (the tracker's id of the buffer: a view shares its buffer's)
        return 1_000_000 + self.buf.uid


def _need(*ts):
    for t in ts:
        assert t.is_allocated(), "read of a freed (or aliased-and-freed) tensor"


def _w(width):
    return 8 if int(width) == 512 else int(width)


def _fp4_ref(x):
    """fp4 (e2m1, per-32 power-of-two scale) quantise-dequantise as rel7's DSV41DecodeIndexer._fp4_blocks computes it (fp32)."""
    sh = x.shape
    f = x.float().reshape(-1, 32)
    amax = f.abs().amax(dim=-1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(torch.clamp(amax, min=6 * 2.0**-126) / 6.0)))
    y = torch.clamp(f / scale, -6.0, 6.0)
    mag = y.abs()
    step = (mag >= 2.0).float() * 0.5 + ((mag >= 4.0).float() * 1.0 + 0.5)
    r = torch.floor(mag / step + 0.5)
    return (r * step * torch.sign(y) * scale).reshape(sh)


class FakeTTNN(types.ModuleType):
    ROW_MAJOR_LAYOUT, TILE_LAYOUT, DRAM_MEMORY_CONFIG = "rm", "tile", "dram"
    uint32, int32, bfloat16, bfloat8_b, float32, fp8_e4m3, uint8 = "u32", "i32", "bf16", "bfp8", "f32", "fp8", "u8"

    def __init__(self, md):
        super().__init__("ttnn")
        self.md = md
        self.live = {}  # buf uid -> tensor (device tensors made by the fake, not freed yet)
        self.calls = []

    # ---- construction
    def _dev(self, shape, d, dtype, layout):
        t = _T(shape, d, dtype, layout)
        self.live[t.buf.uid] = t
        return t

    def Shape(self, s):
        return list(s)

    def ShardTensor2dMesh(self, md, dims, mesh_shape):
        return ("shard", tuple(dims), tuple(mesh_shape))

    def ReplicateTensorToMesh(self, md):
        return ("rep",)

    def _shards(self, x, mapper):
        out = {}
        for r in range(ROWS):
            for c in range(COLS):
                v = x
                if mapper is not None and mapper[0] == "shard":
                    d0, d1 = mapper[1]
                    if d0 is not None:
                        v = v.chunk(ROWS, dim=d0)[r]
                    if d1 is not None:
                        v = v.chunk(COLS, dim=d1)[c]
                out[(r, c)] = v.clone()
        return out

    def from_torch(self, x, dtype=None, layout=None, mesh_mapper=None, device=None, memory_config=None):
        d = self._shards(x, mesh_mapper)
        shape = list(next(iter(d.values())).shape)
        if device is None:
            return _T(shape, d, dtype, layout, host=True)
        return self._dev(shape, d, dtype, layout)

    def to_device(self, host, md, memory_config=None):
        assert host.host
        return self._dev(host.shape, {k: v.clone() for k, v in host.d.items()}, host.dtype, host.layout)

    def allocate_tensor_on_device(self, shape, dtype, layout, md, mc):
        w = list(shape)
        if dtype != self.uint32:  # (row data: 512-wide rows carried as 8 values; id lists as they are)
            w[-1] = _w(w[-1])
        return self._dev(shape, {k: torch.zeros(w) for k in self._keys()}, dtype, layout)

    def zeros(self, shape, dtype=None, layout=None, device=None, memory_config=None):
        return self.allocate_tensor_on_device(shape, dtype, layout, device, memory_config)

    def _keys(self):
        return [(r, c) for r in range(ROWS) for c in range(COLS)]

    def copy_host_to_device_tensor(self, host, dev):
        _need(dev)
        assert host.host and host.shape == dev.shape and host.dtype == dev.dtype, (
            host.shape,
            dev.shape,
            host.dtype,
            dev.dtype,
        )
        for k in dev.d:
            dev.d[k].copy_(host.d[k])
        self.calls.append(("h2d", tuple(dev.shape)))

    def deallocate(self, t):
        assert t.buf.alive, "double free"
        t.buf.alive = False
        self.live.pop(t.buf.uid, None)

    # ---- ops
    def reshape(self, t, shape, sub_core_grids=None):
        _need(t)
        v = _T(shape, {k: x.reshape(*shape[:-1], x.shape[-1]) for k, x in t.d.items()}, t.dtype, t.layout, buf=t.buf)
        return v  # a VIEW: same buffer

    def slice(self, t, a, b, memory_config=None):
        _need(t)
        idx = tuple(slice(int(x), int(y)) for x, y in zip(a, b))
        d = {k: x[idx].clone() for k, x in t.d.items()}
        return self._dev([int(y) - int(x) for x, y in zip(a, b)], d, t.dtype, t.layout)

    def to_layout(self, t, layout, memory_config=None, sub_core_grids=None):
        _need(t)
        return self._dev(t.shape, {k: x.clone() for k, x in t.d.items()}, t.dtype, layout)

    def typecast(self, t, dtype, output_tensor=None):
        _need(t)
        if output_tensor is not None:  # (written in place: the caller's persistent tensor)
            _need(output_tensor)
            assert output_tensor.dtype == dtype and list(output_tensor.shape) == list(t.shape), (
                output_tensor.shape,
                t.shape,
            )
            for k in output_tensor.d:
                output_tensor.d[k].copy_(t.d[k].reshape(output_tensor.d[k].shape))
            return output_tensor
        return self._dev(t.shape, {k: x.clone() for k, x in t.d.items()}, dtype, t.layout)

    def embedding(self, ids, tab, layout=None):
        _need(ids, tab)
        assert len(tab.shape) == 2 and tab.layout == "rm"
        d = {k: tab.d[k][ids.d[k].reshape(-1).long()].reshape(1, -1, tab.d[k].shape[-1]) for k in tab.d}
        return self._dev(
            [1, int(ids.shape[-1]), int(tab.shape[-1])], d, tab.dtype, "tile" if layout == "tile" else "rm"
        )

    def fp4(self, t):
        _need(t)
        assert t.layout == "tile" and t.dtype == "bf16"
        return self._dev(t.shape, {k: _fp4_ref(x) for k, x in t.d.items()}, "bf16", "tile")


def _pages(x):
    """[..., R, 128] -> [R_flat / 32 * 4, 32, 32] tile pages (page = flat tile row * 4 + tile column)."""
    f = x.reshape(-1, 128)
    return f.reshape(-1, 32, 4, 32).permute(0, 2, 1, 3).reshape(-1, 32, 32)


def _unpages(p, shape):
    """inverse of ``_pages`` into ``shape`` ([..., R, 128])"""
    return p.reshape(-1, 4, 32, 32).permute(0, 2, 1, 3).reshape(shape)


def _row_copy_raw(fk):
    def row_copy_raw(dst, src, ids, n, c0=0, base_offset=0, n_cores=64, g=8, dst_page_b=None, row_b=None):
        _need(dst, src, ids)
        if dst.layout == "rm":  # (a raw row copy into the fp8 pool: rows as they are)
            # (raw bytes: an fp8 pool / view and a uint8 staging are the same 512 B rows)
            assert src.layout == "rm" and {src.dtype, dst.dtype} <= {"fp8", "u8"} and int(ids.shape[-1]) >= c0 + n
            for k in dst.d:
                P, S = dst.d[k].reshape(-1, dst.d[k].shape[-1]), src.d[k].reshape(-1, src.d[k].shape[-1])
                idv = ids.d[k].reshape(-1)[c0 : c0 + n].long()
                m = idv != -1
                P[idv[m] + int(base_offset)] = S[c0 : c0 + idv.numel()][
                    m
                ]  # (the kernel: dst[ids[c0 + i] + base] = src[c0 + i])
            fk.calls.append(("row_copy_raw_rm", n))
            return
        assert dst_page_b == row_b == 1088 and dst.dtype == src.dtype == "bfp8" and dst.layout == src.layout == "tile"
        assert int(ids.shape[-1]) == n, (ids.shape, n)
        for k in dst.d:
            sp = _pages(src.d[k])
            idv = ids.d[k].reshape(-1)[c0 : c0 + n].long()
            m = idv != -1
            if not bool(m.any()):
                continue
            dp = _pages(dst.d[k])  # (a copy: written back below)
            dst_ids = idv[m] + int(base_offset)  # (the kernel adds base_offset to every non-SKIP id)
            assert int(dst_ids.max()) < dp.shape[0], "page outside the slab"
            dp[dst_ids] = sp[c0 : c0 + idv.numel()][m]
            dst.d[k].copy_(_unpages(dp, dst.d[k].shape))
        fk.calls.append(("row_copy_raw", n))

    return row_copy_raw


def _scatter(fk):
    def paged_scatter_rows(pool, src, row_ids, n_cores=16, base_offset=0):
        _need(pool, src, row_ids)
        assert src.layout == "rm" and src.dtype == "bf16" and int(row_ids.shape[-1]) == int(src.shape[-2])
        for k in pool.d:
            P, S = pool.d[k].reshape(-1, pool.d[k].shape[-1]), src.d[k].reshape(-1, src.d[k].shape[-1])
            idv = row_ids.d[k].reshape(-1).long()
            m = idv != -1
            P[idv[m] + int(base_offset)] = S[m]
        fk.calls.append(("scatter", int(src.shape[-2]), int(base_offset)))

    return paged_scatter_rows


class _MD:
    shape = (ROWS, COLS)


@pytest.fixture
def fk(monkeypatch):
    md = _MD()
    t = FakeTTNN(md)
    monkeypatch.setitem(sys.modules, "ttnn", t)
    po = types.ModuleType("models.demos.blackhole.deepseek_v41_flash.tt.paged_ops")
    po.paged_scatter_rows = _scatter(t)
    kx = types.ModuleType("models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy")
    kx.row_copy_raw = _row_copy_raw(t)
    f4 = types.ModuleType("models.demos.blackhole.deepseek_v41_flash.tt.pf_fp4")
    f4.fp4_fused = t.fp4
    import models.demos.blackhole.deepseek_v41_flash.tt as dtt

    for name, mod in (("paged_ops", po), ("kx_raw_copy", kx), ("pf_fp4", f4)):
        monkeypatch.setitem(sys.modules, f"models.demos.blackhole.deepseek_v41_flash.tt.{name}", mod)
        monkeypatch.setattr(dtt, name, mod, raising=False)
    monkeypatch.delenv("DS41_STORE", raising=False)
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PSm

    def scatter_lut(
        pool, src, row_ids, lut, n_cores=64, base_offset=0
    ):  # (the LUT kernel's semantics: = the converting scatter)
        _need(lut)
        assert int(lut.shape[-1]) == 32768
        t.calls.append(("scatter_lut", int(src.shape[-2])))
        return po.paged_scatter_rows(pool, src, row_ids, n_cores=n_cores, base_offset=base_offset)

    monkeypatch.setattr(PSm, "scatter_lut", scatter_lut)
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setattr(store_api, "_ACTIVE", [None])
    return t


# ==================================================================================================== rel7's own layout code
def _pool(U, num_pages, ring_rows=128, n_ring_layers=40, max_ctx=1 << 20):
    """rel7's PagedKVPool (its real host methods: user_key, admit, grow, phys_rows, table_host, ring_base) without a device (the fake ttnn
    of the ``fk`` fixture in sys.modules)."""
    from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageAllocator

    assert isinstance(sys.modules.get("ttnn"), FakeTTNN), "use the fk fixture"
    path = os.path.join(_D_TT, "paged_ops.py")
    src = open(path).read()
    mod = types.ModuleType("_rel7_paged_ops_real")
    mod.__file__ = path
    exec(
        compile(src, "paged_ops.py", "exec"), mod.__dict__
    )  # (the real module: the fixture may have faked the package's paged_ops)
    p = mod.PagedKVPool.__new__(mod.PagedKVPool)
    p.md, p.T, p.num_pages, p.ring_rows = _MD(), U, num_pages, ring_rows
    p.rows, p.cols = ROWS, COLS
    p.B = ROWS * U
    p.max_pages = -(-max_ctx // 128)
    p.ring_origin = num_pages * 320
    p.n_ring_layers = n_ring_layers
    p.scratch_origin = p.ring_origin + n_ring_layers * U * ring_rows
    p.total_rows = p.scratch_origin
    p.allocs = [PageAllocator(num_pages, 128, p.max_pages) for _ in range(ROWS)]
    p.page_table = None
    p.sync_page_table = lambda: None
    return p


_D_TT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt")


def _fragment(pool, users, tokens, seed=0):
    """admit / grow ``users`` in an interleaved order so every user's pages are scattered over the pool"""
    g = torch.Generator().manual_seed(seed)
    for b in users:
        pool.admit(b, 1)
    left = {b: tokens[b] for b in users}
    while any(v > 0 for v in left.values()):
        for b in users:
            if left[b] > 0:
                step = int(torch.randint(64, 700, (1,), generator=g))
                have = pool.allocs[b // pool.T].length[b]
                pool.grow(b, min(have + step, tokens[b]))
                left[b] = tokens[b] - pool.allocs[b // pool.T].length[b]


# ==================================================================================================== id math (no ttnn)
@pytest.mark.parametrize("U", [1, 2, 4])
@pytest.mark.parametrize("S", [1024, 2048, 3072, 5120])
def test_pool_ids_match_rel7_phys_rows(fk, U, S):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    users = list(range(ROWS * U))
    tokens = {b: 6000 + 977 * b for b in users}
    need = max(sum(-(-tokens[b] // 128) for b in users if b // U == r) for r in range(ROWS))
    pool = _pool(U, num_pages=need + 16)
    _fragment(pool, users, tokens, seed=S + U)
    for b in users[:: max(1, U - 1)]:
        pages = PS.user_page_row(pool, b)
        assert torch.equal(pages, pool.table_host()[b][: pages.numel()].long())
        n_tok = tokens[b]
        for lo in list(range(0, n_tok, 64))[::7] + [
            128 * 3 - 64,
            128 * 5,
        ]:  # 64-aligned starts, page edges and mid-page
            hi = min(lo + S, n_tok)
            if hi <= lo:
                continue
            for L in (2, 8, 14, 20):
                r = PS.SRC_RATIO[L]
                e0, e1 = lo // r, hi // r
                ids = PS.pool_row_ids(pages, r, e0, S // r, e1 - e0)
                want = pool.phys_rows(b, L, torch.arange(e0, e1))
                assert torch.equal(ids[: e1 - e0] + PS.SRC_OFF[L], want), (b, L, lo, hi)
                assert bool((ids[e1 - e0 :] == PS.SKIP).all())
                # rows inside the user's own pages, inside the page region, one row per entry
                v = ids[: e1 - e0]
                assert (
                    bool(((v // 320)[:, None] == pages[None, :]).any(dim=1).all()) and int(v.max()) < pool.ring_origin
                )
                assert v.unique().numel() == v.numel()


def test_pool_ids_need_grown_pages():
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    pages = torch.tensor([5, 9])  # 256 tokens
    PS.pool_row_ids(pages, 1, 0, 256, 256)
    with pytest.raises(AssertionError, match="need 3 pages"):
        PS.pool_row_ids(pages, 1, 128, 256, 256)


def test_mesh_rows_ids_skip_other_rows():
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    m = PS.mesh_rows_ids(torch.arange(10), ROWS, 2)
    assert m.dtype == torch.int32 and m.shape == (ROWS, 10)
    assert torch.equal(m[2], torch.arange(10, dtype=torch.int32)) and bool((m[[0, 1, 3]] == -1).all())


def _sim_keys(ix, u, chunks, keys_all, cols, static=False):
    """Apply key_plan's ids for each chunk to host slabs: column-sharded k_cache [cols][UD, NL, 128], k_head [UD, NH, 128] (or natural k_cache)."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    r = ix.ratio
    UD, NL = ix.k_cache.shape[0], ix.k_cache.shape[2]
    kc = [torch.full((UD, NL, 128), SENT) for _ in range(cols if ix.cs else 1)]
    kh = torch.full((UD, ix.n_head, 128), SENT) if ix.cs else None
    for lo, hi, S in chunks:
        n, e0, nv = S // r, lo // r, hi // r - lo // r
        rows = torch.zeros(n, 128)
        rows[:nv] = keys_all[e0 : e0 + nv]
        plan = PS.key_plan(ix, u, e0, n, nv, cols, static=static)

        def copy(dst, src_rows, tab):
            ids, base = tab
            m = ids != -1
            dp = _pages(dst)
            assert int((ids[m] + base).max()) < dp.shape[0], "page outside the slab"
            dp[ids[m] + base] = _pages(src_rows)[m]
            dst.copy_(_unpages(dp, dst.shape))

        if plan["cs"] is not None:
            deint = PS.deinterleave_ids(n, cols).reshape(cols, n // cols)
            for c in range(cols):
                copy(kc[c], rows[deint[c].long()], plan["cs"])
        if plan["nat"] is not None:
            copy(kh if plan["target_nat"] == "k_head" else kc[0], rows, plan["nat"])
    return kc, kh


def _ix(ratio, cs, UD, max_ctx, head_pos=1024, cols=COLS):
    """the slab geometry of rel7's DSV41DecodeIndexer (n_alloc / n_global / n_head as its __init__ computes them)"""
    n_alloc = -(-(max_ctx // ratio + 32) // 32) * 32
    if cs:
        n_alloc = -(-n_alloc // (32 * cols)) * (32 * cols)
        NL = n_alloc // cols
        n_head = min(n_alloc, -(-(head_pos // ratio + 32) // 32) * 32)
    else:
        NL, n_head = n_alloc, 0
    return types.SimpleNamespace(
        ratio=ratio,
        cs=cs,
        n_head=n_head,
        k_cache=types.SimpleNamespace(shape=[UD, 1, NL, 128]),
        k_head=types.SimpleNamespace(shape=[UD, 1, n_head, 128]) if cs else None,
    )


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cs", [True, False])
@pytest.mark.parametrize("S", [1024, 2048, 3072, 5120])
def test_key_slab_layout_matches_rel7(ratio, cs, S, static):
    """a prompt of n tokens in chunks of S (last one partial) -> rel7's load_keys layout: cs slab [u, 0, j] on column c = entry j * cols + c,
    head slab entries [0, n_head) in order; no write outside user u's rows"""
    n_tok = 3 * S + 1536 + 64  # (a partial, 64-aligned last chunk)
    UD, u = 4, 2
    ix = _ix(ratio, cs, UD, max_ctx=n_tok + 4096, head_pos=S + 512)
    E = n_tok // ratio
    g = torch.Generator().manual_seed(S + ratio)
    keys_all = torch.randn(E, 128, generator=g)
    chunks = [(lo, min(lo + S, n_tok), S) for lo in range(0, n_tok, S)]
    kc, kh = _sim_keys(ix, u, chunks, keys_all, COLS, static=static)
    if cs:
        NL = ix.k_cache.shape[2]
        full = torch.zeros(NL * COLS, 128)
        full[:E] = keys_all
        want = full.reshape(NL, COLS, 128).permute(1, 0, 2)  # [cols, NL, 128] (DSV41DecodeIndexer.load_keys, one user)
        for c in range(COLS):
            nc = -(-(E - c) // COLS)  # entries of column c
            assert torch.equal(kc[c][u, :nc], want[c, :nc]), c
            assert bool((kc[c][[x for x in range(UD) if x != u]] == SENT).all())
        m = min(E, ix.n_head)
        assert torch.equal(kh[u, :m], keys_all[:m])
        assert bool((kh[[x for x in range(UD) if x != u]] == SENT).all())
    else:
        assert torch.equal(kc[0][u, :E], keys_all)
        assert bool((kc[0][[x for x in range(UD) if x != u]] == SENT).all())


@pytest.mark.parametrize("lo", [256, 1024 + 256, 64])
def test_key_plan_refuses_unaligned_cs_start(lo):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    ix = _ix(2, True, 4, 1 << 16)
    with pytest.raises(AssertionError, match="multiple of 32 x 8"):
        PS.key_plan(ix, 0, lo // 2, 1024 // 2, 512 // 2, COLS)


def test_key_plan_last_user_end_of_slab():
    """the user's last tile rows stop at its own slab end (a full slab: the next user's rows are never touched)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    ix = _ix(1, True, 2, 8192)
    NL = ix.k_cache.shape[2]
    e0 = (NL * COLS - 1024) // (32 * COLS) * (32 * COLS)
    for static in (False, True):  # (static: the last chunk would pass the slab end -> exact ids, base 0)
        ids, base = PS.key_plan(ix, 1, e0, 1024, NL * COLS - e0, COLS, static=static)["cs"]
        v = ids[ids >= 0] + base
        assert int(v.max()) // 4 < 2 * (NL // 32)
    with pytest.raises(AssertionError, match="past the user's slab end"):
        PS.tile_row_ids(10, 2 * (NL // 32) - 3, 5, 2 * (NL // 32))


@pytest.mark.parametrize("order", ["natural", "snapshot"])
@pytest.mark.parametrize("R", [128, 160, 288])
@pytest.mark.parametrize("end", [64, 128, 200, 5120, 12800 + 64])
def test_ring_ids(R, end, order):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    car, zero = PS.ring_ids(end, R, order)
    pos = PS.carry_positions(end, order)
    if order == "snapshot":  # (row k holds the position p in [end - 128, end) with p % 128 == k)
        assert sorted(pos.tolist()) == list(range(end - 128, end))
        assert all(p % 128 == k for k, p in enumerate(pos.tolist()))
    else:
        assert pos.tolist() == list(range(end - 128, end))
    ring = torch.full((R,), SENT)
    for i, s in enumerate(car.tolist()):
        if s != -1:
            ring[s] = float(pos[i])  # the position's row
    for s in zero.tolist():
        if s != -1:
            ring[s] = 0.0
    want = torch.zeros(R)
    for p in range(max(0, end - 128), end):
        want[p % R] = float(p)
    assert torch.equal(ring, want)


# ==================================================================================================== store_api
def test_store_api_slab_default_publishes_nothing(fk, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    assert store_api.mode() == "slab"
    assert store_api.publish(("latents", 2), object(), 0, 64) is False  # no store installed and none needed
    monkeypatch.setenv("DS41_STORE", "paged")
    with pytest.raises(RuntimeError, match="no store is installed"):
        store_api.publish(("latents", 2), object(), 0, 64)
    with store_api.paused():  # (the runtime's warm-up compile: no request, nothing published, no store needed)
        assert store_api.publish(("latents", 2), object(), 0, 64) is False
    s = store_api.SlabStore()
    store_api.install(s)
    s.bind(3, 1, 0, 4096)
    assert store_api.publish(("keys", 20), object(), 0, 64) is True
    s.chunk(0, 64, 1024)
    out = s.finish()
    assert out["key_writes"] == 1 and out["chunks"] == 1 and s.binding is None
    s.bind(3, 1, 0, 4096)  # (stats are per request)
    assert s.finish()["key_writes"] == 0
    assert s.resume_ok() is False  # (ST-1: no resume from the store; the APC plans no hits)
    for f in ("kv_view", "key_view"):
        with pytest.raises(NotImplementedError, match="TODO\\(D1"):
            getattr(s, f)(2, 0, 64)
    with pytest.raises(NotImplementedError, match="TODO\\(D1"):
        s.carry(2, 64)


# ==================================================================================================== PagedPStore end to end (aliasing fake ttnn)
def _dmodel(fk, U, cs, num_pages=160, R=128, max_ctx=8192, head_pos=1024):
    pool = _pool(U, num_pages, ring_rows=R)
    pool.pool = fk._dev(
        [1, 1, pool.total_rows, 512], {k: torch.full((pool.total_rows, 8), SENT) for k in fk._keys()}, "fp8", "rm"
    )
    owners = {}
    for L in (2, 8, 14, 20):
        g = _ix(2 if L != 20 else 1, cs, U, max_ctx, head_pos)
        UD, NL = g.k_cache.shape[0], g.k_cache.shape[2]
        kc = fk._dev([UD, 1, NL, 128], {k: torch.full((UD, 1, NL, 128), SENT) for k in fk._keys()}, "bfp8", "tile")
        kh = None
        if cs:
            kh = fk._dev(
                [UD, 1, g.n_head, 128],
                {k: torch.full((UD, 1, g.n_head, 128), SENT) for k in fk._keys()},
                "bfp8",
                "tile",
            )
        owners[L] = types.SimpleNamespace(ratio=g.ratio, cs=cs, n_head=g.n_head, k_cache=kc, k_head=kh)
    attns = {L: types.SimpleNamespace(ring_slot=L) for L in range(40)}
    return types.SimpleNamespace(pool=pool, U=U, md=fk.md, index_owner=owners, attns=attns)


def _lat_rows(L, lo, hi, S, r, seed=1):
    """the chunk's rows as P's compressor hands them over: [S / r, 8 (of 512)], natural order from entry lo / r, rows past the groups zero"""
    g = torch.Generator().manual_seed(seed * 100003 + L * 1009 + lo)
    x = torch.zeros(S // r, 8)
    nv = hi // r - lo // r
    x[:nv] = torch.randn(nv, 8, generator=g)
    return x


def _key_rows(L, lo, hi, S, r):
    g = torch.Generator().manual_seed(7 * 100003 + L * 1009 + lo)
    x = torch.zeros(S // r, 128)
    nv = hi // r - lo // r
    x[:nv] = torch.randn(nv, 128, generator=g)
    return x


def _rep(fk, x, shape):
    return fk._dev(shape, {k: x.clone() for k in fk._keys()}, "bf16", "rm")


@pytest.mark.parametrize("lat_cast", ["off", "rm", "lut"])
@pytest.mark.parametrize("key_ids", ["static", "refresh"])
@pytest.mark.parametrize("cs", [True, False])
@pytest.mark.parametrize("key_fmt", ["fp4", "bf16"])
@pytest.mark.parametrize("S", [1024, 2048])
@pytest.mark.parametrize("R", [128, 288])
def test_paged_store_end_to_end(fk, monkeypatch, cs, key_fmt, S, R, key_ids, lat_cast):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEY_IDS", key_ids)
    monkeypatch.setenv("PONE_STORE_LAT_CAST", lat_cast if lat_cast != "lut" else "off")
    monkeypatch.setenv("PONE_STORE_LAT_KERNEL", "lut" if lat_cast == "lut" else "stock")
    monkeypatch.setenv("PONE_STORE_EMB_TILE", "1" if key_ids == "static" else "0")
    U, b = 2, 5  # user 5 = mesh row 2, local user 1
    d = _dmodel(fk, U, cs, R=R)
    _fragment(d.pool, [x for x in range(ROWS * U) if x != b], {x: 900 + 311 * x for x in range(ROWS * U)}, seed=3)
    before = set(fk.live)
    st = PS.PagedPStore(d, chunk_sizes=(S,), key_fmt=key_fmt)
    persistent = set(fk.live)
    own = persistent - before  # (the store's persistent id tables / zeros)
    assert own
    n_tok = 2 * S + 640  # (partial last chunk)
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    caller = []
    for lo in range(0, n_tok, S):
        hi = min(lo + S, n_tok)
        st.chunk(lo, hi, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            lat = _rep(fk, _lat_rows(L, lo, hi, S, r), [1, 1, S // r, 512])
            key = _rep(fk, _key_rows(L, lo, hi, S, r), [1, 1, S // r, 128])
            assert store_api.publish(("latents", L), lat, lo, hi) and store_api.publish(("keys", L), key, lo, hi)
            assert lat.is_allocated() and key.is_allocated()  # (the caller's rows: never freed by the store)
            caller += [lat, key]
    # every temporary of the writes is freed; only the store's persistent tables and the caller's rows are alive
    left = set(fk.live) - persistent - {t.buf.uid for t in caller}
    assert not left, [fk.live[k].shape for k in left]
    carry = {L: torch.randn(128, 8) for L in (0, 7, 19)}
    for L, x in carry.items():
        st.put_carry(L, _rep(fk, x, [1, 1, 128, 512]), n_tok)
    out = st.finish()
    assert out["latent_writes"] == 4 * 3 and out["key_writes"] == 4 * 3 and out["carries"] == 3 and st.binding is None
    mrow, u = b // U, b % U
    # ---- latents: rel7's phys_rows of every complete group, on the user's mesh row (all columns); nothing else changed
    pool = d.pool
    written = torch.zeros(pool.total_rows, dtype=torch.bool)
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        for lo in range(0, n_tok, S):
            hi = min(lo + S, n_tok)
            e = torch.arange(lo // r, hi // r)
            rows = pool.phys_rows(b, L, e)
            want = _lat_rows(L, lo, hi, S, r)[: e.numel()]
            for c in range(COLS):
                assert torch.equal(pool.pool.d[(mrow, c)][rows], want), (L, lo, c)
            written[rows] = True
    # ---- rings of the carried layers: slot p % R <- position p in [n - 128, n), other slots zero
    for L, x in carry.items():
        base = pool.ring_base(L) + u * R
        want = torch.zeros(R, 8)
        for i, p in enumerate(range(n_tok - 128, n_tok)):
            want[p % R] = x[i]
        for c in range(COLS):
            assert torch.equal(pool.pool.d[(mrow, c)][base : base + R], want)
        written[base : base + R] = True
    for c in range(COLS):
        assert bool((pool.pool.d[(mrow, c)][~written] == SENT).all())
    for r_ in range(ROWS):
        if r_ != mrow:
            for c in range(COLS):
                assert bool((pool.pool.d[(r_, c)] == SENT).all())
    # ---- keys: rel7's load_keys layout of (fp4 of) the chunk keys, user u of mesh row 2 only
    for L, ix in d.index_owner.items():
        r = ix.ratio
        E = n_tok // r
        nat = torch.cat(
            [
                _key_rows(L, lo, min(lo + S, n_tok), S, r)[: min(lo + S, n_tok) // r - lo // r]
                for lo in range(0, n_tok, S)
            ]
        )
        nat = _fp4_ref(nat) if key_fmt == "fp4" else nat
        for (r_, c), kc in ix.k_cache.d.items():
            others = [x for x in range(U) if x != u]
            if r_ != mrow:
                assert bool((kc == SENT).all())
                continue
            assert bool((kc[others] == SENT).all())
            if cs:
                nc = -(-(E - c) // COLS)
                assert torch.equal(kc[u, 0, :nc], nat[c::COLS][:nc]), (L, c)
            else:
                assert torch.equal(kc[u, 0, :E], nat)
        if cs:
            for (r_, c), kh in ix.k_head.d.items():
                if r_ != mrow:
                    assert bool((kh == SENT).all())
                    continue
                m = min(E, ix.n_head)
                assert torch.equal(kh[u, 0, :m], nat[:m])
    st.free()
    assert not (set(fk.live) & own)


@pytest.mark.parametrize("cs", [True, False])
def test_paged_store_warm_writes_nothing(fk, monkeypatch, cs):
    """warm() runs every write program once with all-SKIP tables: pool / slabs untouched, no temporary left; a request after it is
    written correctly (its tables refreshed)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    monkeypatch.setenv("DS41_STORE", "paged")
    d = _dmodel(fk, 2, cs)
    st = PS.PagedPStore(d, chunk_sizes=(1024, 2048))
    alive = set(fk.live)
    n_calls = len(fk.calls)
    st.warm()
    kinds = [c[0] for c in fk.calls[n_calls:]]
    # (2 sizes x 2 ratios, each with both latent kernels (the fake LUT kernel scatters too), + 2 ring scatters)
    assert (
        kinds.count("scatter_lut") == 2 * 2
        and kinds.count("scatter") == 2 * 2 * 2 + 2
        and kinds.count("row_copy_raw") >= 2 * 2
    )
    assert set(fk.live) == alive  # (no temporary left)
    for k, t in fk.live.items():
        if t.dtype in ("fp8", "bfp8"):
            assert all(bool((x == SENT).all()) for x in t.d.values()), "warm wrote data"
    # a request after warm: chunk 0 of user 3, latents of source 20 land where rel7's phys_rows says
    st.bind(3, None, 0, 1024)
    st.chunk(0, 1024, 1024)
    x = _lat_rows(20, 0, 1024, 1024, 1)
    st.write_latents(20, _rep(fk, x, [1, 1, 1024, 512]), 0, 1024)
    rows = d.pool.phys_rows(3, 20, torch.arange(1024))
    assert torch.equal(d.pool.pool.d[(1, 0)][rows], x)
    st.finish()


def test_paged_store_refuses_rows_below_write_from_and_wrong_size(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    d = _dmodel(fk, 2, True)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    st.bind(1, None, 2048, 4096)
    lat = _rep(fk, torch.zeros(512, 8), [1, 1, 512, 512])
    with pytest.raises(AssertionError):
        st.write_latents(2, lat, 1024, 2048)  # below write_from
    with pytest.raises(AssertionError, match="no id tables"):
        st.chunk(2048, 4096, 2048)
    with pytest.raises(AssertionError, match="own mesh row"):
        PS.PagedPStore(d, chunk_sizes=(1024,)).bind(1, 2, 0, 1024)


def test_paged_store_ids_refreshed_once_a_chunk(fk, monkeypatch):
    """one h2d per id table a chunk (the ratio-2 sources 2 / 8 / 14 share theirs), none for a repeated write"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    monkeypatch.setenv("DS41_STORE", "paged")
    d = _dmodel(fk, 2, True)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    st.bind(0, None, 0, 4096)
    n0 = st.stats["h2d"]  # (the first chunk uploads every table: the static key lists once a mesh row)
    st.chunk(0, 1024, 1024)
    per_chunk = st.stats["h2d"] - n0
    assert per_chunk == 2 * 3  # (lat, k_cache, k_head) x 2 ratios
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        st.write_latents(L, _rep(fk, torch.zeros(1024 // r, 8), [1, 1, 1024 // r, 512]), 0, 1024)
        st.write_keys(L, _rep(fk, torch.zeros(1024 // r, 128), [1, 1, 1024 // r, 128]), 0, 1024)
    assert st.stats["h2d"] - n0 == per_chunk
    # PONE_STORE_KEY_IDS=static (default): past the head slab, a chunk uploads only its 2 latent id lists (the key lists are static)
    st.chunk(1024, 2048, 1024)  # (both ratios straddle their head slab's end here: exact head ids)
    n1 = st.stats["h2d"]
    st.chunk(2048, 3072, 1024)
    assert st.stats["h2d"] - n1 == 2


# ==================================================================================================== P chunk traces (pone perf-trace §11)
def _replay_pass(fk, monkeypatch, S, cs, n_tok, head_pos, traced, key_plan):
    """One request of ``n_tok`` tokens through a fresh store (DS41_STORE=paged, PONE_STORE_KEY_IDS=refresh). ``traced``: P's chunk
    traces emulated. A capture runs the chunk's writes AND records the store's device calls with their arguments as a trace
    bakes them (``_key_ops``: which copies, into which slab, the base offsets; the latent scatter's ids / base); a replay runs
    only the host half (``chunk``: the id tables' h2d) and re-runs the recorded calls on the persistent source rows (new
    contents, same buffers). Keys as P's runtime makes them (p_trace_set.chunk_key): cold / cont, full chunks only (the
    partial last chunk eager), plus the store's plan (store_api.chunk_plan) unless ``key_plan`` is False (the key before the fix).
    -> (the model's store items, the number of captures, the number of replays)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    U, b = 2, 5
    d = _dmodel(fk, U, cs, num_pages=320, max_ctx=8192, head_pos=head_pos)
    _fragment(d.pool, [x for x in range(ROWS * U) if x != b], {x: 900 + 311 * x for x in range(ROWS * U)}, seed=3)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    src = {}
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        src[("latents", L)] = _rep(fk, torch.zeros(S // r, 8), [1, 1, S // r, 512])
        src[("keys", L)] = _rep(fk, torch.zeros(S // r, 128), [1, 1, S // r, 128])
    po = sys.modules["models.demos.blackhole.deepseek_v41_flash.tt.paged_ops"]
    key_ops, scatter = st._key_ops, po.paged_scatter_rows
    rec = []

    def rec_key_ops(
        ix, keys_dev, n, tabs, append=None
    ):  # (wire merge: the store's _key_ops takes append= since ST-2's views)
        rec.append((key_ops, (ix, keys_dev, n, dict(tabs)), {"append": append}))
        return key_ops(ix, keys_dev, n, tabs, append=append)

    def rec_scatter(*a, **k):
        rec.append((scatter, a, k))
        return scatter(*a, **k)

    traces, n_rep = {}, 0
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    for lo in range(0, n_tok, S):
        hi = min(lo + S, n_tok)
        st.chunk(lo, hi, S)
        for (kind, L), t in src.items():  # (P's compressor output for this chunk: new contents, same buffers)
            r = PS.SRC_RATIO[L]
            x = _lat_rows(L, lo, hi, S, r) if kind == "latents" else _key_rows(L, lo, hi, S, r)
            for k in t.d:
                t.d[k].copy_(x)
        key = None
        if traced and hi == lo + S and hi < n_tok:
            plan = store_api.chunk_plan(lo)
            assert plan is not None, "refresh ids: every chunk's plan is device data"
            key = ("cold" if lo == 0 else "cont",) + ((plan,) if key_plan else ())
        if key is not None and key in traces:
            for fn, a, k in traces[key]:
                fn(*a, **k)
            n_rep += 1
            continue
        if key is not None:
            rec.clear()
            monkeypatch.setattr(st, "_key_ops", rec_key_ops)
            monkeypatch.setattr(po, "paged_scatter_rows", rec_scatter)
        for (kind, L), t in src.items():
            assert store_api.publish((kind, L), t, lo, hi)
        if key is not None:
            monkeypatch.setattr(st, "_key_ops", key_ops)
            monkeypatch.setattr(po, "paged_scatter_rows", scatter)
            traces[key] = list(rec)
    st.finish()
    store_api.install(None)
    items = {"pool": d.pool.pool.d}
    for L, ix in d.index_owner.items():
        items[f"k_cache{L}"] = ix.k_cache.d
        if ix.k_head is not None:
            items[f"k_head{L}"] = ix.k_head.d
    items = {nm: {k: v.clone() for k, v in dd.items()} for nm, dd in items.items()}
    return items, len(traces), n_rep


def _items_differ(a, b):
    return sorted(nm for nm in a if any(not torch.equal(a[nm][k], b[nm][k]) for k in a[nm]))


@pytest.mark.parametrize("cs", [True, False])
@pytest.mark.parametrize("arm", ["key_without_plan", "exact", "fixed"])
def test_paged_store_traced_across_head_slab_end(fk, monkeypatch, arm, cs):
    """pone perf-trace §11 (wire's k_head bug [M g3e / g3p vs rel7]): P's chunk traces with the store, over a request that
    crosses the head slab's end (a straddling chunk, then chunks past it), traced == eager on every store item (the pool,
    every owner's k_cache and k_head, all users and mesh rows).
      key_without_plan (the key before the fix) + PONE_STORE_IDS_DATA=0: the cont trace captured on a head chunk replays its head
          write on the chunks past the head with the straddling chunk's ids -> k_head differs (the bug, reproduced);
      exact (IDS_DATA=0, the plan in the key): the chunks past the head are their own replay class (one more capture);
      fixed (IDS_DATA=1, store's 23aa6ff85be): every chunk issues the same writes (an all-SKIP head write past the head):
          one cont trace for all of them. Eager is the same under IDS_DATA 0 and 1."""
    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEY_IDS", "refresh")
    S, head_pos = 1024, 2048  # n_head 1056 (ratio 2), 2080 (ratio 1): chunk [2048, 3072) straddles both
    n_tok = 5 * S + 640  # cold, head, straddling, 2 past the head (one capture + one replay at least), partial last
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "0")
    ref, _, _ = _replay_pass(fk, monkeypatch, S, cs, n_tok, head_pos, traced=False, key_plan=True)
    if arm == "fixed":  # (eager under IDS_DATA=1 writes the same bytes: an all-SKIP head write writes nothing)
        monkeypatch.setenv("PONE_STORE_IDS_DATA", "1")
        eager_fixed, _, _ = _replay_pass(fk, monkeypatch, S, cs, n_tok, head_pos, traced=False, key_plan=True)
        assert not _items_differ(ref, eager_fixed)
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "1" if arm == "fixed" else "0")
    got, n_cap, n_rep = _replay_pass(
        fk, monkeypatch, S, cs, n_tok, head_pos, traced=True, key_plan=arm != "key_without_plan"
    )
    bad = _items_differ(ref, got)
    if arm == "key_without_plan" and cs:
        assert bad == ["k_head14", "k_head2", "k_head20", "k_head8"], bad
        assert (n_cap, n_rep) == (2, 3)
        return
    assert not bad, bad
    two_classes = arm == "exact" and cs  # (exact: the chunks past the head are a class of their own)
    assert (n_cap, n_rep) == ((3, 2) if two_classes else (2, 3)), (n_cap, n_rep)


def test_paged_store_trace_plan(fk, monkeypatch):
    """trace_plan: None unless bound and ``chunk`` ran for that start; None under static ids where a base is a host value"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEY_IDS", "refresh")
    d = _dmodel(fk, 2, True)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    assert st.trace_plan() is None
    st.bind(5, None, 0, 4096)
    assert st.trace_plan() is None  # (no chunk yet)
    st.chunk(0, 1024, 1024)
    p0 = st.trace_plan(0)
    assert p0 == (
        1024,
        (2, (True, True, "k_head")),
        (1, (True, True, "k_head")),
        ("views", (False, False, False), False),
    )
    assert st.trace_plan(1024) is None  # (the tables are for the chunk at 0)
    store_api.install(st)
    assert store_api.chunk_plan(0) == p0
    with store_api.paused():
        assert store_api.chunk_plan(0) == ("paused",)
    store_api.install(None)
    assert store_api.chunk_plan(0) is None
    st.finish()
    monkeypatch.setenv("PONE_STORE_KEY_IDS", "static")
    st.bind(5, None, 0, 4096)  # (local user 1: a static table's base is never 0)
    st.chunk(0, 1024, 1024)
    assert st.trace_plan(0) is None
    st.finish()
    monkeypatch.setenv("DS41_STORE", "slab")
    assert store_api.chunk_plan(0) == ()


# ==================================================================================================== the driver (PInProc.store_steps)
class _Win:
    def __init__(self, fk, L):
        self.fk, self.L = fk, L
        self.tables = types.SimpleNamespace(zero_carry=_rep(fk, torch.zeros(128, 8), [1, 1, 128, 512]))
        self._tail = None

    def carry(self, cap):
        return _rep(self.fk, torch.full((128, 8), float(self.L)), [1, 1, 128, 512])


class _Runtime:
    """prefill_chunk publishes what P's compressor publishes (tt/compressor.TtServedRows.write)"""

    def __init__(self, fk, S):
        self.fk, self.S, self.calls, self.wins = fk, S, [], None

    def prefill_chunk(self, inp, kv, slot_id, actual_start, actual_end, request_id, last, global_write_start, req_ids):
        from models.demos.deepseek_v41_flash_d_p.tt import store_api

        lo, hi = actual_start, actual_end
        self.calls.append((lo, hi, req_ids is not None))
        for L, r in ((2, 2), (8, 2), (14, 2), (20, 1)):
            lat = _rep(self.fk, _lat_rows(L, lo, hi, self.S, r), [1, 1, self.S // r, 512])
            key = _rep(self.fk, _key_rows(L, lo, hi, self.S, r), [1, 1, self.S // r, 128])
            store_api.publish(("latents", L), lat, lo, hi)
            store_api.publish(("keys", L), key, lo, hi)
            self.fk.deallocate(lat)
            self.fk.deallocate(key)

    def state(self, kv, slot):
        if self.wins is None:
            self.wins = types.SimpleNamespace(window={L: _Win(self.fk, L) for L in range(40)})
        return self.wins


def test_inproc_store_steps(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api
    from pf_two_node import p7_inproc as PI

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv(
        "PONE_STORE_CARRY_SRC", "ring"
    )  # (the ring path through _Win.carry; snapshot: test_inproc_store_steps_carry_source)
    monkeypatch.setenv("DS41_DECODER_SKIP", "decode")
    fk.synchronize_device = lambda md: fk.calls.append(("sync",))
    C = types.ModuleType("caches")
    C.payload_tensor = lambda md, p: _rep(fk, torch.zeros(1, 8), [1, 8])
    Rm = types.ModuleType("server_rules")
    Rm.server_payload = lambda ids, lo, hi, chunk, sp: (lo, hi)
    base = "models.demos.deepseek_v41_flash_d_p.tests.bringup.contract"
    contract = types.ModuleType(base)
    contract.caches, contract.server_rules = C, Rm
    for k, v in ((base, contract), (base + ".caches", C), (base + ".server_rules", Rm)):
        monkeypatch.setitem(sys.modules, k, v)
    assert PI._ids_caller()  # (default on under DS41_STORE=paged)
    S = 1024
    P = PI.PInProc.__new__(PI.PInProc)
    P.ttnn, P.md, P.log, P.chunk, P.sp, P.n_layers = fk, fk.md, print, S, ROWS, 21
    P.runtime, P.kv, P.ids_ctx = _Runtime(fk, S), None, object()
    P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
    d = _dmodel(fk, 2, True)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    cap = 2 * S + 512
    tm = P.prefill_store(7400, list(range(cap + 1)), cap, st, user=3)
    assert [c[:2] for c in P.runtime.calls] == [(0, S), (S, 2 * S), (2 * S, cap)] and all(c[2] for c in P.runtime.calls)
    assert (
        tm["chunks"] == 3
        and tm["carries"] == 20
        and tm["store"]["latent_writes"] == 12
        and tm["store"]["key_writes"] == 12
    )
    assert store_api.active() is None and st.binding is None  # (uninstalled, unbound)
    assert (
        sum(1 for c in fk.calls if c == ("sync",)) == 2
    )  # (no per-chunk sync: one after the chunks, one after the carries)
    # carries freed except the cache's own (zero carry)
    for w in P.runtime.wins.window.values():
        assert w.tables.zero_carry.is_allocated()


def _inproc(fk, monkeypatch, S, runtime):
    from pf_two_node import p7_inproc as PI

    C = types.ModuleType("caches")
    C.payload_tensor = lambda md, p: _rep(fk, torch.zeros(1, 8), [1, 8])
    Rm = types.ModuleType("server_rules")
    Rm.server_payload = lambda ids, lo, hi, chunk, sp: (lo, hi)
    base = "models.demos.deepseek_v41_flash_d_p.tests.bringup.contract"
    contract = types.ModuleType(base)
    contract.caches, contract.server_rules = C, Rm
    for k, v in ((base, contract), (base + ".caches", C), (base + ".server_rules", Rm)):
        monkeypatch.setitem(sys.modules, k, v)
    P = PI.PInProc.__new__(PI.PInProc)
    P.ttnn, P.md, P.log, P.chunk, P.sp, P.n_layers = fk, fk.md, print, S, ROWS, 21
    P.runtime, P.kv, P.ids_ctx = runtime, None, object()
    P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
    return P


@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("src", ["ring", "snapshot", "select", "auto", None])
def test_inproc_store_steps_carry_source(fk, monkeypatch, src, aligned):
    """PONE_STORE_CARRY_SRC through PInProc.store_steps (None = the store's default, auto): ring = wc.carry(cap); snapshot = the
    served snapshot (refuses a cap it does not hold: n % 64 != 0, audit_wire F-W1); select = the ring gather + select (any cap);
    auto = snapshot when it serves cap, else select. The same rings where a source serves the cap; nothing left allocated.
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("DS41_DECODER_SKIP", "decode")
    if src is None:
        monkeypatch.delenv("PONE_STORE_CARRY_SRC", raising=False)
    else:
        monkeypatch.setenv("PONE_STORE_CARRY_SRC", src)
    _stub_p_window(fk, monkeypatch)
    fk.synchronize_device = lambda md: None
    S, U, user, R = 1024, 2, 3, 128
    cap = 2 * S + 576 + (0 if aligned else 21)  # (aligned: cap % 128 = 64, the snapshot's rows rotated)

    class W(_FakeWin):
        def carry(self, c):  # (the ring path: natural rows)
            self.ring_calls += 1
            return _rep(
                fk, torch.tensor([[float(self.L) + p / 65536.0] * 8 for p in range(c - 128, c)]), [1, 1, 128, 512]
            )

    rt = _Runtime(fk, S)
    rt.wins = types.SimpleNamespace(
        window={L: W(fk, cap, [None, 4, 21], lambda p, L=L: float(L) + p / 65536.0, L=L) for L in range(40)}
    )
    P = _inproc(fk, monkeypatch, S, rt)
    d = _dmodel(fk, U, True, R=R)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    live0 = set(fk.live)
    if src == "snapshot" and not aligned:  # (the snapshot source cannot serve this cap: the request fails loudly)
        with pytest.raises(ValueError, match="snapshot holds cap"):
            P.prefill_store(7401, list(range(cap + 1)), cap, st, user=user)
        assert st.binding is None
        return
    tm = P.prefill_store(7401, list(range(cap + 1)), cap, st, user=user)
    assert tm["carries"] == 20
    assert set(fk.live) - live0 == set()  # (every carry freed / none made)
    assert all(rt.wins.window[L].ring_calls == (20 > L and src == "ring") for L in range(40))
    mrow, u = user // U, user % U
    for L in (0, 7, 19):
        base = d.pool.ring_base(L) + u * R
        want = torch.zeros(R, 8)
        for p in range(cap - 128, cap):
            want[p % R] = float(L) + p / 65536.0
        for c in range(COLS):
            assert torch.equal(d.pool.pool.d[(mrow, c)][base : base + R], want), (src, L, c)


def test_inproc_store_steps_unbinds_on_error(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api
    from pf_two_node import p7_inproc as PI

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv(
        "PONE_STORE_CARRY_SRC", "ring"
    )  # (the ring path through _Win.carry; snapshot: test_inproc_store_steps_carry_source)
    base = "models.demos.deepseek_v41_flash_d_p.tests.bringup.contract"
    C = types.ModuleType("caches")
    C.payload_tensor = lambda md, p: _rep(fk, torch.zeros(1, 8), [1, 8])
    Rm = types.ModuleType("server_rules")
    Rm.server_payload = lambda ids, lo, hi, chunk, sp: (lo, hi)
    contract = types.ModuleType(base)
    contract.caches, contract.server_rules = C, Rm
    for k, v in ((base, contract), (base + ".caches", C), (base + ".server_rules", Rm)):
        monkeypatch.setitem(sys.modules, k, v)

    class Boom(_Runtime):
        def prefill_chunk(self, *a, **k):
            raise RuntimeError("boom")

    P = PI.PInProc.__new__(PI.PInProc)
    P.ttnn, P.md, P.log, P.chunk, P.sp, P.n_layers = fk, fk.md, print, 1024, ROWS, 21
    P.runtime, P.kv, P.ids_ctx = Boom(fk, 1024), None, None
    P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: end)
    st = PS.PagedPStore(_dmodel(fk, 2, True), chunk_sizes=(1024,))
    with pytest.raises(RuntimeError, match="boom"):
        P.prefill_store(1, list(range(3000)), 2048, st, user=0)
    assert store_api.active() is None and st.binding is None


# ==================================================================================================== pone D7: the trace guard
def test_trace_guard_flags_buffers_left_alive(monkeypatch):
    """TraceGuard reads the tracker's C++ query directly (rel7's trace_alloc_diag patches the Python verifier and filters P out):
    a buffer a chunk allocated and left alive is reported with its op; one it freed, or one that existed before, is not
    """
    live = {7: {101: "Slice (rel7 prefix cache)"}}  # trace 7: rel7's own buffer, alive before the chunk
    trace = types.ModuleType("ttnn._ttnn.operations.trace")
    trace.get_unsafe_tracked_ids = lambda md, tid: dict(live.get(tid, {}))
    trace.trace_allocation_tracking_enabled = lambda: True
    for name in ("ttnn", "ttnn._ttnn", "ttnn._ttnn.operations"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "ttnn._ttnn.operations.trace", trace)
    from models.demos.blackhole.deepseek_v41_flash.tt.p_store import TraceGuard

    g = TraceGuard(object(), [7], strict=False)
    g.begin()
    live[7][202] = "AllocateTensor (P: freed in the chunk)"
    del live[7][202]
    assert g.check("chunk [0, 5120)") == [] and not g.leaks
    g.begin()
    live[7][303] = "Slice (P: DeviceScalars memo)"
    found = g.check("chunk [5120, 10240)")
    assert found == [("chunk [5120, 10240)", 7, {303: "Slice (P: DeviceScalars memo)"})] and g.checks == 2
    strict = TraceGuard(object(), [7], strict=True)
    strict.begin()
    live[7][404] = "HighBwAllGather (P: history gather)"
    with pytest.raises(RuntimeError, match="1 tracked buffer"):
        strict.check("chunk [10240, 12800)")
    trace.trace_allocation_tracking_enabled = lambda: False
    with pytest.raises(AssertionError, match="TT_METAL_TRACE_ALLOC_TRACKING"):
        TraceGuard(object(), [7])


def test_inproc_store_guard_and_warm(fk, monkeypatch):
    """DS41_P_TRACE_GUARD=1: the driver checks the store's guard around every chunk; warm_store runs one junk request on a free
    user and releases its pages"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from pf_two_node import p7_inproc as PI

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv(
        "PONE_STORE_CARRY_SRC", "ring"
    )  # (the ring path through _Win.carry; snapshot: test_inproc_store_steps_carry_source)
    monkeypatch.setenv("DS41_DECODER_SKIP", "decode")
    monkeypatch.setenv("DS41_P_TRACE_GUARD", "1")
    fk.synchronize_device = lambda md: None
    C = types.ModuleType("caches")
    C.payload_tensor = lambda md, p: _rep(fk, torch.zeros(1, 8), [1, 8])
    Rm = types.ModuleType("server_rules")
    Rm.server_payload = lambda ids, lo, hi, chunk, sp: (lo, hi)
    base = "models.demos.deepseek_v41_flash_d_p.tests.bringup.contract"
    contract = types.ModuleType(base)
    contract.caches, contract.server_rules = C, Rm
    for k, v in ((base, contract), (base + ".caches", C), (base + ".server_rules", Rm)):
        monkeypatch.setitem(sys.modules, k, v)
    S = 1024
    P = PI.PInProc.__new__(PI.PInProc)
    P.ttnn, P.md, P.log, P.chunk, P.sp, P.n_layers = fk, fk.md, print, S, ROWS, 21
    P.runtime, P.kv, P.ids_ctx = _Runtime(fk, S), None, object()
    P.model = types.SimpleNamespace(skip_mode="decode", last_start=lambda end, *a: max(0, (end - 1) // 32 * 32))
    d = _dmodel(fk, 2, True)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    calls = []
    st.trace_guard = types.SimpleNamespace(begin=lambda: calls.append("b"), check=lambda label: calls.append(label))
    P.prefill_store(1, list(range(2 * S + 1)), 2 * S, st, user=3)
    assert calls == ["b", "rid 1 chunk [0, 1024)", "b", "rid 1 chunk [1024, 2048)"]
    tm = P.warm_store(st, user=4, n_chunks=1)
    assert tm["chunks"] == 2 and 4 not in d.pool.allocs[2].pages  # (released)


# ==================================================================================================== the LUT latent kernel
def test_fp8_lut15_is_rel7_conversion_on_all_patterns():
    """row_scatter_lut.cpp's e4m3(b) = lut[b & 0x7FFF] | ((b >> 8) & 0x80) equals rel7's conversion (zc_emit's copy of
    row_scatter.cpp's bf16_to_e4m3) on every one of the 65,536 bf16 patterns"""
    import numpy as np

    from models.demos.blackhole.deepseek_v41_flash.tt.p_store import fp8_lut15
    from pf_two_node.zc_emit import bf16_to_e4m3_np

    lut = fp8_lut15().numpy().astype(np.uint32)
    b = np.arange(65536, dtype=np.uint32)
    got = (lut[b & 0x7FFF] | ((b >> 8) & 0x80)).astype(np.uint8)
    assert lut.shape == (32768,) and np.array_equal(got, bf16_to_e4m3_np(b))


def test_lut_kernel_word_packing_matches_rel7_bytes():
    """row_to_fp8_lut's word loop (in place: word i <- 4 values from words 2i, 2i + 1) emulated on rows of random bf16 patterns
    gives zc_emit.bf16_to_fp8_bytes of the row (the pool bytes rel7's converting scatter writes)"""
    import numpy as np

    from models.demos.blackhole.deepseek_v41_flash.tt.p_store import fp8_lut15
    from pf_two_node.zc_emit import bf16_to_fp8_bytes

    lut = fp8_lut15().numpy().astype(np.uint32)
    rng = np.random.default_rng(5)
    rows = rng.integers(0, 65536, size=(64, 512), dtype=np.uint32).astype(np.uint16)
    for row in rows:
        w = row.view(np.uint32).copy()  # 256 words, little endian (bf16 j in the low half of word j // 2 when j even)
        e = lambda h: int(lut[h & 0x7FFF]) | ((int(h) >> 8) & 0x80)  # noqa: E731
        for i in range(128):
            a, bb = int(w[2 * i]), int(w[2 * i + 1])
            w[i] = e(a & 0xFFFF) | (e(a >> 16) << 8) | (e(bb & 0xFFFF) << 16) | (e(bb >> 16) << 24)
        got = w[:128].view(np.uint8)
        assert np.array_equal(got, bf16_to_fp8_bytes(row)), "packing differs"


# ==================================================================================================== ST-2 views (tt/p_views.py)
@pytest.mark.parametrize("U", [1, 2, 4])
def test_view_rows_match_rel7_phys_rows(fk, U):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    users = list(range(ROWS * U))
    tokens = {b: 4000 + 733 * b for b in users}
    need = max(sum(-(-tokens[b] // 128) for b in users if b // U == r) for r in range(ROWS))
    pool = _pool(U, num_pages=need + 8)
    _fragment(pool, users, tokens, seed=U)
    for b in users:
        pages = PS.user_page_row(pool, b)
        for L in (2, 8, 14, 20):
            n = tokens[b] // PS.SRC_RATIO[L]
            ids = PV.view_rows(pages, L, n, n + 100)
            assert torch.equal(ids[:n], pool.phys_rows(b, L, torch.arange(n))) and bool((ids[n:] == PS.SKIP).all())


@pytest.mark.parametrize("cols", [8, 4])
def test_key_natural_ids_invert_rel7_column_layout(cols):
    """the gathered column-sharded slab (column c's local slots at rows c nl ..) put in natural order = the keys"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    nb, nl = 32 * cols * 3, 32 * 3
    keys = torch.randn(nb, 16)
    slab = keys.reshape(nl, cols, 16).permute(
        1, 0, 2
    )  # [cols, nl, 16]: DSV41DecodeIndexer.load_keys' layout of one user
    gathered = slab.reshape(cols * nl, 16)
    ids = PV.key_natural_ids(nb, nl, cols).reshape(-1).long()
    assert torch.equal(gathered[ids], keys)


def _fake_views(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    def gather_raw(pool, ids, out, n, c0=0, base_row=0, n_cores=64, g=8, n_max=None, row_b=512):
        _need(pool, ids, out)
        assert c0 % 16 == 0
        if int(row_b) == 1088:  # (bfloat8_b tile pages: out page c0 + i = pool page ids[c0 + i] + base_row)
            for k in out.d:
                idv = ids.d[k].reshape(-1)[c0 : c0 + n].long()
                m = idv != -1
                if not bool(m.any()):
                    continue
                op, pp = _pages(out.d[k]), _pages(pool.d[k])
                pg = torch.arange(c0, c0 + n)[m]
                op[pg] = pp[idv[m] + base_row]
                out.d[k].copy_(_unpages(op, out.d[k].shape))
            fk.calls.append(("gather_raw_tiles", n, c0))
            return
        for k in out.d:
            idv = ids.d[k].reshape(-1)[c0 : c0 + n].long()
            m = idv != -1
            O, P = out.d[k].reshape(-1, out.d[k].shape[-1]), pool.d[k].reshape(-1, pool.d[k].shape[-1])
            rows = torch.arange(c0, c0 + n)[m]
            O[rows] = P[idv[m] + base_row]
        fk.calls.append(("gather_raw", n, c0))

    monkeypatch.setattr(PV, "gather_raw", gather_raw)

    def all_gather(
        t, dim, axis
    ):  # over the mesh columns (axis 1): every column chip gets the row's column blocks in order
        _need(t)
        assert axis == 1
        d = {}
        for r, c in t.d:
            d[(r, c)] = torch.cat([t.d[(r, cc)] for cc in range(COLS)], dim=dim)
        shape = list(t.shape)
        shape[dim] *= COLS
        return fk._dev(shape, d, t.dtype, t.layout)

    return all_gather


@pytest.mark.parametrize("cs", [True, False])
def test_views_return_what_the_store_wrote(fk, monkeypatch, cs):
    """after the store's writes of a 3-chunk prompt: KVView rows [0, n) == the chunk rows of every source (natural order, the
    user's mesh row), KeyView == the keys in natural order (head range: from k_head; past it: k_cache gathered over the
    columns and de-interleaved); no temporary left"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    all_gather = _fake_views(fk, monkeypatch)
    U, b, S = 2, 5, 1024
    d = _dmodel(fk, U, cs, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kv = PV.KVView(st, max_rows={1: 8192, 2: 4096}, step=1024)
    kview = PV.KeyView(st, all_gather, max_entries=8192, step=256 * 4)
    n_tok = 3 * S
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    nat_lat, nat_key = {}, {}
    for lo in range(0, n_tok, S):
        st.chunk(lo, lo + S, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            la, ke = _lat_rows(L, lo, lo + S, S, r), _key_rows(L, lo, lo + S, S, r)
            nat_lat.setdefault(L, []).append(la)
            nat_key.setdefault(L, []).append(ke)
            store_api.publish(("latents", L), _rep(fk, la, [1, 1, S // r, 512]), lo, lo + S)
            store_api.publish(("keys", L), _rep(fk, ke, [1, 1, S // r, 128]), lo, lo + S)
    alive = set(fk.live)
    mrow, u = b // U, b % U
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        E = n_tok // r
        out, nb = kv.build(L, E)
        assert nb >= E
        want = torch.cat(nat_lat[L])[:E]
        for c in range(COLS):
            assert torch.equal(out.d[(mrow, c)].reshape(-1, 8)[:E], want), (L, c)
        keys_all = torch.cat(nat_key[L])[:E]
        for n in (E, min(E, 200)):  # (past the head range and inside it)
            kt = kview.build(L, n)
            for c in range(COLS):
                assert torch.equal(kt.d[(mrow, c)].reshape(-1, 128)[:n], keys_all[:n]), (L, n, c)
            fk.deallocate(kt)
    assert set(fk.live) == alive  # (views: persistent outputs only, temporaries freed)
    st.finish()
    kv.free()
    kview.free()


# ==================================================================================================== the carry hand-off from P's snapshot (D7)
class _Slab:
    def __init__(self, tensor, slot, row, layers):
        self.tensor, self.slot, self.row, self.layers = tensor, slot, row, layers

    @property
    def batch(self):
        return self.slot * self.layers + self.row

    @property
    def rows(self):
        return int(self.tensor.shape[-2])


def _stub_p_window(fk, monkeypatch):
    """P's tt.attention (WINDOW, snapshot_cap at KV block 64) and tt.page_copy (dst pages [d0, d0 + n) <- src pages [s0, ..), every
    chip) as the CPU fakes: snapshot_carry imports nothing else."""
    import models.demos.deepseek_v41_flash_d_p.tt as ptt

    att = types.ModuleType("models.demos.deepseek_v41_flash_d_p.tt.attention")
    att.WINDOW = 128
    att.snapshot_cap = lambda end, block=None: int(end) // 64 * 64 if end > 0 else 0
    att.RING = 192
    cores = types.ModuleType("models.demos.deepseek_v41_flash_d_p.tt.cores")
    cores.max_grid = lambda dev=None: None
    cores.sub_cores = lambda dev=None: None
    cores.to_rm = lambda x, memory_config=None: fk.to_layout(x, "rm")
    fk.bringup = types.SimpleNamespace(
        embedding=lambda ids, tab, layout=None, dtype=None, memory_config=None, max_grid=None: fk.embedding(
            ids, tab, layout
        )
    )
    pc = types.ModuleType("models.demos.deepseek_v41_flash_d_p.tt.page_copy")
    copies = []

    def page_copy(src, dst, s0, d0, n, nb=1, ss=0, ds=0, sp_stride=0):
        _need(src, dst)
        assert nb == 1 and not sp_stride
        copies.append((s0, d0, n))
        for k in dst.d:  # (pages = rows of the [.., rows, width] tensors, flattened)
            D, S_ = dst.d[k].reshape(-1, dst.d[k].shape[-1]), src.d[k].reshape(-1, src.d[k].shape[-1])
            assert d0 + n <= D.shape[0] and s0 + n <= S_.shape[0], (d0, n, D.shape, s0, S_.shape)
            D[d0 : d0 + n] = S_[s0 : s0 + n]

    pc.page_copy = page_copy
    for name, mod in (("attention", att), ("page_copy", pc), ("cores", cores)):
        monkeypatch.setitem(sys.modules, f"models.demos.deepseek_v41_flash_d_p.tt.{name}", mod)
        monkeypatch.setattr(ptt, name, mod, raising=False)
    return copies


@pytest.mark.parametrize("end", [64, 128, 4160, 12800, 12864])
@pytest.mark.parametrize("R", [128, 288])
def test_snapshot_carry_to_ring(fk, monkeypatch, end, R):
    """store_api.snapshot_carry (P's served snapshot -> the store's persistent carry buffer, one page copy) + put_carry(order=snapshot)
    leave the same ring as put_carry of the natural-order rows; no tensor is allocated on the way; the guards refuse a stale or
    truncated snapshot."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    copies = _stub_p_window(fk, monkeypatch)
    U, b, L = 2, 5, 7
    d = _dmodel(fk, U, True, R=R)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    nat = torch.randn(128, 8)  # natural order: row i = position end - 128 + i
    nat[: max(0, 128 - end)] = 0.0  # (positions < 0: the snapshot's rows are zero there)
    snap_rows = torch.zeros(128, 8)
    for i, p in enumerate(range(end - 128, end)):
        snap_rows[p % 128] = nat[i]
    layers, slot, row = 4, 2, 3  # (the engine's [slots x layers, 1, 128, 512] snapshot tensor, this cache's batch 11)
    big = {k: torch.full(((slot + 1) * layers * 128, 8), SENT) for k in fk._keys()}
    for k in big:
        big[k][(slot * layers + row) * 128 : (slot * layers + row + 1) * 128] = snap_rows
    snap = _Slab(fk._dev([(slot + 1) * layers, 1, 128, 512], big, "bf16", "rm"), slot, row, layers)
    wc = types.SimpleNamespace(snap=snap, snap_cap=end, snap_missing=None)
    st.bind(b, None, 0, end)
    live0 = set(fk.live)
    out = store_api.snapshot_carry(wc, end, st.carry_buf)
    assert out is st.carry_buf and copies[-1] == ((slot * layers + row) * 128, 0, 128)
    st.put_carry(L, out, end, order="snapshot")
    assert set(fk.live) == live0  # (nothing allocated, nothing freed: the hand-off is trace-safe)
    st.finish()
    mrow, u = b // U, b % U
    base = d.pool.ring_base(L) + u * R
    want = torch.zeros(R, 8)
    for i, p in enumerate(range(end - 128, end)):
        if p >= 0:
            want[p % R] = nat[i]
    for c in range(COLS):
        assert torch.equal(d.pool.pool.d[(mrow, c)][base : base + R], want)
    # the guards: a snapshot of another cap, a truncated one, a cache without one
    st.bind(b, None, 0, end)
    for bad in (dict(snap_cap=end - 64), dict(snap_missing=(0, 64))):
        w = types.SimpleNamespace(**dict(dict(snap=snap, snap_cap=end, snap_missing=None), **bad))
        with pytest.raises(ValueError):
            store_api.snapshot_carry(w, end, st.carry_buf)
    with pytest.raises(ValueError):
        store_api.snapshot_carry(types.SimpleNamespace(snap=None), end, st.carry_buf)
    store_api.snapshot_carry(
        types.SimpleNamespace(snap=snap, snap_cap=None, snap_missing=None), 0, st.carry_buf, warm=True
    )
    st.finish()


def test_carry_source_env(monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt import store_api
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    monkeypatch.delenv("PONE_STORE_CARRY_SRC", raising=False)
    monkeypatch.setenv("DS41_STORE", "slab")
    settings.refresh()
    assert store_api.carry_source() == "ring"  # (no store: as before)
    monkeypatch.setenv("DS41_STORE", "paged")
    settings.refresh()
    assert (
        store_api.carry_source() == "auto"
    )  # (the store active: snapshot where it serves n, else the exact select; F-W1)
    monkeypatch.setenv("PONE_STORE_CARRY_SRC", "ring")
    assert store_api.carry_source() == "ring"  # (ring stays selectable)
    monkeypatch.setenv("PONE_STORE_CARRY_SRC", "snapshot")
    assert store_api.carry_source() == "snapshot"
    monkeypatch.delenv("DS41_STORE", raising=False)
    settings.refresh()


# ==================================================================================================== the key view cache (F-S10, PONE_KEYVIEW=cache)
@pytest.mark.parametrize("S", [1024, 2048])
def test_key_cache_append_and_load(fk, monkeypatch, S):
    """KeyCache: every key write appends the chunk's tiles to the owner's persistent natural-order view (all mesh rows); load()
    rebuilds the same view from rel7's column-sharded slab of the user in one max-shape pass (the user's mesh row); neither
    allocates anything that stays (only the cache's persistent buffers / id tables exist), every program shape is fixed.
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    all_gather = _fake_views(fk, monkeypatch)
    U, b = 2, 5
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kc = PV.KeyCache(st, all_gather)
    kc.warm()
    st.attach_key_cache(kc)
    persistent = set(fk.live)
    n_tok = 3 * S + 640  # (a partial last chunk)
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    caller, want = [], {}
    for lo in range(0, n_tok, S):
        hi = min(lo + S, n_tok)
        st.chunk(lo, hi, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            ke = _key_rows(L, lo, hi, S, r)
            want.setdefault(L, []).append(ke[: hi // r - lo // r])
            k = _rep(fk, ke, [1, 1, S // r, 128])
            caller.append(k)
            store_api.publish(("keys", L), k, lo, hi)
    assert set(fk.live) - persistent - {t.buf.uid for t in caller} == set()  # (appends: nothing new stays)
    mrow, u = b // U, b % U
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        E = n_tok // r
        w = torch.cat(want[L])
        assert w.shape[0] == E
        v = kc.view(L)
        for key in v.d:  # (the appends are replicated: every chip's view)
            assert torch.equal(v.d[key].reshape(-1, 128)[:E], w), (L, key)
        for key in v.d:  # (wipe, then rebuild from the slab: exact on the user's mesh row)
            v.d[key].fill_(SENT)
        live = set(fk.live)
        kc.load(L)
        assert set(fk.live) == live
        for c in range(COLS):
            assert torch.equal(v.d[(mrow, c)].reshape(-1, 128)[:E], w), (L, c)
    st.finish()
    with pytest.raises(AssertionError):  # (an append past the view's end)
        kc.append(
            2, fk._dev([1, 1, S // 2, 128], {k: torch.zeros(S // 2, 128) for k in fk._keys()}, "bfp8", "tile"), kc.E[2]
        )
    kc.free()


# ==================================================================================================== the store's scalar-table words (ST-T interface)
@pytest.mark.parametrize("cs", [True, False])
def test_scalar_words_match_the_writes(fk, monkeypatch, cs):
    """scalar_words(lo, hi, S): the KVView / key entries, the KC-1 key bases the static-id writes use (SKIP_U32 exactly where a
    chunk needs exact ids), the KeyCache append bases, the user / row; 32 words, unsigned"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEY_IDS", "static")
    U, b, S = 2, 5, 1024
    d = _dmodel(fk, U, cs, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    n_tok = 5 * S + 384
    st.bind(b, None, 0, n_tok)
    for lo in range(0, n_tok, S):
        hi = min(lo + S, n_tok)
        w = st.scalar_words(lo, hi, S)
        assert len(w) == 32 and all(0 <= x <= PS.SKIP_U32 for x in w)
        for i, L in enumerate(PS.SRC_ORDER):
            r = PS.SRC_RATIO[L]
            assert w[i] == hi // r and w[4 + i] == (hi // r if L in d.index_owner else 0)
            if L not in d.index_owner:
                continue
            tabs = st._key_ids(r, S, lo, hi)  # (what the chunk's key write uses)
            for j, name in enumerate(("cs", "nat")):
                if tabs[name] is None:
                    assert w[8 + 2 * i + j] == PS.SKIP_U32
                    continue
                ids_t, base = tabs[name]
                static = st._is_static(ids_t.d[(b // U, 0)].reshape(-1)[: int(ids_t.shape[-1])].long())
                assert w[8 + 2 * i + j] == (base if static else PS.SKIP_U32), (lo, L, name, w[8 + 2 * i + j], base)
        assert w[16] == (lo // 2) // 32 * 4 and w[17] == lo // 32 * 4
        assert (w[18], w[19]) == (b % U, b // U) and w[20:] == [0] * 12
    st.finish()


# ==================================================================================================== F-W1: the final carry at any n
class _FakeRing:
    """P's WindowRing bookkeeping + data: positions [n - 192, n) written chunk-style, blocks of 32 owned by ``owners[j]`` (a chip, or
    None = every chip holds it); position p at ring row p % 192 with value val(p) on its owner chip(s), junk elsewhere.
    """

    BLOCKS = 6

    def __init__(self, fk, n, owners, val):
        self.pos, self.vend, self.own = [None] * 6, [None] * 6, [None] * 6
        d = {k: torch.full((192, 8), -3.0) for k in fk._keys()}
        keys = fk._keys()
        top = (n + 31) // 32 * 32
        for q in range(max(0, top - 192), top, 32):
            j = (q // 32) % 6
            o = owners[(q // 32) % len(owners)]
            self.pos[j], self.vend[j], self.own[j] = q, min(q + 32, n), o
            for p in range(q, min(q + 32, n)):
                for i, k in enumerate(keys):
                    if o is None or o == i:
                        d[k][p % 192] = val(p)
        self.t = fk._dev([1, 1, 192, 512], d, "bf16", "rm")

    def holds(self, p0, p1):
        for p in range(p0, p1, 32):
            j = (p // 32) % 6
            if self.pos[j] != p or self.vend[j] < min(p + 32, p1):
                return False
        return True


class _FakeWin:
    """a window cache with a ring (select_carry), a served snapshot at n // 64 x 64 (snapshot_carry) and the ring path's carry"""

    def __init__(self, fk, n, owners, val, L=0):
        self.fk, self.L = fk, L
        self.ring = _FakeRing(fk, n, owners, val)
        self.geo = types.SimpleNamespace(tp=COLS, sp=ROWS)
        self.tables = types.SimpleNamespace(zero_carry=_rep(fk, torch.zeros(128, 8), [1, 1, 128, 512]))
        self._tail = None
        cap = n // 64 * 64
        rows = torch.zeros(128, 8)
        for p in range(cap - 128, cap):
            if p >= 0:
                rows[p % 128] = val(p)
        self.snap = _Slab(_rep(fk, rows, [1, 1, 128, 512]), 0, 0, 1)
        self.snap_cap, self.snap_missing = cap, None
        self.ring_calls = 0

    def _gather_all(self, t):
        """[1, 1, 192, 512] per chip -> [1, 1, 32 x 192, 512] on every chip, chip-linear (r x TP + c)"""
        _need(t)
        keys = self.fk._keys()
        cat = torch.cat([t.d[k].reshape(-1, 8) for k in keys], dim=0)
        return self.fk._dev([1, 1, len(keys) * 192, 512], {k: cat.clone() for k in keys}, t.dtype, t.layout)

    def carry(self, n):
        self.ring_calls += 1
        raise AssertionError("the ring path (per-cap programs) must not run under the store's default")


def _val(p):
    return float(p) + 0.25


@pytest.mark.parametrize("n", [1, 37, 100, 128, 129, 191, 4160, 4161, 4197, 5120 + 63, 12800, 12837])
@pytest.mark.parametrize("owners", [[None], [3, 17, None, 30, 0, 9], [31, 5]])
def test_final_carry_exact_at_any_n(fk, monkeypatch, n, owners):
    """F-W1 (audit_wire): the snapshot holds [cap - 128, cap), cap = n // 64 x 64, so it cannot serve n % 64 != 0 (confirmed: it
    refuses); the store's default (auto) takes the select path there, exact for every n and owner pattern; the rings == positions
    [n - 128, n) at slot p % R, the rest zero; nothing stays allocated."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    _stub_p_window(fk, monkeypatch)
    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.delenv("PONE_STORE_CARRY_SRC", raising=False)
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    settings.refresh()
    assert store_api.carry_source() == "auto"
    U, b, L, R = 2, 5, 7, 288
    d = _dmodel(fk, U, True, R=R)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    wc = _FakeWin(fk, n, owners, _val)
    st.bind(b, None, 0, max(n, 1))
    aligned = n % 64 == 0
    assert store_api.snapshot_serves(wc, n) == aligned
    if (
        not aligned
    ):  # (the finding: the snapshot source cannot serve this n; snapshot_carry refuses rather than leave a short ring)
        with pytest.raises(ValueError, match="snapshot holds cap"):
            store_api.snapshot_carry(wc, n, st.carry_buf)
    live0 = set(fk.live)
    rows, order, owned = store_api.final_carry(wc, n, st)
    assert order == ("snapshot" if aligned else "natural") and owned == (not aligned)
    st.put_carry(L, rows, n, order=order)
    if owned:
        fk.deallocate(rows)
    assert set(fk.live) == live0 and wc.ring_calls == 0
    st.finish()
    mrow, u = b // U, b % U
    base = d.pool.ring_base(L) + u * R
    want = torch.zeros(R, 8)
    for p in range(max(0, n - 128), n):
        want[p % R] = _val(p)
    for c in range(COLS):
        assert torch.equal(d.pool.pool.d[(mrow, c)][base : base + R], want), (n, owners, c)
    # the select path alone is exact at the aligned n too (both sources agree)
    if aligned:
        st.bind(b, None, 0, n)
        sel = store_api.select_carry(wc, n, st)
        nat = torch.zeros(128, 8)
        for i, p in enumerate(range(n - 128, n)):
            nat[i] = _val(p) if p >= 0 else 0.0
        got = sel.d[(mrow, 0)].reshape(-1, 8)
        assert torch.equal(got[max(0, 128 - n) :], nat[max(0, 128 - n) :])
        fk.deallocate(sel)
        st.finish()


def test_select_carry_refuses_rows_the_ring_lacks(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    _stub_p_window(fk, monkeypatch)
    d = _dmodel(fk, 2, True, R=288)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    wc = _FakeWin(fk, 4161, [None], _val)
    wc.ring.vend[(4128 // 32) % 6] = 4140  # (a block cut short: positions 4140..4159 missing)
    st.bind(5, None, 0, 4161)
    with pytest.raises(ValueError, match="does not hold"):
        store_api.select_carry(wc, 4161, st)
    live = set(fk.live)
    fk.deallocate(store_api.select_carry(wc, 0, st, warm=True))  # (warm: no ring check, junk rows, the same programs)
    assert set(fk.live) == live
    st.finish()


# ==================================================================================================== the replicated KV view cache (D1 (a))
@pytest.mark.parametrize("S", [1024, 2048])
def test_kv_cache_append_every_chip(fk, monkeypatch, S):
    """KVCache: every latent write appends the chunk's rows (rel7's fp8 conversion: the store's LUT kernel) to the source's view on
    EVERY chip at entry lo / r; view(L)[:hi / r] == the request's rows in natural order; nothing new stays allocated; the pool is
    written as before; kv_view() hands out the view; a rebuild (resume) is refused loudly until Phase B."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    U, b = 2, 5
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kvc = PV.KVCache(st)
    kvc.warm()
    st.attach_kv_cache(kvc)
    persistent = set(fk.live)
    n_tok = 3 * S + 640
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    caller, want = [], {}
    for lo in range(0, n_tok, S):
        hi = min(lo + S, n_tok)
        st.chunk(lo, hi, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            la = _lat_rows(L, lo, hi, S, r)
            want.setdefault(L, []).append(la[: hi // r - lo // r])
            t = _rep(fk, la, [1, 1, S // r, 512])
            caller.append(t)
            store_api.publish(("latents", L), t, lo, hi)
    assert set(fk.live) - persistent - {t.buf.uid for t in caller} == set()
    mrow, u = b // U, b % U
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        E = n_tok // r
        w = torch.cat(want[L])
        v = st.kv_view(L)
        assert v is kvc.view(L)
        for key in v.d:  # (every chip: replicated)
            assert torch.equal(v.d[key].reshape(-1, 8)[:E], w), (L, key)
        rows = d.pool.phys_rows(b, L, torch.arange(E))  # (the pool as before: the user's mesh row)
        for c in range(COLS):
            assert torch.equal(d.pool.pool.d[(mrow, c)][rows], w), (L, c)
    st.finish()
    kvc.free()  # (the rebuild at bind: test_kv_cache_rebuild_at_bind)


# ==================================================================================================== ST2-P3: the block-cyclic key cache
def _block_ref(e_count, S_g, sp, r):
    """P's served index-key layout written out as loops: chunk period b, SP row q owns positions [b S + q W, b S + (q + 1) W) at
    local rows [b W / r, (b + 1) W / r) in order -> {entry: (q, row)}"""
    W = S_g // sp
    out = {}
    for e in range(e_count):
        p = e * r
        b, off = divmod(p, S_g)
        q, inw = divmod(off, W)
        out[e] = (q, b * (W // r) + inw // r)
    return out


@pytest.mark.parametrize(
    "plan",
    [
        [(0, 5120), (5120, 10240), (10240, 13317)],  # (P's 5120 grid, a partial last chunk, n % 64 != 0)
        [
            (0, 5120),
            (5120, 8192),
            (8192, 9216),
            (9216, 11264),
            (11264, 12288),
            (12288, 12777),
        ],  # (5120 / 3072 / 1024 / 2048 mixed)
        [(0, 1024), (1024, 4096), (4096, 9216), (9216, 10240), (10240, 10275)],  # (small first, a tail of 35 tokens)
    ],
)
def test_block_key_cache_mixed_chunks(fk, monkeypatch, plan):
    """BlockKeyCache: a request split into chunks of mixed sizes (5120 / 3072 / 2048 / 1024, n % 64 != 0) leaves every key entry
    e < n / r at P's served-key place (SP row, local row) by position; nothing else of the cache changes; nothing stays allocated
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    S_g, U, b = 5120, 2, 5
    sizes = sorted(
        {hi - lo if hi - lo in (1024, 2048, 3072, 5120) else 5120 for lo, hi in plan} | {1024, 2048, 3072, 5120}
    )
    d = _dmodel(fk, U, True, max_ctx=16384, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=tuple(sizes))
    kb = PV.BlockKeyCache(st, S_g, 16384)
    for L in kb.buf:  # (a sentinel: rows the request does not own must stay)
        for k in kb.buf[L].d:
            kb.buf[L].d[k].fill_(SENT)
    st.attach_key_block(kb)
    n_tok = plan[-1][1]
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    persistent = set(fk.live)
    caller, keys = [], {}
    for lo, hi in plan:
        S = next(
            s for s in sizes if s >= hi - lo and lo % 1024 == 0
        )  # (the chunk's shape: the smallest size holding it)
        st.chunk(lo, hi, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            ke = _key_rows(L, lo, hi, S, r)
            for i in range(hi // r - lo // r):
                keys[(L, lo // r + i)] = ke[i]
            t = _rep(fk, ke, [1, 1, S // r, 128])
            caller.append(t)
            store_api.publish(("keys", L), t, lo, hi)
    assert set(fk.live) - persistent - {t.buf.uid for t in caller} == set()
    st.finish()
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        E = n_tok // r
        ref = _block_ref(E, S_g, ROWS, r)
        for q in range(ROWS):
            for c in (0, COLS - 1):
                got = kb.view(L).d[(q, c)].reshape(-1, 128)
                want = torch.full_like(got, SENT)
                for e, (qq, row) in ref.items():
                    if qq == q:
                        want[row] = keys[(L, e)]
                # (rows of a tile the last chunk only partly filled: zeros past n, as the chunk's tiles carry them)
                mask = want != SENT
                assert torch.equal(got[mask], want[mask]), (L, q, c)
                untouched = ~mask.any(dim=1)
                tail_tiles = set()
                for e, (qq, row) in ref.items():
                    if qq == q:
                        tail_tiles.add(row // 32)
                rows_in_touched = torch.tensor([i // 32 in tail_tiles for i in range(got.shape[0])])
                assert bool((got[untouched & ~rows_in_touched] == SENT).all()), (L, q, c)
    with pytest.raises(NotImplementedError, match="boundary-tile"):
        st.bind(b, None, 0, n_tok)
        kb.append(2, fk._dev([1, 1, 512, 128], {k: torch.zeros(512, 128) for k in fk._keys()}, "bfp8", "tile"), 16)
    st.finish()


def _fake_bcast_sp(fk):
    """the gather over the mesh rows (SP, dim 2): every chip gets the column's row blocks in mesh-row order"""

    def bcast(t):
        _need(t)
        d = {
            (r, c): torch.cat([t.d[(rr, c)].reshape(-1, t.d[(rr, c)].shape[-1]) for rr in range(ROWS)], dim=0)
            for r, c in t.d
        }
        shape = list(t.shape)
        shape[2] *= ROWS
        return fk._dev(shape, {k: v.reshape(*shape[:-1], v.shape[-1]) for k, v in d.items()}, t.dtype, t.layout)

    return bcast


@pytest.mark.parametrize("h", [1024, 3 * 1024, 7 * 1024 + 512])
def test_kv_cache_rebuild_at_bind(fk, monkeypatch, h):
    """A resume at h: KVCache.rebuild(L, h) rebuilds entries [0, h / r) of every source's view from the pool (the user's mesh row)
    and replicates them to every chip == what the appends of the cold request wrote; in pieces (PIECE shrunk to force several);
    nothing stays allocated; warm_rebuild builds the same programs without moving anything."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    _fake_views(fk, monkeypatch)
    U, b, S = 2, 5, 1024
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kvc = PV.KVCache(st)
    monkeypatch.setattr(PV.KVCache, "PIECE", 512)
    kvc.set_broadcast(_fake_bcast_sp(fk))
    kvc.warm()
    kvc.warm_rebuild()
    st.attach_kv_cache(kvc)
    n_tok = 8 * S
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    for lo in range(0, n_tok, S):
        st.chunk(lo, lo + S, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            t = _rep(fk, _lat_rows(L, lo, lo + S, S, r), [1, 1, S // r, 512])
            store_api.publish(("latents", L), t, lo, lo + S)
            fk.deallocate(t)
    st.finish()
    want = {L: kvc.view(L).d[(0, 0)].reshape(-1, 8).clone() for L in (2, 8, 14, 20)}
    for L in (2, 8, 14, 20):
        for k in kvc.view(L).d:
            kvc.view(L).d[k].fill_(SENT)
    live = set(fk.live)
    st.bind(b, None, h, n_tok)  # (the resume)
    for L in (2, 8, 14, 20):
        kvc.rebuild(L, h)
    assert set(fk.live) == live
    for L in (2, 8, 14, 20):
        E = h // PS.SRC_RATIO[L]
        for k in kvc.view(L).d:
            got = kvc.view(L).d[k].reshape(-1, 8)
            assert torch.equal(got[:E], want[L][:E]), (L, k)
            assert bool((got[E:] == SENT).all()), (L, k)  # (nothing past h written)
    st.finish()


def _fake_copy_runs(fk):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    def copy_runs(dsts, src, runs, n_cores=64, g=8, row_b=512, jmax=32, runs_t=None):
        _need(src, *dsts)
        if runs_t is not None:  # (lever 1's RUNS_DEV: the runs from the device table, the same on every chip)
            _need(runs_t)
            assert int(runs_t.shape[-1]) == PS.HDR + 4 * int(jmax)
            w = next(iter(runs_t.d.values())).reshape(-1).long()
            runs = [tuple(int(v) for v in w[PS.HDR + 4 * j : PS.HDR + 4 * j + 4]) for j in range(int(w[0]))]
        assert len(runs) <= jmax
        for key in src.d:
            S_ = src.d[key].reshape(-1, src.d[key].shape[-1])
            for k, s0, d0, n in runs:
                D = dsts[k].d[key].reshape(-1, dsts[k].d[key].shape[-1])
                assert d0 + n <= D.shape[0] and s0 + n <= S_.shape[0], (k, s0, d0, n)
                D[d0 : d0 + n] = S_[s0 : s0 + n]
        fk.calls.append(("copy_runs_dev" if runs_t is not None else "copy_runs", len(dsts), len(runs)))

    return copy_runs


def _trace_emu(fk, monkeypatch):
    """rebuild lever 1's traces on the fake: begin..end_trace_capture records every device call wrapped with ``rec`` (its args and its
    new output tensor, if any); execute_trace replays the recorded calls with THOSE args (a trace bakes them) and copies each new
    output into the captured one (a replay writes the same buffers). -> (state {traces, replays, cap}, rec)"""
    st = dict(cap=None, traces={}, replays=[])

    def begin(md, cq_id=0):
        assert st["cap"] is None, "nested capture"
        tid = len(st["traces"]) + 1
        st["traces"][tid], st["cap"] = [], tid
        return tid

    def end(md, tid, cq_id=0):
        assert st["cap"] == tid, (st["cap"], tid)
        st["cap"] = None

    def execute(md, tid, cq_id=0, blocking=False):
        assert st["cap"] is None, "replay inside a capture"
        st["replays"].append(tid)
        for fn, a, k, out in st["traces"][tid]:
            res = fn(*a, **k)
            if out is not None:
                for key in out.d:
                    out.d[key].copy_(res.d[key])
                bufs = {id(x.buf) for x in (*a, *k.values(), out) if isinstance(x, _T)}
                if id(res.buf) not in bufs:  # (a view of an input (reshape) shares its buffer: never freed here)
                    fk.deallocate(res)

    def release(md, tid):
        st["traces"].pop(tid)

    for nm, f in (
        ("begin_trace_capture", begin),
        ("end_trace_capture", end),
        ("execute_trace", execute),
        ("release_trace", release),
    ):
        monkeypatch.setattr(fk, nm, f, raising=False)

    def rec(fn):
        def call(*a, **k):
            out = fn(*a, **k)
            if (
                st["cap"] is not None
            ):  # (a NEW output tensor is the capture's; an op returning its out= argument is in place)
                fresh = isinstance(out, _T) and all(out is not x for x in (*a, *k.values()))
                st["traces"][st["cap"]].append((fn, a, k, out if fresh else None))
            return out

        return call

    return st, rec


@pytest.mark.parametrize("pieces", [None, "64,256", "128"])
@pytest.mark.parametrize("h", [1024, 3072, 6144 + 512])
def test_kv_cache_rebuild_all_equal_rebuild(fk, monkeypatch, h, pieces):
    """PONE_STORE_REBUILD_BATCH=1: KVCache.rebuild_all (the sources' entry runs packed into shared staging pieces: one gather + one mesh
    gather + one copy_runs a piece) leaves every view EXACTLY as rebuild a source does (entries < h / r; nothing past them written);
    pieces split runs across pieces and cap the runs a piece; nothing stays allocated; through the store's bind at h"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    if pieces is None:
        monkeypatch.delenv("PONE_STORE_REBUILD_PIECES", raising=False)
    else:
        monkeypatch.setenv("PONE_STORE_REBUILD_PIECES", pieces)
    _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_runs", _fake_copy_runs(fk))
    U, b, S = 2, 5, 1024
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kvc = PV.KVCache(st)
    monkeypatch.setattr(PV.KVCache, "PIECE", 512)
    kvc.set_broadcast(_fake_bcast_sp(fk))
    kvc.warm()
    kvc.warm_rebuild()
    kvc.warm_rebuild_all()
    st.attach_kv_cache(kvc)
    n_tok = 8 * S
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    for lo in range(0, n_tok, S):
        st.chunk(lo, lo + S, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            t = _rep(fk, _lat_rows(L, lo, lo + S, S, r), [1, 1, S // r, 512])
            store_api.publish(("latents", L), t, lo, lo + S)
            fk.deallocate(t)
    st.finish()
    want = {L: kvc.view(L).d[(0, 0)].reshape(-1, 8).clone() for L in (2, 8, 14, 20)}
    for L in (2, 8, 14, 20):
        for k in kvc.view(L).d:
            kvc.view(L).d[k].fill_(SENT)
    live = set(fk.live)
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    fk.calls.clear()
    st.bind(b, None, h, n_tok)  # (the resume: rebuild_views -> rebuild_all)
    assert set(fk.live) == live
    total = sum(h // PS.SRC_RATIO[L] for L in (2, 8, 14, 20))
    sizes = PV.rebuild_pieces(512)
    np_ = sum(1 for c in fk.calls if c[0] == "copy_runs")
    assert np_ >= -(-total // sizes[-1]) and not [c for c in fk.calls if c[0] == "row_copy_raw"], fk.calls
    stats = st.finish()
    assert stats["rebuild_kv_pieces"] == np_ and stats["host_ms_rebuild_kv"] >= 0
    for L in (2, 8, 14, 20):
        E = h // PS.SRC_RATIO[L]
        for k in kvc.view(L).d:
            got = kvc.view(L).d[k].reshape(-1, 8)
            assert torch.equal(got[:E], want[L][:E]), (L, k)
            assert bool((got[E:] == SENT).all()), (L, k)


@pytest.mark.parametrize("h", [1024, 3072, 6144 + 512])
def test_block_key_cache_rebuild_at_bind(fk, monkeypatch, h):
    """A resume at h: BlockKeyCache.rebuild(L, h) rebuilds entries [0, h / r) of every owner's block cache from rel7's column-sharded
    key slab (the user's mesh row), gathered over the columns, broadcast over the rows, each SP row's entries at P's places == what
    the cold request's appends wrote, on every chip; nothing stays allocated"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    all_gather = _fake_views(fk, monkeypatch)
    U, b, S, S_g = 2, 5, 1024, 1024
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kb = PV.BlockKeyCache(st, S_g, 8192)
    kb.set_gathers(lambda t: all_gather(t, 2, 1), _fake_bcast_sp(fk))
    kb.warm()
    kb.warm_rebuild()
    st.attach_key_block(kb)
    n_tok = 8 * S
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    for lo in range(0, n_tok, S):
        st.chunk(lo, lo + S, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            t = _rep(fk, _key_rows(L, lo, lo + S, S, r), [1, 1, S // r, 128])
            store_api.publish(("keys", L), t, lo, lo + S)
            fk.deallocate(t)
    st.finish()
    want = {L: {k: v.clone() for k, v in kb.view(L).d.items()} for L in kb.buf}
    for L in kb.buf:
        for k in kb.view(L).d:
            kb.view(L).d[k].fill_(SENT)
    live = set(fk.live)
    st.bind(b, None, h, n_tok)
    for L in kb.buf:
        kb.rebuild(L, h)
    assert set(fk.live) == live
    for L in kb.buf:
        r = PS.SRC_RATIO[L]
        E = h // r
        q, row = PV.block_rows(torch.arange(E), S_g, ROWS, r)
        for k in kb.view(L).d:
            got, w = kb.view(L).d[k].reshape(-1, 128), want[L][k].reshape(-1, 128)
            rows = row[q == k[0]]
            assert torch.equal(got[rows], w[rows]), (L, k)
    st.finish()


@pytest.mark.parametrize("cap", [None, "1024"])
@pytest.mark.parametrize("pieces", [None, "512,1024"])
@pytest.mark.parametrize("h", [1024, 3072, 6144 + 512])
def test_block_key_cache_rebuild_all_equal_rebuild(fk, monkeypatch, h, pieces, cap):
    """PONE_STORE_REBUILD_BATCH=1: BlockKeyCache.rebuild_all (a ratio's owners together, pieces sized to what is left, groups capped by
    PONE_STORE_REBUILD_KEY_CAP) leaves every owner's rows of entries < h / r EXACTLY as rebuild an owner does (through the store's bind
    at h); one copy_multi a group piece; nothing stays allocated; warm_rebuild_all moves nothing"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    for k_, v_ in (("PONE_STORE_REBUILD_KEY_PIECES", pieces), ("PONE_STORE_REBUILD_KEY_CAP", cap)):
        if v_ is None:
            monkeypatch.delenv(k_, raising=False)
        else:
            monkeypatch.setenv(k_, v_)
    all_gather = _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    U, b, S, S_g = 2, 5, 1024, 1024
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kb = PV.BlockKeyCache(st, S_g, 8192)
    kb.set_gathers(lambda t: all_gather(t, 2, 1), _fake_bcast_sp(fk))
    kb.warm()
    kb.warm_rebuild()
    snap = {L: {k: v.clone() for k, v in kb.view(L).d.items()} for L in kb.buf}
    kb.warm_rebuild_all()
    assert all(torch.equal(kb.view(L).d[k], snap[L][k]) for L in kb.buf for k in snap[L])  # (warm: nothing moves)
    st.attach_key_block(kb)
    n_tok = 8 * S
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    for lo in range(0, n_tok, S):
        st.chunk(lo, lo + S, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            t = _rep(fk, _key_rows(L, lo, lo + S, S, r), [1, 1, S // r, 128])
            store_api.publish(("keys", L), t, lo, lo + S)
            fk.deallocate(t)
    st.finish()
    want = {L: {k: v.clone() for k, v in kb.view(L).d.items()} for L in kb.buf}
    for L in kb.buf:
        for k in kb.view(L).d:
            kb.view(L).d[k].fill_(SENT)
    live = set(fk.live)
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    fk.calls.clear()
    st.bind(
        b, None, h, n_tok
    )  # (the resume: rebuild_views -> rebuild_all of both view kinds; no KVCache attached here)
    assert set(fk.live) == live
    cm = [c for c in fk.calls if c[0] == "copy_multi"]
    stats = st.finish()
    assert stats["rebuild_key_pieces"] == len(cm) >= 1, (stats, cm)
    if cap is None:  # (the 3 ratio-2 owners share their pieces: K = 3 at least once)
        assert any(c[1] == 3 for c in cm), cm
    else:
        assert all(c[1] == 1 for c in cm), cm
    for L in kb.buf:
        r = PS.SRC_RATIO[L]
        E = h // r
        q, row = PV.block_rows(torch.arange(E), S_g, ROWS, r)
        for k in kb.view(L).d:
            got, w = kb.view(L).d[k].reshape(-1, 128), want[L][k].reshape(-1, 128)
            rows = row[q == k[0]]
            assert torch.equal(got[rows], w[rows]), (L, k)


@pytest.mark.parametrize("h", [3072, 6144 + 512])
def test_rebuild_sel_precomputed(fk, monkeypatch, h):
    """step 0 (coordinator 12-04, PONE_STORE_REBUILD_SEL=1): warm_rebuild_all precomputes rebuild_all's sel table for every shape and mesh
    row (persistent); a rebuild then computes and uploads none (one h2d less a piece, no _sel_multi) and leaves the block caches EXACTLY
    as without it; free releases them"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_KEY_PIECES", "512,1024")
    all_gather = _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    U, b, S = 2, 5, 1024
    got = {}
    for on in ("0", "1"):
        monkeypatch.setenv("PONE_STORE_REBUILD_SEL", on)
        d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
        st = PS.PagedPStore(d, chunk_sizes=(S,))
        kb = PV.BlockKeyCache(st, S, 8192)
        kb.set_gathers(lambda t: all_gather(t, 2, 1), _fake_bcast_sp(fk))
        kb.warm()
        kb.warm_rebuild_all()
        shapes = {k[:3] for k in kb._sel}
        assert (len(kb._sel) == len(shapes) * ROWS and shapes) if on == "1" else not kb._sel, sorted(kb._sel)
        st.attach_key_block(kb)
        store_api.install(st)
        st.bind(b, None, 0, 8 * S)
        for lo in range(0, 8 * S, S):
            st.chunk(lo, lo + S, S)
            for L in (2, 8, 14, 20):
                r = PS.SRC_RATIO[L]
                t = _rep(fk, _key_rows(L, lo, lo + S, S, r), [1, 1, S // r, 128])
                store_api.publish(("keys", L), t, lo, lo + S)
                fk.deallocate(t)
        st.finish()
        for L in kb.buf:
            for k in kb.view(L).d:
                kb.view(L).d[k].fill_(SENT)
        calls = []
        monkeypatch.setattr(kb, "_sel_multi", lambda *a, _f=kb._sel_multi: calls.append(a) or _f(*a))
        ups = []
        monkeypatch.setattr(st, "_upload", lambda ids, dims, _o=st._upload: ups.append(1) or _o(ids, dims))
        live = set(fk.live)
        st.bind(b, None, h, 8 * S)
        stats = st.finish()
        h2d = len(ups)
        assert set(fk.live) == live
        if on == "1":
            assert not calls, calls
        else:
            assert len(calls) == stats["rebuild_key_pieces"]
        got[on] = (
            {L: {k: v.clone() for k, v in kb.view(L).d.items()} for L in kb.buf},
            h2d,
            stats["rebuild_key_pieces"],
        )
        if on == "1":
            n = len(kb._sel)
            kb.free()
            assert not kb._sel and n
        store_api.install(None)
    (a, ha, pa), (bb, hb, pb) = got["0"], got["1"]
    assert pa == pb and hb == ha - pa, (ha, hb, pa)  # (one upload less a piece)
    for L in a:
        for k in a[L]:
            assert torch.equal(a[L][k], bb[L][k]), (L, k)


@pytest.mark.parametrize("capture", ["1", "0"])
@pytest.mark.parametrize("piece", [512, 2048])
@pytest.mark.parametrize("h,start", [(3072, 0), (6144 + 512, 0), (6144 + 512, 2048)])
def test_kv_rebuild_trace_equal_eager(fk, monkeypatch, h, start, capture, piece):
    """lever 1 (PONE_STORE_REBUILD_TRACE=1): KVCache.warm_rebuild_trace captures ONE piece (gather_raw -> mesh gather into a persistent
    output -> copy_runs with the device runs table); rebuild_all then replays it a piece (two h2d into the persistent tables + one
    replay; no eager device op, nothing allocated) and leaves every view EXACTLY as the eager rebuild_all (entries [start / r, h / r);
    nothing else written); free releases the trace"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_TRACE_PIECE", str(piece))
    monkeypatch.setenv(
        "PONE_STORE_REBUILD_CAPTURE", capture
    )  # (0: the same pieces eagerly on the tables, the mock's mode)
    _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_runs", _fake_copy_runs(fk))
    tst, rec = _trace_emu(fk, monkeypatch)
    monkeypatch.setattr(PV, "gather_raw", rec(PV.gather_raw))
    monkeypatch.setattr(PS, "copy_runs", rec(PS.copy_runs))
    bc = _fake_bcast_sp(fk)

    def bcast_out(t, out):
        gg = bc(t)
        for k in out.d:
            out.d[k].copy_(gg.d[k].reshape(out.d[k].shape))
        fk.deallocate(gg)
        return out

    U, b, S = 2, 5, 1024
    got = {}
    for on in ("0", "1"):
        monkeypatch.setenv("PONE_STORE_REBUILD_TRACE", on)
        d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
        st = PS.PagedPStore(d, chunk_sizes=(S,))
        kvc = PV.KVCache(st)
        kvc.set_broadcast(bc)
        kvc.set_broadcast_out(rec(bcast_out))
        kvc.warm()
        kvc.warm_rebuild_all()
        if on == "1":
            kvc.warm_rebuild_trace()
            assert kvc._tr["P"] == piece
            assert (len(tst["traces"][kvc._tr["tid"]]) == 3) if capture == "1" else ("tid" not in kvc._tr)
            assert kvc.trace_bytes_per_chip() > 0
        st.attach_kv_cache(kvc)
        store_api.install(st)
        st.bind(b, None, 0, 8 * S)
        for lo in range(0, 8 * S, S):
            st.chunk(lo, lo + S, S)
            for L in (2, 8, 14, 20):
                r = PS.SRC_RATIO[L]
                t = _rep(fk, _lat_rows(L, lo, lo + S, S, r), [1, 1, S // r, 512])
                store_api.publish(("latents", L), t, lo, lo + S)
                fk.deallocate(t)
        st.finish()
        for L in (2, 8, 14, 20):
            for k in kvc.view(L).d:
                kvc.view(L).d[k].fill_(SENT)
        live = set(fk.live)
        fk.calls.clear()
        n_rep = len(tst["replays"])
        st.bind(b, None, h, 8 * S)
        n = kvc.rebuild_all(h, start=start) if start else None  # (a kept prefix: rebuild_all from start directly)
        sf = st.finish()
        assert set(fk.live) == live
        pieces = sf["rebuild_kv_pieces"] if not start else n
        if on == "1":
            reps = len(tst["replays"]) - n_rep
            npc = sf["rebuild_kv_pieces"] + (n or 0)
            assert reps == (npc if capture == "1" else 0), (reps, sf)
            kinds = [c[0] for c in fk.calls]
            assert (
                kinds.count("h2d") == 2 * npc and "copy_runs" not in kinds
            ), kinds  # (only the pieces' tables + replays)
        got[on] = ({L: {k: v.clone() for k, v in kvc.view(L).d.items()} for L in (2, 8, 14, 20)}, pieces)
        if on == "1":
            tid = kvc._tr.get("tid")
            kvc.free()
            assert tid is None or tid not in tst["traces"]
        store_api.install(None)
    for L in (2, 8, 14, 20):
        for k in got["0"][0][L]:
            assert torch.equal(got["0"][0][L][k], got["1"][0][L][k]), (L, k)


def _into(fk, g):
    """a gather that returns a new tensor -> the same into a given output (P's CCL with out=)"""

    def go(t, out):
        gg = g(t)
        for k in out.d:
            out.d[k].copy_(gg.d[k].reshape(out.d[k].shape))
        fk.deallocate(gg)
        return out

    return go


@pytest.mark.parametrize("loc", ["0", "1"])
@pytest.mark.parametrize("capture", ["1", "0"])
@pytest.mark.parametrize("cap", [None, "2048"])
@pytest.mark.parametrize("h,start", [(3072, 0), (6144 + 512, 0), (6144 + 512, 2048)])
def test_block_key_rebuild_trace_equal_eager(fk, monkeypatch, h, start, capture, cap, loc):
    """lever 1 (PONE_STORE_REBUILD_TRACE=1): BlockKeyCache.warm_rebuild_trace captures ONE group piece per owner group (K gathers of
    the slab pages -> TP / SP gathers into persistent outputs -> bf16 typecast, untilize, embedding with the persistent sel table,
    bfp8 typecast (outputs kept) -> copy_multi with the persistent cid table); rebuild_all then uploads a group's sel once and replays a
    piece with its pids + cid (no eager piece, nothing allocated): every owner's rows of entries [start / r, h / r) EXACTLY as the eager
    rebuild_all; free releases the traces. loc=1 (lever 3, PONE_STORE_REBUILD_KEYS_LOCALSEL): the select + bfp8 typecast on each mesh
    row's K P entries BEFORE the SP gather (constant sel, a group's source base table once a bind instead of its sel): the same rows
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_KEY_PIECES", "1024,2048")
    monkeypatch.setenv("PONE_STORE_REBUILD_CAPTURE", capture)
    monkeypatch.setenv("PONE_STORE_REBUILD_KEYS_LOCALSEL", loc)
    if cap is None:
        monkeypatch.delenv("PONE_STORE_REBUILD_KEY_CAP", raising=False)
    else:
        monkeypatch.setenv("PONE_STORE_REBUILD_KEY_CAP", cap)
    all_gather = _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    tst, rec = _trace_emu(fk, monkeypatch)
    monkeypatch.setattr(PV, "gather_raw", rec(PV.gather_raw))
    monkeypatch.setattr(PS, "copy_multi", rec(PS.copy_multi))
    for nm in ("typecast", "to_layout", "reshape", "embedding"):
        monkeypatch.setattr(fk, nm, rec(getattr(fk, nm)))
    g_tp, g_sp = (lambda t: all_gather(t, 2, 1)), _fake_bcast_sp(fk)
    U, b, S = 2, 5, 1024
    got = {}
    for on in ("0", "1"):
        monkeypatch.setenv("PONE_STORE_REBUILD_TRACE", on)
        d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
        st = PS.PagedPStore(d, chunk_sizes=(S,))
        kb = PV.BlockKeyCache(st, S, 8192)
        kb.set_gathers(g_tp, g_sp)
        kb.set_gathers_out(rec(_into(fk, g_tp)), rec(_into(fk, g_sp)))
        kb.warm()
        kb.warm_rebuild_all()
        if on == "1":
            kb.warm_rebuild_trace()
            groups = sorted(kb._trs)
            assert groups == ([(2, 8, 14), (20,)] if cap is None else [(2, 8), (14,), (20,)]), groups
            nkeep = 6 if capture == "1" else 0
            assert all(len(tr["keep"]) == nkeep for tr in kb._trs.values()) and kb.trace_bytes_per_chip() > 0
            assert all(("sbase" in tr) == (loc == "1") and tr["loc"] == (loc == "1") for tr in kb._trs.values())
            for tr in kb._trs.values():  # (lever 3: the sel spans every SP row's block of the K P local entries)
                assert int(tr["sel"].shape[-1]) == tr["K"] * tr["P"] // (1 if loc == "1" else ROWS)
        st.attach_key_block(kb)
        store_api.install(st)
        st.bind(b, None, 0, 8 * S)
        for lo in range(0, 8 * S, S):
            st.chunk(lo, lo + S, S)
            for L in (2, 8, 14, 20):
                r = PS.SRC_RATIO[L]
                t = _rep(fk, _key_rows(L, lo, lo + S, S, r), [1, 1, S // r, 128])
                store_api.publish(("keys", L), t, lo, lo + S)
                fk.deallocate(t)
        st.finish()
        for L in kb.buf:
            for k in kb.view(L).d:
                kb.view(L).d[k].fill_(SENT)
        live = set(fk.live)
        n_rep = len(tst["replays"])
        if on == "1":  # (no eager group piece once traced)
            monkeypatch.setattr(
                kb, "_key_piece_multi", lambda *a, **k: (_ for _ in ()).throw(AssertionError("eager piece"))
            )
        fk.calls.clear()
        st.bind(b, None, h, 8 * S)
        n = kb.rebuild_all(h, start=start) if start else 0
        sf = st.finish()
        assert set(fk.live) == live
        if on == "1":
            reps = len(tst["replays"]) - n_rep
            npc = sf["rebuild_key_pieces"] + n
            assert reps == (npc if capture == "1" else 0), (reps, sf, n)
            # (a group's sel once a rebuild_all; twice here when start: bind + direct)
            nsel = len(kb._trs) * (2 if start else 1)
            assert sum(1 for c in fk.calls if c[0] == "h2d") == 2 * npc + nsel, fk.calls
        got[on] = {L: {k: v.clone() for k, v in kb.view(L).d.items()} for L in kb.buf}
        if on == "1":
            tids = [tr["tid"] for tr in kb._trs.values() if "tid" in tr]
            kb.free()
            assert not any(t in tst["traces"] for t in tids)
        store_api.install(None)
    for L in got["0"]:
        r = PS.SRC_RATIO[L]
        q, row = PV.block_rows(torch.arange(h // r), S, ROWS, r)
        for k in got["0"][L]:
            a, bb = got["0"][L][k].reshape(-1, 128), got["1"][L][k].reshape(-1, 128)
            rows = row[q == k[0]]
            assert torch.equal(a[rows], bb[rows]), (L, k)


@pytest.mark.parametrize("stats", ["0", "1"])
@pytest.mark.parametrize("loc", ["0", "1"])
@pytest.mark.parametrize("h", [3072, 6144 + 512])
def test_rebuild_trace_late_capture(fk, monkeypatch, h, loc, stats):
    """served boot (coordinator 12-04, g4e trackgate F-S10: no program may be built after a capture): warm_rebuild_trace(capture=False)
    allocates every persistent buffer and builds every program (eager warm) but captures nothing; a bind before the capture (a warm-up
    request) rebuilds EAGERLY on the same tables (exact, nothing left allocated); store.capture_rebuild_traces() (after rel7's last
    capture) then captures every piece: the KV capture allocates nothing, the key captures only their kept op outputs; idempotent;
    later binds replay (exact). loc=1: the same with lever 3. stats=1 (PONE_STORE_REBUILD_CALL_STATS, coordinator 12-04 ~07:40Z): each
    bind's stats count every timed call (a piece = its two host tables + two h2d + one replay or one eager run; a key group's sel /
    sbase once), the replayed / eager pieces, and the captures (here inside a bound cold request: rb_captures_in_bind); off: no rb_ key.
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_TRACE_PIECE", "2048")
    monkeypatch.setenv("PONE_STORE_REBUILD_KEY_PIECES", "1024,2048")
    monkeypatch.setenv("PONE_STORE_REBUILD_CAPTURE", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_KEYS_LOCALSEL", loc)
    monkeypatch.setenv("PONE_STORE_REBUILD_CALL_STATS", stats)
    all_gather = _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_runs", _fake_copy_runs(fk))
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    tst, rec = _trace_emu(fk, monkeypatch)
    # (route 4, coordinator 12-04: every capture's in-capture allocations still alive after it, by trace id, for the registry check)
    caps, _begin, _end = {}, fk.begin_trace_capture, fk.end_trace_capture

    def begin_rec(md, cq_id=0):
        tid = _begin(md, cq_id=cq_id)
        caps[tid] = set(fk.live)
        return tid

    def end_rec(md, tid, cq_id=0):
        _end(md, tid, cq_id=cq_id)
        caps[tid] = set(fk.live) - caps[tid]

    monkeypatch.setattr(fk, "begin_trace_capture", begin_rec, raising=False)
    monkeypatch.setattr(fk, "end_trace_capture", end_rec, raising=False)
    # (the device's bank ranges, as ttnn.reports.get_buffers gives them: every live buffer on 2 devices; and perf-trace's hook)
    import types as _types

    def get_buffers(md):
        return [
            _types.SimpleNamespace(device_id=d, address=u, max_size_per_bank=64 + u % 7, buffer_type="BufferType.DRAM")
            for u in sorted(fk.live)
            for d in (0, 1)
        ]

    monkeypatch.setattr(fk, "reports", _types.SimpleNamespace(get_buffers=get_buffers), raising=False)
    from models.demos.deepseek_v41_flash_d_p.tt import trace_overlap as TOV

    declared = {}
    monkeypatch.setattr(TOV, "declare_keeps", lambda key, keeps, why: declared.__setitem__(key, keeps), raising=False)

    def check_stats(sf, npc, groups, mode, captures_in_bind=0):
        rb = {k: v for k, v in sf.items() if k.startswith("rb_")}
        if stats == "0":
            assert not rb, rb
            return
        assert (
            rb["rb_n_h2d"] == 2 * npc + groups and rb["rb_n_host"] == rb["rb_n_h2d"]
        ), rb  # (2 tables a piece + a sel / sbase a group)
        assert rb["rb_n_plan"] == 1 + groups, rb  # (KV's plan + one a key group)
        # (finish() zeroes a key an earlier request set: absent and 0 are the same)
        if mode == "eager":
            assert rb["rb_pieces_eager"] == rb["rb_n_eager"] == npc and not rb.get("rb_n_exec", 0), rb
        else:
            assert rb["rb_pieces_replayed"] == rb["rb_n_exec"] == npc and not rb.get("rb_n_eager", 0), rb
            assert (
                rb["rb_captures_total"] == st.rb_captures_total > 0
            ), rb  # (the store's captures so far, reported at each bind)
        assert rb.get("rb_captures_in_bind", 0) == captures_in_bind, rb
        assert all(rb[k] >= 0 for k in rb if k.startswith("rb_ms_")), rb

    monkeypatch.setattr(PV, "gather_raw", rec(PV.gather_raw))
    monkeypatch.setattr(PS, "copy_runs", rec(PS.copy_runs))
    monkeypatch.setattr(PS, "copy_multi", rec(PS.copy_multi))
    for nm in ("typecast", "to_layout", "reshape", "embedding"):
        monkeypatch.setattr(fk, nm, rec(getattr(fk, nm)))
    g_tp, g_sp = (lambda t: all_gather(t, 2, 1)), _fake_bcast_sp(fk)
    U, b, S = 2, 5, 1024
    LS = (2, 8, 14, 20)

    def snap(kvc, kb):
        return (
            {L: {k: v.clone() for k, v in kvc.view(L).d.items()} for L in LS},
            {L: {k: v.clone() for k, v in kb.view(L).d.items()} for L in kb.buf},
        )

    def wipe(kvc, kb):
        for v in [kvc.view(L) for L in LS] + [kb.view(L) for L in kb.buf]:
            for k in v.d:
                v.d[k].fill_(SENT)

    got = {}
    for on in ("0", "1"):
        monkeypatch.setenv("PONE_STORE_REBUILD_TRACE", on)
        d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
        st = PS.PagedPStore(d, chunk_sizes=(S,))
        kvc = PV.KVCache(st)
        kvc.set_broadcast(g_sp)
        kvc.set_broadcast_out(rec(_into(fk, g_sp)))
        kvc.warm()
        kvc.warm_rebuild_all()
        kb = PV.BlockKeyCache(st, S, 8192)
        kb.set_gathers(g_tp, g_sp)
        kb.set_gathers_out(rec(_into(fk, g_tp)), rec(_into(fk, g_sp)))
        kb.warm()
        kb.warm_rebuild_all()
        if on == "1":
            kvc.warm_rebuild_trace(capture=False)
            kb.warm_rebuild_trace(capture=False)
            assert not tst["traces"] and "tid" not in kvc._tr and kb._trs
            assert all("tid" not in tr and not tr["keep"] for tr in kb._trs.values())
        st.attach_kv_cache(kvc)
        st.attach_key_block(kb)
        store_api.install(st)
        st.bind(b, None, 0, 8 * S)
        for lo in range(0, 8 * S, S):
            st.chunk(lo, lo + S, S)
            for L in LS:
                r = PS.SRC_RATIO[L]
                t = _rep(fk, _lat_rows(L, lo, lo + S, S, r), [1, 1, S // r, 512])
                store_api.publish(("latents", L), t, lo, lo + S)
                fk.deallocate(t)
                t = _rep(fk, _key_rows(L, lo, lo + S, S, r), [1, 1, S // r, 128])
                store_api.publish(("keys", L), t, lo, lo + S)
                fk.deallocate(t)
        st.finish()
        wipe(kvc, kb)
        live = set(fk.live)
        st.bind(b, None, h, 8 * S)  # (on: a warm-up bind BEFORE the capture: the pieces run eagerly)
        sf = st.finish()
        assert set(fk.live) == live
        npc = sf["rebuild_kv_pieces"] + sf["rebuild_key_pieces"]
        groups = len(kb._trs)
        if on == "1":
            assert sf.get("rebuild_eager_pieces", 0) == npc and not tst["replays"], (sf, tst["replays"])
            check_stats(sf, npc, groups, "eager")
        elif stats == "1":  # (TRACE off: the untraced rebuild_all of both views, no timed piece)
            assert sf["rb_rebuild_all_untraced_kv"] == sf["rb_rebuild_all_untraced_keys"] == 1, sf
        got[on] = snap(kvc, kb)
        if on == "0":
            continue
        # (rel7's warm-up and captures happen here; then the late capture; stats=1: inside a bound cold request, counted as in-bind)
        live0 = set(fk.live)
        if stats == "1":
            st.bind(b + 1, None, 0, 4 * S)
        n = st.capture_rebuild_traces()
        if stats == "1":
            sfc = st.finish()
            assert sfc["rb_captures_in_bind"] == n and sfc["rb_captures_total"] == st.rb_captures_total == n, sfc
            assert sfc["rb_n_capture"] == n, sfc
        assert n == 1 + len(kb._trs) and "tid" in kvc._tr and all("tid" in tr for tr in kb._trs.values())
        keep = {t.buf.uid for tr in kb._trs.values() for t in tr["keep"]}
        assert (
            set(fk.live) - live0 == keep and len(keep) > 0
        )  # (the KV capture allocates nothing; the keys only their kept outputs)
        assert st.capture_rebuild_traces() == 0  # (idempotent)
        # (route 4: the registry lists EXACTLY each rebuild capture's in-capture allocations alive after it; KV: none)
        reg = PV.rebuild_trace_kept()
        tids = [kvc._tr["tid"]] + [tr["tid"] for tr in kb._trs.values()]
        assert sorted(caps) == sorted(tids) and all(str(t) in reg for t in tids), (sorted(caps), sorted(reg))
        for t in tids:
            assert {e["addr"] for e in reg[str(t)]} == caps[t], (t, reg[str(t)], caps[t])
            # (the tracker's ids of exactly those buffers: sched's gate exempts by uid)
            assert {e["uid"] for e in reg[str(t)]} == {fk.live[u].buffer_unique_id() for u in caps[t]}, (t, reg[str(t)])
            assert all(e["label"].startswith("keys ") and e["layers"] for e in reg[str(t)]), reg[str(t)]
        assert reg[str(kvc._tr["tid"])] == [] and all(reg[str(tr["tid"])] for tr in kb._trs.values())
        for (
            t
        ) in tids:  # (per-device ranges [addr, addr + max_size_per_bank); the overlap checker got the same, deduped)
            for e in reg[str(t)]:
                assert e["bytes"] == 64 + e["addr"] % 7 and e["uid"] == 1_000_000 + e["addr"], e
                assert e["reader"] and e["ranges"] == [
                    dict(device=d, lo=e["addr"], hi=e["addr"] + 64 + e["addr"] % 7) for d in (0, 1)
                ], e
            want = sorted({("DRAM", r["lo"], r["hi"]) for e in reg[str(t)] for r in e["ranges"]})
            assert declared[str(t)] == want, (t, declared.get(str(t)), want)
        wipe(kvc, kb)
        r0 = len(tst["replays"])
        live = set(fk.live)
        st.bind(b, None, h, 8 * S)
        sf = st.finish()
        assert set(fk.live) == live
        assert not sf.get("rebuild_eager_pieces", 0) and len(tst["replays"]) - r0 == npc, (sf, len(tst["replays"]) - r0)
        check_stats(sf, npc, groups, "replay")
        got["1r"] = snap(kvc, kb)
        kb.free()
        kvc.free()
        assert not tst["traces"]
        assert not any(str(t) in PV.rebuild_trace_kept() for t in tids)  # (released traces leave the registry)
        store_api.install(None)
    for L in LS:
        for k in got["0"][0][L]:
            for arm in ("1", "1r"):
                assert torch.equal(got["0"][0][L][k], got[arm][0][L][k]), (arm, "kv", L, k)
    for L in got["0"][1]:
        r = PS.SRC_RATIO[L]
        q, row = PV.block_rows(torch.arange(h // r), S, ROWS, r)
        for k in got["0"][1][L]:
            rows = row[q == k[0]]
            for arm in ("1", "1r"):
                a, bb = got["0"][1][L][k].reshape(-1, 128), got[arm][1][L][k].reshape(-1, 128)
                assert torch.equal(a[rows], bb[rows]), (arm, "keys", L, k)


@pytest.mark.parametrize("h,start", [(3072, 0), (6144 + 512, 0), (6144 + 512, 2048), (8192, 6144)])
def test_rebuild_piece_plans_vectorized(fk, monkeypatch, h, start):
    """option 1 (coordinator 12-04): the traced rebuild's tables of every piece built at once == the per-piece builders: KV ids / runs ==
    the eager packing loop (pieces of P rows, the sources in order), key pids / cid == _pids_host (the user's row) / _cid_host of each
    piece"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    monkeypatch.setenv("DS41_STORE", "paged")
    _fake_views(fk, monkeypatch)
    U, b, S, P = 2, 5, 1024, 512
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kvc, kb = PV.KVCache(st), PV.BlockKeyCache(st, S, 8192)
    st.bind(b, None, 0, 8 * S)
    ids, runs = kvc._plan_pieces(h, start, P, b // U)
    ref_ids, ref_runs, todo = [], [], []  # (the eager packing loop)
    for k, L in enumerate(sorted(kvc.buf)):
        r = PS.SRC_RATIO[L]
        E, s0 = h // r, start // r
        if E > s0:
            todo.append([k, s0, E, PV.view_rows(st._pages, L, E, E)])
    while todo:
        per = torch.full((P,), PS.SKIP, dtype=torch.long)
        rr, used = [], 0
        while todo and used < P:
            k, e0, E, rows = todo[0]
            n = min(E - e0, P - used)
            per[used : used + n] = rows[e0 : e0 + n]
            rr.append((k, (b // U) * P + used, e0, n))
            used += n
            if e0 + n == E:
                todo.pop(0)
            else:
                todo[0][1] = e0 + n
        ref_ids.append(per)
        ref_runs.append(rr)
    assert len(ids) == len(ref_ids) and runs == ref_runs, (runs, ref_runs)
    assert all(torch.equal(a.long(), bb) for a, bb in zip(ids, ref_ids))
    for r_, Ls in kb._by_ratio():
        Ls = tuple(Ls)
        Pk, E, s0, u = 1024, h // r_, start // r_, b % U
        s0 = s0 // kb._start_unit(r_) * kb._start_unit(r_)
        pids, cid = kb._plan_key_pieces(Ls, u, s0, E, Pk)
        c0s = list(range(s0, E, Pk))
        assert len(pids) == len(cid) == len(c0s)
        for i, c0 in enumerate(c0s):
            assert torch.equal(pids[i].long(), kb._pids_host(Ls, u, c0, Pk, b // U)[b // U]), (r_, c0)
            assert torch.equal(cid[i], kb._cid_host(Ls, c0, Pk).reshape(-1)), (r_, c0)
    st.finish()


def test_deferred_rebuild_steps(fk, monkeypatch):
    """lever 4 (bind(defer_rebuild=True), traced views): the bind at h enqueues nothing; rebuild_step(n) enqueues n more pieces (KV first,
    then the key groups) until it returns False; the views then equal an eager rebuild; PONE_STORE_VIEW_PREFIX contents appear only
    when it completes; a chunk() (or finish()) with pieces left drains them first; abort drops them (contents stay void); a deferred
    bind without the traces raises"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_KEY_PIECES", "1024,2048")
    monkeypatch.setenv("PONE_STORE_REBUILD_TRACE_PIECE", "1024")
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    all_gather = _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_runs", _fake_copy_runs(fk))
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    tst, rec = _trace_emu(fk, monkeypatch)
    monkeypatch.setattr(PV, "gather_raw", rec(PV.gather_raw))
    monkeypatch.setattr(PS, "copy_runs", rec(PS.copy_runs))
    monkeypatch.setattr(PS, "copy_multi", rec(PS.copy_multi))
    for nm in ("typecast", "to_layout", "reshape", "embedding"):
        monkeypatch.setattr(fk, nm, rec(getattr(fk, nm)))
    g_tp, g_sp = (lambda t: all_gather(t, 2, 1)), _fake_bcast_sp(fk)
    U, b, S, n_tok, h = 2, 5, 1024, 8 * 1024, 6144 + 512
    K = _keys(n_tok, 1)

    def build(trace):
        monkeypatch.setenv("PONE_STORE_REBUILD_TRACE", trace)
        d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
        st = PS.PagedPStore(d, chunk_sizes=(S,))
        kvc, kb = PV.KVCache(st), PV.BlockKeyCache(st, S, 8192)
        kvc.set_broadcast(g_sp)
        kb.set_gathers(g_tp, g_sp)
        for v in (kvc, kb):
            v.warm()
            v.warm_rebuild_all()
        if trace == "1":
            kvc.set_broadcast_out(rec(_into(fk, g_sp)))
            kvc.warm_rebuild_trace()
            kb.set_gathers_out(rec(_into(fk, g_tp)), rec(_into(fk, g_sp)))
            kb.warm_rebuild_trace()
        st.attach_kv_cache(kvc)
        st.attach_key_block(kb)
        _vp_request(fk, st, b, K, 0, n_tok, S, "x", "x")
        for v in (kvc, kb):
            for L in v.buf:
                for k in v.view(L).d:
                    v.view(L).d[k].fill_(SENT)
        return st, kvc, kb

    st0, kv0, kb0 = build("0")
    st0.bind(b, None, h, n_tok)  # (the eager reference: no keys -> full rebuild)
    st0.finish()
    ref = _vp_views(st0, kv0, kb0, h)
    st, kvc, kb = build("1")
    n0 = len(tst["replays"])
    st.bind(b, None, h, n_tok, tag="y", keys=K, src="y", defer_rebuild=True)
    assert len(tst["replays"]) == n0 and st.rebuild_pending() and kvc.content is None
    steps = 0
    while st.rebuild_step(1):
        steps += 1
        assert len(tst["replays"]) == n0 + steps
    assert not st.rebuild_pending() and kvc.content is not None and kvc.content.end == h and kb.content.end == h
    sf = st.finish()
    assert len(tst["replays"]) - n0 == sf["rebuild_kv_pieces"] + sf["rebuild_key_pieces"] == steps, (steps, sf)
    assert not _vp_differ(_vp_views(st, kvc, kb, h), ref)
    # (a chunk with pieces left drains them first)
    for v in (kvc, kb):
        for L in v.buf:
            for k in v.view(L).d:
                v.view(L).d[k].fill_(SENT)
    store_api.install(st)
    st.bind(b, None, h, n_tok, defer_rebuild=True)  # (no keys: a full rebuild, deferred)
    assert st.rebuild_step(2) is True
    st.chunk(h, h + S, S)
    sf = st.finish()
    assert sf.get("rebuild_drained_in_chunk") == 1 and not st.rebuild_pending(), sf
    assert not _vp_differ(_vp_views(st, kvc, kb, h), ref)
    # (abort drops what is left: contents void)
    st.bind(b, None, h, n_tok, tag="z", keys=K, src="z", defer_rebuild=True)
    st.rebuild_step(1)
    st.abort()
    assert not st.rebuild_pending() and kvc.content is None and kb.content is None
    store_api.install(None)
    # (deferred without the traces: refused)
    monkeypatch.setenv("PONE_STORE_REBUILD_TRACE", "0")
    with pytest.raises(AssertionError, match="defer_rebuild"):
        st0.bind(b, None, h, n_tok, defer_rebuild=True)
    assert st0.binding is None


def _two_size_store(fk, monkeypatch, sizes, both=True):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    all_gather = _fake_views(fk, monkeypatch)
    d = _dmodel(fk, 2, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(1024, 5120))
    kbs = {}
    for S in sizes:
        kb = PV.BlockKeyCache(st, S, 10240)
        kb.set_gathers(lambda t: all_gather(t, 2, 1), _fake_bcast_sp(fk))
        kb.warm()
        kb.warm_rebuild()
        st.attach_key_block(kb)
        kbs[S] = kb
    return st, kbs


def _key_request(fk, st, b, S, n_tok, h=0, size=None, tag=None):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    store_api.install(st)
    st.bind(b, None, h, n_tok, size=size, tag=tag)
    for lo in range(h, n_tok, S):
        hi = min(lo + S, n_tok)
        st.chunk(lo, hi, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            t = _rep(fk, _key_rows(L, lo, hi, S, r), [1, 1, S // r, 128])
            store_api.publish(("keys", L), t, lo, hi)
            fk.deallocate(t)
    st.finish()
    store_api.install(None)


def test_per_size_block_key_caches(fk, monkeypatch):
    """perf-trace 22:35Z (the 1024 lane: P_SIZES=5120,1024 sharing one store): a BlockKeyCache a P chunk grid; bind(size=S) makes S's the
    active one: a size-S request's key writes land in S's cache only, == a store with only that cache; key_block_view reads it;
    the other size's cache is untouched; bind without size (two caches) and a chunk of the other size are refused"""
    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "1")
    b, n_tok = 5, 4 * 1024 + 512
    st, kbs = _two_size_store(fk, monkeypatch, (5120, 1024))
    snap5 = {L: {k: v.clone() for k, v in kbs[5120].view(L).d.items()} for L in kbs[5120].buf}
    _key_request(fk, st, b, 1024, n_tok, size=1024, tag="a")
    ref, kref = _two_size_store(fk, monkeypatch, (1024,))
    _key_request(fk, ref, b, 1024, n_tok)
    for L in kbs[1024].buf:
        for k in kbs[1024].view(L).d:
            assert torch.equal(kbs[1024].view(L).d[k], kref[1024].view(L).d[k]), (L, k)
            assert torch.equal(kbs[5120].view(L).d[k], snap5[L][k]), (L, k)  # (the other grid's cache: untouched)
    st.bind(b, None, 0, 2 * 5120, size=1024)
    assert all(st.key_block_view(L) is kbs[1024].view(L) for L in kbs[1024].buf)
    with pytest.raises(AssertionError, match="grid 1024"):
        st.chunk(0, 5120, 5120)
    st.finish()
    st.bind(b, None, 0, 5120, size=5120)
    assert all(st.key_block_view(L) is kbs[5120].view(L) for L in kbs[5120].buf)
    st.finish()
    with pytest.raises(AssertionError, match="size is required"):
        st.bind(b, None, 0, n_tok)
    assert st.binding is None
    with pytest.raises(AssertionError, match="no BlockKeyCache of grid 2048"):
        st.bind(b, None, 0, n_tok, size=2048)
    assert st.binding is None
    # (a 5120 request after the 1024 one: its keys in the 5120 cache == a 5120-only store)
    _key_request(fk, st, b, 5120, 5120 + 2560, size=5120)
    ref5, k5 = _two_size_store(fk, monkeypatch, (5120,))
    _key_request(fk, ref5, b, 5120, 5120 + 2560)
    for L in kbs[5120].buf:
        for k in kbs[5120].view(L).d:
            assert torch.equal(kbs[5120].view(L).d[k], k5[5120].view(L).d[k]), (L, k)
    # (resume_ok, asked before the request's bind: every grid's cache needs its gathers, not just the last bound size's (5120 here))
    monkeypatch.setenv("PONE_STORE_RESUME", "1")
    st.kv_cache = types.SimpleNamespace(_bcast=object())
    assert st.resume_ok()
    kbs[1024]._g_sp = None
    assert not st.resume_ok()


@pytest.mark.parametrize("batch", ["0", "1"])
def test_per_size_rebuild_at_bind(fk, monkeypatch, batch):
    """a 1024-lane resume at h (bind(write_from = h, size=1024)): only the 1024 cache is rebuilt, its rows of entries < h / r == what the
    cold 1024 request's appends wrote (per owner or batched: PONE_STORE_REBUILD_BATCH); the 5120 cache untouched"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", batch)
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    b, n_tok, h = 5, 4 * 1024 + 512, 2048
    # (5120 attached last: the active one until a bind picks 1024)
    st, kbs = _two_size_store(fk, monkeypatch, (1024, 5120))
    kbs[1024].warm_rebuild_all()
    _key_request(fk, st, b, 1024, n_tok, size=1024)
    want = {L: {k: v.clone() for k, v in kbs[1024].view(L).d.items()} for L in kbs[1024].buf}
    snap5 = {L: {k: v.clone() for k, v in kbs[5120].view(L).d.items()} for L in kbs[5120].buf}
    for L in kbs[1024].buf:
        for k in kbs[1024].view(L).d:
            kbs[1024].view(L).d[k].fill_(SENT)
    st.bind(b, None, h, n_tok, size=1024)
    st.finish()
    for L in kbs[1024].buf:
        r = PS.SRC_RATIO[L]
        q, row = PV.block_rows(torch.arange(h // r), 1024, ROWS, r)
        for k in kbs[1024].view(L).d:
            got, w = kbs[1024].view(L).d[k].reshape(-1, 128), want[L][k].reshape(-1, 128)
            rows = row[q == k[0]]
            assert torch.equal(got[rows], w[rows]), (L, k)
            assert torch.equal(kbs[5120].view(L).d[k], snap5[L][k]), (L, k)


@pytest.mark.parametrize("loc", ["0", "1"])
def test_per_size_rebuild_late_capture(fk, monkeypatch, loc):
    """coordinator 12-04 (the 1024 lane, later): the per-size key caches follow the late-capture path: store.warm_rebuild_traces() warms
    the KV cache and BOTH block key caches (5120 + 1024) with capture=False (no trace, every group prepared, idempotent); a 1024-lane
    resume before the capture rebuilds eagerly; store.capture_rebuild_traces() captures every view (KV + both caches' groups; the KV
    capture allocates nothing, the keys only their kept outputs; again: 0); resumes on either lane then replay; every lane's rows
    == the eager reference (TRACE off), the other lane's cache untouched by a lane's resume. loc=1: lever 3 too."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_TRACE_PIECE", "2048")
    monkeypatch.setenv("PONE_STORE_REBUILD_CAPTURE", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_KEYS_LOCALSEL", loc)
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    monkeypatch.setattr(PS, "copy_runs", _fake_copy_runs(fk))
    b, n_tok, h = 5, 4 * 1024 + 512, 2048
    got = {}
    for on in ("0", "1"):
        monkeypatch.setenv("PONE_STORE_REBUILD_TRACE", on)
        st, kbs = _two_size_store(fk, monkeypatch, (1024, 5120))  # (5120 attached last)
        tst, rec = _trace_emu(fk, monkeypatch)
        monkeypatch.setattr(PV, "gather_raw", rec(PV.gather_raw))
        monkeypatch.setattr(PS, "copy_multi", rec(PS.copy_multi))
        for nm in ("typecast", "to_layout", "reshape", "embedding"):
            monkeypatch.setattr(fk, nm, rec(getattr(fk, nm)))
        all_gather = _fake_views(fk, monkeypatch)
        g_tp, g_sp = (lambda t: all_gather(t, 2, 1)), _fake_bcast_sp(fk)
        for kb in kbs.values():
            kb.warm_rebuild_all()
        kvc = PV.KVCache(st)
        kvc.set_broadcast(g_sp)
        kvc.warm()
        kvc.warm_rebuild_all()
        st.attach_kv_cache(kvc)
        if on == "1":
            assert st.warm_rebuild_traces(rec(_into(fk, g_tp)), rec(_into(fk, g_sp)), capture=False) == 3
            assert not tst["traces"] and kvc._tr is not None and all(kb._trs for kb in kbs.values())
            assert all("tid" not in tr for kb in kbs.values() for tr in kb._trs.values())
            assert st.warm_rebuild_traces(capture=False) == 0  # (idempotent)
        res = {}
        for lane in (1024, 5120):
            _key_request(fk, st, b, lane, n_tok, size=lane)
        for k_ in ("pre", "post"):
            if on == "0" and k_ == "post":
                break
            if k_ == "post":
                live0 = set(fk.live)
                n = st.capture_rebuild_traces()
                assert n == 1 + sum(len(kb._trs) for kb in kbs.values()), n
                keep = {t.buf.uid for kb in kbs.values() for tr in kb._trs.values() for t in tr["keep"]}
                assert set(fk.live) - live0 == keep and keep
                assert st.capture_rebuild_traces() == 0
            for lane in (1024, 5120):
                other = 5120 if lane == 1024 else 1024
                for L in kbs[lane].buf:
                    for k in kbs[lane].view(L).d:
                        kbs[lane].view(L).d[k].fill_(SENT)
                snap = {L: {k: v.clone() for k, v in kbs[other].view(L).d.items()} for L in kbs[other].buf}
                r0, live = len(tst["replays"]), set(fk.live)
                st.bind(b, None, h, n_tok, size=lane)
                sf = st.finish()
                assert set(fk.live) == live
                if on == "1":
                    eager = sf.get("rebuild_eager_pieces", 0)
                    reps = len(tst["replays"]) - r0
                    npc = sf["rebuild_kv_pieces"] + sf["rebuild_key_pieces"]
                    assert (eager, reps) == ((npc, 0) if k_ == "pre" else (0, npc)), (k_, lane, eager, reps, npc)
                for L in kbs[other].buf:
                    for k in snap[L]:
                        assert torch.equal(kbs[other].view(L).d[k], snap[L][k]), (lane, L, k)
                res[(k_, lane)] = {L: {k: v.clone() for k, v in kbs[lane].view(L).d.items()} for L in kbs[lane].buf}
        got[on] = res
        if on == "1":
            for kb in kbs.values():
                kb.free()
            kvc.free()
            assert not tst["traces"]
    for (k_, lane), views in got["1"].items():
        ref = got["0"][("pre", lane)]
        for L in views:
            r = PS.SRC_RATIO[L]
            q, row = PV.block_rows(torch.arange(h // r), lane, ROWS, r)
            for k in views[L]:
                rows = row[q == k[0]]
                a, bb = ref[L][k].reshape(-1, 128), views[L][k].reshape(-1, 128)
                assert torch.equal(a[rows], bb[rows]), (k_, lane, L, k)


def test_bind_at_h_rebuilds_views_and_resume_gate(fk, monkeypatch):
    """bind(write_from = h > 0) rebuilds every attached view before P's first chunk; resume_ok() needs both read views with their
    gathers set and PONE_STORE_RESUME=1 (P's ST-3 / tail state pending)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    monkeypatch.setenv("DS41_STORE", "paged")
    all_gather = _fake_views(fk, monkeypatch)
    d = _dmodel(fk, 2, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    assert not st.resume_ok()
    kvc, kb = PV.KVCache(st), PV.BlockKeyCache(st, 1024, 8192)
    st.attach_kv_cache(kvc)
    st.attach_key_block(kb)
    monkeypatch.setenv("PONE_STORE_RESUME", "1")
    assert not st.resume_ok()  # (no gathers yet)
    kvc.set_broadcast(_fake_bcast_sp(fk))
    kb.set_gathers(lambda t: all_gather(t, 2, 1), _fake_bcast_sp(fk))
    assert st.resume_ok()
    monkeypatch.setenv("PONE_STORE_RESUME", "0")
    assert not st.resume_ok()
    calls = []
    monkeypatch.setattr(kvc, "rebuild", lambda L, h: calls.append(("kv", L, h)))
    monkeypatch.setattr(kb, "rebuild", lambda L, h: calls.append(("kb", L, h)))
    st.bind(5, None, 0, 4096)
    st.finish()
    assert calls == []  # (a cold request: the appends fill the views)
    st.bind(5, None, 2048, 4096)
    assert sorted(calls) == sorted([("kv", L, 2048) for L in (2, 8, 14, 20)] + [("kb", L, 2048) for L in kb.buf])
    st.finish()


def test_ids_data_mode_same_views(fk, monkeypatch):
    """PONE_STORE_IDS_DATA=1 (trace-ready: per-chunk starts as device data, base 0): the KVCache / KeyCache appends and the key
    writes (exact ids) leave the same views and slabs as the default path"""
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "1")
    test_kv_cache_append_every_chip(fk, monkeypatch, 1024)
    test_key_cache_append_and_load(fk, monkeypatch, 1024)
    test_paged_store_end_to_end(fk, monkeypatch, True, "fp4", 1024, 288, "static", "lut")


@pytest.mark.parametrize("ids_mode", ["static", "data"])
@pytest.mark.parametrize("n_tok", [3 * 1024 + 640, 3 * 1024 + 672, 4 * 1024])
def test_pad_positions_never_reach_the_store(fk, monkeypatch, ids_mode, n_tok):
    """Coordinator 12-03 (before resume_ok): with every pool row and key-slab entry of the user SENT before the request, after it:
    pool rows of entries >= n: untouched in both modes; key-slab entries >= n: KC-1's static ids write the chunk's whole tiles
    (zeros past its complete groups, on the user's later entries); exact ids (PONE_STORE_IDS_DATA=1) only the tile holding the
    last valid entry. Returns the counts (the hand-off numbers)."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "1" if ids_mode == "data" else "0")
    U, b, S = 2, 5, 1024
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    for ix in d.index_owner.values():
        for k in ix.k_cache.d:
            ix.k_cache.d[k].fill_(SENT)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    for lo in range(0, n_tok, S):
        hi = min(lo + S, n_tok)
        st.chunk(lo, hi, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            for kind, rows, w in (
                ("latents", _lat_rows(L, lo, hi, S, r), 512),
                ("keys", _key_rows(L, lo, hi, S, r), 128),
            ):
                t = _rep(fk, rows, [1, 1, S // r, w])
                store_api.publish((kind, L), t, lo, hi)
                fk.deallocate(t)
    st.finish()
    mrow, u = b // U, b % U
    counts = {}
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        En = n_tok // r
        pages = PS.user_page_row(d.pool, b)
        cap = int(pages.numel()) * PS.PAGE_TOKENS // r
        e = torch.arange(En, cap)
        rows = d.pool.phys_rows(b, L, e)
        assert bool((d.pool.pool.d[(mrow, 0)][rows] == SENT).all()), (L, "a pool row of a position >= n was written")
        if L in d.index_owner:
            ix = d.index_owner[L]
            changed = []
            for c in range(COLS):
                kc = ix.k_cache.d[(mrow, c)][u, 0]
                ent = torch.arange(kc.shape[0]) * COLS + c
                m = (ent >= En) & (kc != SENT).any(dim=1)
                changed += ent[m].tolist()
            counts[L] = (len(changed), max(changed) if changed else -1, En)
            last_tile_end = (
                -(-En // (32 * COLS)) * 32 * COLS
            )  # (the cs tile holding the last valid entry: 32 slots x COLS entries)
            if ids_mode == "data":
                assert all(x < last_tile_end for x in changed), (L, counts[L])
    print(f"PAD {ids_mode} n={n_tok}: {counts}")


def _fake_copy_offs(fk):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    def copy_offs(dst, src, ids_hdr, n, base=0, n_cores=64, g=8, row_b=512, src_stride=1):
        _need(dst, src, ids_hdr)
        assert int(ids_hdr.shape[-1]) == PS.HDR + int(n) and int(src_stride) in (0, 1)
        for k in dst.d:
            w = ids_hdr.d[k].reshape(-1).long()
            idv = w[PS.HDR : PS.HDR + n]
            m = idv != -1
            if not bool(m.any()):
                continue
            src0 = int(w[0])
            D, S_ = dst.d[k].reshape(-1, dst.d[k].shape[-1]), src.d[k].reshape(-1, src.d[k].shape[-1])
            if (
                int(src_stride) == 0
            ):  # (one source row for every id: put_carries' zero row, bytes of the pool's row width)
                assert int(S_.shape[-1]) in (int(row_b), _w(row_b)) and not bool(S_[src0].any()), (S_.shape, row_b)
                D[idv[m] + int(base)] = S_[src0].to(D.dtype)[: D.shape[-1]]
            else:
                D[idv[m] + int(base)] = S_[src0 + torch.arange(int(n))[m]]
        fk.calls.append(("copy_offs", int(n)) if int(src_stride) == 1 else ("copy_offs_bcast", int(n)))

    return copy_offs


@pytest.mark.parametrize("ids_data", ["0", "1"])
def test_lat_once_same_pool_and_views(fk, monkeypatch, ids_data):
    """Fix 2 (PONE_STORE_LAT_ONCE=1): the latents converted once (the LUT scatter into the replicated view) and the pool filled by
    copy_offs from the view (source start = the id table's header word, device data): the same pool rows and views as two
    conversions (test_kv_cache_append_every_chip's checks), one scatter_lut + one copy_offs a write, no paged_scatter_rows
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    monkeypatch.setenv("PONE_STORE_LAT_ONCE", "1")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", ids_data)
    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    fk.calls.clear()
    test_kv_cache_append_every_chip(fk, monkeypatch, 1024)
    kinds = [c[0] for c in fk.calls]
    assert kinds.count("copy_offs") >= 16 and "paged_scatter_rows" not in kinds, sorted(set(kinds))


@pytest.mark.parametrize("ids_data", ["0", "1"])
def test_lat_once_table_prepared_in_chunk(fk, monkeypatch, ids_data):
    """coordinator 12-03 (wire's pb2 audit): under PONE_STORE_LAT_ONCE=1 the latx id table is made current by the store's chunk(), so
    the latents writes (inside P's chunk, a capture under traces) upload nothing (h2d counted at the copy)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_LAT_ONCE", "1")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", ids_data)
    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    _fake_views(fk, monkeypatch)
    U, b, S = 2, 5, 1024
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kvc = PV.KVCache(st)
    kvc.warm()
    st.attach_kv_cache(kvc)
    store_api.install(st)
    st.bind(b, None, 0, 3 * S)
    h2d = []
    orig = fk.copy_host_to_device_tensor

    def counted(host, dev):
        h2d.append(tuple(dev.shape))
        return orig(host, dev)

    monkeypatch.setattr(fk, "copy_host_to_device_tensor", counted)
    for lo in range(0, 3 * S, S):
        st.chunk(lo, lo + S, S)
        n0 = len(h2d)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            t = _rep(fk, _lat_rows(L, lo, lo + S, S, r), [1, 1, S // r, 512])
            store_api.publish(("latents", L), t, lo, lo + S)
            fk.deallocate(t)
        assert len(h2d) == n0, (lo, h2d[n0:])  # (no upload inside the chunk's writes)
    st.finish()
    store_api.install(None)


# ==================================================================================================== ST-3: the window carry from the rings
def _fake_paged_gather_rows(fk, monkeypatch):
    """rel7's exact fp8 -> bf16 row gather (paged_ops.paged_gather_rows): out[i] = pool[ids[i]] (the fakes carry values), SKIP leaves"""
    po = sys.modules["models.demos.blackhole.deepseek_v41_flash.tt.paged_ops"]

    def paged_gather_rows(pool, row_ids, out=None, n_cores=16):
        _need(pool, row_ids, out)
        for k in out.d:
            idv = row_ids.d[k].reshape(-1).long()
            m = idv != -1
            O, P = out.d[k].reshape(-1, out.d[k].shape[-1]), pool.d[k].reshape(-1, pool.d[k].shape[-1])
            O[torch.arange(idv.numel())[m]] = P[idv[m]]
        fk.calls.append(("paged_gather_rows", int(row_ids.shape[-1])))
        return out

    monkeypatch.setattr(po, "paged_gather_rows", paged_gather_rows, raising=False)


@pytest.mark.parametrize("h", [512, 4096, 6144 + 512, 100 * 64])
@pytest.mark.parametrize("R", [288, 192])
def test_ring_carry_loader(fk, monkeypatch, h, R):
    """RingCarryLoader: after put_carry wrote positions [h - 128, h) to the user's rings (a request end / user switch / the APC's halo
    restore), P's ring tensor gets exactly those rows at p % 192 on EVERY chip (fp8 -> bf16, broadcast over the mesh rows), other ring
    rows as they were; the copy's source start and destination rows are device data; nothing is allocated by a load"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    _stub_p_window(fk, monkeypatch)
    _fake_views(fk, monkeypatch)
    _fake_paged_gather_rows(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    bc = _fake_bcast_sp(fk)

    def gather_out(t, out):
        g = bc(t)
        for k in out.d:
            out.d[k].copy_(g.d[k].reshape(out.d[k].shape))
        fk.deallocate(g)
        return out

    U, b, L = 2, 5, 7
    d = _dmodel(fk, U, True, R=R)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    ld = PV.RingCarryLoader(st, gather_out)
    st.attach_ring_loader(ld)
    ring = fk._dev([1, 1, 192, 512], {k: torch.full((192, 8), -9.0) for k in fk._keys()}, "bf16", "rm")
    ld.warm(ring)
    assert bool(all((ring.d[k] == -9.0).all() for k in ring.d))  # (warm: nothing moves)
    nat = torch.stack([torch.full((8,), float(p) + 0.5) for p in range(h - 128, h)])
    st.bind(b, None, 0, h)
    st.put_carry(L, _rep(fk, nat, [1, 1, 128, 512]), h, order="natural")
    live = set(fk.live)
    ld.load(L, h, ring)
    assert set(fk.live) == live
    st.finish()
    for k in ring.d:
        got = ring.d[k].reshape(192, 8)
        for i, p in enumerate(range(h - 128, h)):
            assert torch.equal(got[p % 192], nat[i]), (k, p)
        held = {p % 192 for p in range(h - 128, h)}
        for row in range(192):
            if row not in held:
                assert bool((got[row] == -9.0).all()), (k, row)


@pytest.mark.parametrize("h", [512, 6144 + 512])
def test_ring_carry_loader_exact_rows(fk, monkeypatch, h):
    """load_rows: the APC's bf16 halo rows (valid on the user's mesh row only) -> P's ring rows p % 192 on every chip, exactly (no fp8)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    _stub_p_window(fk, monkeypatch)
    _fake_views(fk, monkeypatch)
    _fake_paged_gather_rows(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    bc = _fake_bcast_sp(fk)

    def gather_out(t, out):
        g = bc(t)
        for k in out.d:
            out.d[k].copy_(g.d[k].reshape(out.d[k].shape))
        fk.deallocate(g)
        return out

    U, b = 2, 5
    d = _dmodel(fk, U, True, R=288)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    ld = PV.RingCarryLoader(st, gather_out)
    ring = fk._dev([1, 1, 192, 512], {k: torch.full((192, 8), -9.0) for k in fk._keys()}, "bf16", "rm")
    nat = torch.stack([torch.full((8,), float(p) + 0.123) for p in range(h - 128, h)])
    rows = fk._dev(
        [1, 1, 128, 512],
        {k: (nat.clone() if k[0] == b // U else torch.full((128, 8), -5.0)) for k in fk._keys()},
        "bf16",
        "rm",
    )  # (valid on the user's mesh row only, as the APC's restore leaves them)
    st.bind(b, None, 0, h)
    ld.load_rows(rows, h, ring)
    st.finish()
    for k in ring.d:
        got = ring.d[k].reshape(192, 8)
        for i, p in enumerate(range(h - 128, h)):
            assert torch.equal(got[p % 192], nat[i]), (k, p)


@pytest.mark.parametrize("order", ["natural", "snapshot"])
@pytest.mark.parametrize("h", [512, 6144 + 512, 100 * 64])
def test_switch_halos_exact(fk, monkeypatch, order, h):
    """PONE_STORE_SWITCH_HALO=1: put_carry (natural or snapshot order) also keeps the bf16 rows in the user's switch halo slot; a switch
    back loads P's ring rows p % 192 from it exactly (every chip); other users' / layers' slots untouched; nothing allocated
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    _stub_p_window(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    monkeypatch.setenv("PONE_STORE_SWITCH_HALO", "1")
    U, b, L = 2, 5, 7
    d = _dmodel(fk, U, True, R=288)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    sh = PV.SwitchHalos(st, layers=list(range(21)), users=8)
    assert sh.bytes_per_chip() == 8 * 21 * 128 * 1024
    ring = fk._dev([1, 1, 192, 512], {k: torch.full((192, 8), -9.0) for k in fk._keys()}, "bf16", "rm")
    sh.warm(_rep(fk, torch.zeros(128, 8), [1, 1, 128, 512]), ring)
    st.attach_switch_halos(sh)
    nat = torch.stack([torch.full((8,), float(p) + 0.375) for p in range(h - 128, h)])
    rows = nat.clone()
    if order == "snapshot":
        for i, p in enumerate(range(h - 128, h)):
            rows[p % 128] = nat[i]
    st.bind(b, None, 0, h, tag="rq7")
    st.put_carry(L, _rep(fk, rows, [1, 1, 128, 512]), h, order=order)
    st.put_carry(30, _rep(fk, rows, [1, 1, 128, 512]), h, order=order)  # (a layer outside the halos' list: not kept)
    st.finish()
    assert sh.holds(b, L, h, "rq7") and not sh.holds(b, L, h + 64, "rq7") and (b, 30) not in sh.held
    assert not sh.holds(b, L, h, "rq8") and not sh.holds(b, L, h, None)  # (another request's / an untagged one: never)
    with pytest.raises(AssertionError):
        sh.load(b, L, h, ring, "rq8")
    live = set(fk.live)
    sh.load(b, L, h, ring, "rq7")
    assert set(fk.live) == live
    for k in ring.d:
        got = ring.d[k].reshape(192, 8)
        for i, p in enumerate(range(h - 128, h)):
            if p >= 0:
                assert torch.equal(got[p % 192], nat[i]), (k, p)
    base = sh._base(b, L)
    other = torch.ones(sh.buf.d[(0, 0)].reshape(-1, 8).shape[0], dtype=torch.bool)
    other[base : base + 128] = False
    assert bool((sh.buf.d[(0, 0)].reshape(-1, 8)[other] != nat[0]).all())


def _carry_rows(L, end, order):
    """layer L's carry at ``end`` in ``order`` ([128, 8]: natural row i = position end - 128 + i; snapshot row p % 128), zeros for p < 0"""
    nat = torch.stack(
        [torch.full((8,), float(L) * 1000.0 + p + 0.125) if p >= 0 else torch.zeros(8) for p in range(end - 128, end)]
    )
    if order == "natural":
        return nat
    out = torch.zeros(128, 8)
    for i, p in enumerate(range(end - 128, end)):
        out[p % 128] = nat[i]
    return out


@pytest.mark.parametrize("switch", [False, True])
@pytest.mark.parametrize("pattern", ["natural", "snapshot", "mixed", "subset"])
@pytest.mark.parametrize("end", [37, 128, 200, 6000, 12800])
def test_put_carries_equal_put_carry(fk, monkeypatch, end, pattern, switch):
    """PONE_STORE_CARRY_BATCH=1: put_carries (one scatter from carry_all + one zero fill + one switch save) leaves the SAME pool bytes
    (every ring of every user, incl. carry layers it does not carry) and the same switch halos as put_carry a layer; 2-3 dispatches
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    monkeypatch.setenv("PONE_STORE_SWITCH_HALO", "1")
    U, b, R = 2, 5, 288
    layers = [0, 3, 7, 19, 20, 30]
    orders = {
        "natural": {L: "natural" for L in layers},
        "snapshot": {L: "snapshot" for L in layers},
        "mixed": {L: ("snapshot" if k % 2 else "natural") for k, L in enumerate(layers)},
        "subset": {L: "natural" for L in layers[1:4]},
    }[pattern]
    stores = []
    for batch in (False, True):
        d = _dmodel(fk, U, True, R=R)
        st = PS.PagedPStore(d, chunk_sizes=(1024,))
        sh = None
        if switch:
            sh = PV.SwitchHalos(st, layers=layers[:-1], users=8)  # (layer 30 carried but not kept: the per-layer rule)
            st.attach_switch_halos(sh)
        if batch:
            st.attach_carry_batch(layers)
            assert list(st.carry_all.shape) == [1, 1, 128 * len(layers), 512]
            st.warm()
            if sh is not None:
                assert int(sh.ids_sa.shape[-1]) == PS.HDR + 128 * len(layers)
        st.bind(b, None, 0, end, tag="rq")
        fk.calls.clear()
        live0 = set(fk.live)
        if batch:
            for k, L in enumerate(
                layers
            ):  # (store_api.final_carries' job: block k of carry_all; junk where a layer is not carried)
                x = _carry_rows(L, end, orders[L]) if L in orders else torch.full((128, 8), -5.0)
                for key in st.carry_all.d:
                    st.carry_all.d[key].reshape(-1, 8)[k * 128 : (k + 1) * 128] = x
            assert st.put_carries(end, orders) == len(orders)
            kinds = [c[0] for c in fk.calls]
            assert kinds.count("scatter") == 1 and kinds.count("copy_offs_bcast") == 1, kinds
            assert kinds.count("copy_offs") == (1 if switch else 0), kinds
        else:
            for L, o in orders.items():
                t = _rep(fk, _carry_rows(L, end, o), [1, 1, 128, 512])
                st.put_carry(L, t, end, order=o)
                fk.deallocate(t)
        assert set(fk.live) == live0
        stats = st.finish()
        assert stats["carries"] == len(orders)
        stores.append((d, st, sh))
    (d0, _, sh0), (d1, st1, sh1) = stores
    for k in d0.pool.pool.d:
        assert torch.equal(d0.pool.pool.d[k], d1.pool.pool.d[k]), (k, pattern, end)
    mrow, u = b // U, b % U
    for L in layers:  # (and the rings are what put_carry means: carried layers' positions at p % R, other slots zero)
        base = d1.pool.ring_base(L) + u * R
        got = d1.pool.pool.d[(mrow, 0)][base : base + R]
        if L not in orders:
            assert bool((got == SENT).all())
            continue
        want = torch.zeros(R, 8)
        for p in range(end - 128, end):
            if p >= 0:
                want[p % R] = float(L) * 1000.0 + p + 0.125
        assert torch.equal(got, want), (L, pattern)
    if switch:
        assert sh0.held == sh1.held and len(sh1.held) == len([L for L in orders if L in layers[:-1]])
        for k in sh0.buf.d:
            assert torch.equal(sh0.buf.d[k], sh1.buf.d[k])
    with pytest.raises(AssertionError, match="not carry layers"):
        st1.bind(b, None, 0, end)
        try:
            st1.put_carries(end, {5: "natural"})
        finally:
            st1.finish()


@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("src", ["snapshot", "select", "auto", None])
def test_final_carries_batch(fk, monkeypatch, src, aligned):
    """store_api.final_carries (PONE_STORE_CARRY_BATCH=1, through PInProc.store_steps): the same rings as the per-layer path for every
    carry source; the snapshot page-copied straight into carry_all (no carry_buf), other sources one page copy each; one scatter +
    one zero fill a request; nothing left allocated."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("DS41_DECODER_SKIP", "decode")
    monkeypatch.setenv("PONE_STORE_CARRY_BATCH", "1")
    if src is None:
        monkeypatch.delenv("PONE_STORE_CARRY_SRC", raising=False)
    else:
        monkeypatch.setenv("PONE_STORE_CARRY_SRC", src)
    copies = _stub_p_window(fk, monkeypatch)
    fk.synchronize_device = lambda md: None
    S, U, user, R = 1024, 2, 3, 288
    cap = 2 * S + 576 + (0 if aligned else 21)
    rt = _Runtime(fk, S)
    rt.wins = types.SimpleNamespace(
        window={L: _FakeWin(fk, cap, [None, 4, 21], lambda p, L=L: float(L) + p / 65536.0, L=L) for L in range(40)}
    )
    P = _inproc(fk, monkeypatch, S, rt)
    d = _dmodel(fk, U, True, R=R)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    st.attach_carry_batch(range(21))  # (P carries 0-19 under DECODER_SKIP=decode: block 20 stays out)
    st.warm()
    live0 = set(fk.live)
    if src == "snapshot" and not aligned:
        with pytest.raises(ValueError, match="snapshot holds cap"):
            P.prefill_store(7401, list(range(cap + 1)), cap, st, user=user)
        assert st.binding is None
        return
    fk.calls.clear()
    tm = P.prefill_store(7401, list(range(cap + 1)), cap, st, user=user)
    assert tm["carries"] == 20 and tm["store"]["carries"] == 20 and tm["store"]["carry_batches"] == 1
    assert set(fk.live) - live0 == set()
    big = [c for c in fk.calls if c[0] == "scatter" and c[1] == 21 * 128]
    assert len(big) == 1 and [c for c in fk.calls if c[0] == "copy_offs_bcast"] == [("copy_offs_bcast", 21 * R)]
    assert not [c for c in fk.calls if c[0] == "scatter" and c[1] in (128, R)]  # (no per-layer scatter)
    snap = (src in ("snapshot", "auto", None)) and aligned
    assert sorted(c[1] for c in copies[-20:]) == [
        k * 128 for k in range(20)
    ]  # (block k of carry_all, one copy a layer)
    if snap:
        assert all(c[0] == 0 for c in copies[-20:])  # (from the snapshot slab straight into carry_all)
    mrow, u = user // U, user % U
    for L in range(21):
        base = d.pool.ring_base(L) + u * R
        want = torch.zeros(R, 8)
        if L < 20:
            for p in range(cap - 128, cap):
                want[p % R] = float(L) + p / 65536.0
        else:
            want[:] = SENT
        for c in range(COLS):
            assert torch.equal(d.pool.pool.d[(mrow, c)][base : base + R], want), (src, L, c)


def test_bind_rebuild_failure_unbinds(fk, monkeypatch):
    """dry run 9bb990f18f3: a rebuild that raises inside bind (a resume at h) leaves the store unbound (the next bind works)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    d = _dmodel(fk, 2, True)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))

    class Boom:
        buf = {2: None}

        def rebuild(self, L, h):
            raise RuntimeError("boom")

    st.attach_kv_cache(Boom())
    with pytest.raises(RuntimeError, match="boom"):
        st.bind(5, None, 2048, 4096)
    assert st.binding is None
    st.attach_kv_cache(None)
    st.bind(5, None, 2048, 4096)
    st.finish()


def _fake_copy_multi(fk):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    def copy_multi(dsts, src, ids, W, base=0, n_cores=64, g=8, row_b=1024, sbase=None):
        _need(src, ids, *dsts, *([sbase] if sbase is not None else []))
        K, W = len(dsts), int(W)
        N = K * W
        assert int(ids.shape[-1]) == PS.HDR + 2 * N
        d0 = dsts[0]
        assert all(tuple(t.shape) == tuple(d0.shape) for t in dsts)
        tiles = int(row_b) == 1088  # (bfloat8_b tile pages: page = flat tile row x 4 + tile column)
        for key in src.d:
            w = ids.d[key].reshape(-1).long()
            sids, dids = w[PS.HDR : PS.HDR + N], w[PS.HDR + N : PS.HDR + 2 * N]
            if sbase is not None:  # (lever 3: this chip's source base, word 0)
                sids = sids + int(sbase.d[key].reshape(-1)[0])
            S_ = _pages(src.d[key]) if tiles else src.d[key].reshape(-1, src.d[key].shape[-1])
            for k, t in enumerate(dsts):
                dk_, sk = dids[k * W : (k + 1) * W], sids[k * W : (k + 1) * W]
                m = dk_ != -1
                if bool(m.any()):
                    if tiles:
                        D = _pages(t.d[key])
                        D[dk_[m] + int(base)] = S_[sk[m]]
                        t.d[key].copy_(_unpages(D, t.d[key].shape))
                    else:
                        D = t.d[key].reshape(-1, t.d[key].shape[-1])
                        D[dk_[m] + int(base)] = S_[sk[m]]
        fk.calls.append(("copy_multi", K, W))

    return copy_multi


def _loader_env(fk, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    _stub_p_window(fk, monkeypatch)
    _fake_views(fk, monkeypatch)
    _fake_paged_gather_rows(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    bc = _fake_bcast_sp(fk)

    def gather_out(t, out):
        gg = bc(t)
        for k in out.d:
            out.d[k].copy_(gg.d[k].reshape(out.d[k].shape))
        fk.deallocate(gg)
        return out

    return gather_out


def _junk_ring(fk):
    return fk._dev([1, 1, 192, 512], {k: torch.full((192, 8), -9.0) for k in fk._keys()}, "bf16", "rm")


@pytest.mark.parametrize("nl", [2, 5, 8])
@pytest.mark.parametrize("h", [128, 512, 6144 + 512])
def test_ring_loader_load_all_equal_load(fk, monkeypatch, h, nl):
    """PONE_STORE_LOAD_BATCH: RingCarryLoader.load_all (nl layers a set: one exact gather + one mesh gather + one copy_multi) leaves
    every P ring EXACTLY as load a layer does (every chip, rows of other positions untouched); sets = ceil(layers / nl); warm moves
    nothing; nothing is allocated by a load"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    gather_out = _loader_env(fk, monkeypatch)
    U, b, layers = 2, 5, [0, 3, 7, 19, 20]
    d = _dmodel(fk, U, True, R=288)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    ld = PV.RingCarryLoader(st, gather_out)
    st.attach_ring_loader(ld)
    st.attach_load_batch(nl)
    assert ld.nl == nl and ld.batch_bytes_per_chip() == nl * 128 * 1024 * (1 + ROWS)
    w0 = _junk_ring(fk)
    st.warm_load_batch(w0)
    assert bool(all((w0.d[k] == -9.0).all() for k in w0.d))
    st.bind(b, None, 0, h)
    for L in layers:
        st.put_carry(L, _rep(fk, _carry_rows(L, h, "natural"), [1, 1, 128, 512]), h, order="natural")
    ra, rb = {L: _junk_ring(fk) for L in layers}, {L: _junk_ring(fk) for L in layers}
    for L in layers:
        ld.load(L, h, ra[L])
    fk.calls.clear()
    live = set(fk.live)
    sets = ld.load_all([(L, rb[L]) for L in layers], h)
    assert set(fk.live) == live
    assert (
        sets == -(-len(layers) // nl)
        and [c for c in fk.calls if c[0] == "copy_multi"] == [("copy_multi", nl, 128)] * sets
    )
    assert [c for c in fk.calls if c[0] == "paged_gather_rows"] == [("paged_gather_rows", nl * 128)] * sets
    st.finish()
    for L in layers:
        for k in ra[L].d:
            assert torch.equal(ra[L].d[k], rb[L].d[k]), (L, k)
        got = rb[L].d[(0, 0)].reshape(192, 8)
        for i, p in enumerate(range(h - 128, h)):
            assert torch.equal(got[p % 192], torch.full((8,), float(L) * 1000.0 + p + 0.125)), (L, p)


@pytest.mark.parametrize("nl", [2, 8])
def test_switch_halos_load_all_equal_load(fk, monkeypatch, nl):
    """PONE_STORE_LOAD_BATCH: SwitchHalos.load_all == load a layer (every chip), one copy_multi a set; refuses a layer it does not hold"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    _loader_env(fk, monkeypatch)
    monkeypatch.setenv("PONE_STORE_SWITCH_HALO", "1")
    U, b, h, layers = 2, 5, 4096 + 64, [0, 3, 7, 19, 20]
    d = _dmodel(fk, U, True, R=288)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    sh = PV.SwitchHalos(st, layers=list(range(21)), users=8)
    st.attach_load_batch(nl)
    st.attach_switch_halos(sh)
    assert sh.nl_l == nl
    st.warm_load_batch(_junk_ring(fk))
    st.bind(b, None, 0, h, tag="rq")
    for L in layers:
        st.put_carry(L, _rep(fk, _carry_rows(L, h, "snapshot"), [1, 1, 128, 512]), h, order="snapshot")
    st.finish()
    ra, rb = {L: _junk_ring(fk) for L in layers}, {L: _junk_ring(fk) for L in layers}
    for L in layers:
        sh.load(b, L, h, ra[L], "rq")
    fk.calls.clear()
    assert sh.load_all(b, [(L, rb[L]) for L in layers], h, "rq") == -(-len(layers) // nl)
    with pytest.raises(AssertionError):
        sh.load_all(b, [(layers[0], rb[layers[0]])], h, "other")
    assert [c[0] for c in fk.calls].count("copy_multi") == -(-len(layers) // nl)
    for L in layers:
        for k in ra[L].d:
            assert torch.equal(ra[L].d[k], rb[L].d[k]), (L, k)
    with pytest.raises(AssertionError):
        sh.load_all(b, [(5, rb[0])], h, "rq")


class _LoadWin:
    """P's TtWindowCache as load_window_carry uses it: load_ring_device's bookkeeping (recorded) + its one device write"""

    def __init__(self, fk):
        self.ring = types.SimpleNamespace(t=_junk_ring(fk))
        self.loads = []

    def load_ring_device(self, h, write):
        self.loads.append(int(h))
        write(self.ring.t)


@pytest.mark.parametrize("nl", [3, 21])
def test_load_window_carry_batch(fk, monkeypatch, nl):
    """store_api.load_window_carry under PONE_STORE_LOAD_BATCH=1 (+ attach_load_batch) == a layer at a time:
      a suspended request resuming (rows None, its own tag): switch layers (held for it) + ring layers (not held), the ring layers in
          ceil(n / nl) sets, the switch layers in ceil(m / nl); P's bookkeeping once a layer;
      an APC resume (rows for EVERY layer): each layer exact (copy_offs a layer), no switch halo / ring read;
    and the coordinator's rules (12-03): an APC resume missing a layer's rows raises; a halo held at h for ANOTHER request raises.
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    gather_out = _loader_env(fk, monkeypatch)
    monkeypatch.setenv("PONE_STORE_SWITCH_HALO", "1")
    U, b, h = 2, 5, 4096
    layers = list(range(0, 21, 2))  # (11 layers)
    switch_l = {2, 8, 14}
    outs, outs_apc = {}, {}
    for batch in ("0", "1"):
        monkeypatch.setenv("PONE_STORE_LOAD_BATCH", batch)
        d = _dmodel(fk, U, True, R=288)
        st = PS.PagedPStore(d, chunk_sizes=(1024,))
        ld = PV.RingCarryLoader(st, gather_out)
        sh = PV.SwitchHalos(st, layers=sorted(switch_l), users=8)
        st.attach_ring_loader(ld)
        st.attach_switch_halos(sh)
        st.attach_load_batch(nl)
        st.bind(b, None, 0, h, tag="rqA")
        for L in layers:  # (rings of every layer; the switch layers' halos too)
            st.put_carry(L, _rep(fk, _carry_rows(L, h, "natural"), [1, 1, 128, 512]), h, order="natural")
        st.finish()
        # (the suspended request rqA resuming at h)
        wins = {L: _LoadWin(fk) for L in layers}
        st.bind(b, None, h, h + 1024, tag="rqA")
        fk.calls.clear()
        assert store_api.load_window_carry(wins, layers, h, st) == len(layers)
        cm = [c for c in fk.calls if c[0] == "copy_multi"]
        if batch == "1":
            n_ring = len(layers) - len(switch_l)
            assert len(cm) == -(-n_ring // nl) + -(-len(switch_l) // nl), fk.calls
        else:
            assert not cm
        assert all(w.loads == [h] for w in wins.values())
        outs[batch] = wins
        # (an APC resume: rows for every layer, exact)
        rows = {
            L: fk._dev([1, 1, 128, 512], {k: _carry_rows(L, h, "natural") * 0.5 for k in fk._keys()}, "bf16", "rm")
            for L in layers
        }
        wa = {L: _LoadWin(fk) for L in layers}
        fk.calls.clear()
        assert store_api.load_window_carry(wa, layers, h, st, rows=rows) == len(layers)
        assert [c for c in fk.calls if c[0] == "copy_offs"] == [("copy_offs", 128)] * len(layers)
        assert not [c for c in fk.calls if c[0] in ("copy_multi", "paged_gather_rows")]
        outs_apc[batch] = wa
        # (an APC resume missing a layer: raises before any load)
        part = {L: t for L, t in rows.items() if L != 8}
        wm = {L: _LoadWin(fk) for L in layers}
        with pytest.raises(ValueError, match="without halo rows for layers"):
            store_api.load_window_carry(wm, layers, h, st, rows=part)
        assert all(w.loads == [] for w in wm.values())
        st.finish()
        # (another request rqB of the same user resuming at the same h: rqA's halo is refused, loudly)
        st.bind(b, None, h, h + 1024, tag="rqB")
        with pytest.raises(ValueError, match="saved for request 'rqA'"):
            store_api.load_window_carry({L: _LoadWin(fk) for L in layers}, layers, h, st)
        st.finish()
    for L in layers:
        for k in outs["0"][L].ring.t.d:
            assert torch.equal(outs["0"][L].ring.t.d[k], outs["1"][L].ring.t.d[k]), (L, k)
            assert torch.equal(outs_apc["0"][L].ring.t.d[k], outs_apc["1"][L].ring.t.d[k]), (L, k)


@pytest.mark.parametrize("nl", [11, 21])
def test_load_window_carry_contiguous_rows(fk, monkeypatch, nl):
    """apc's carry_restored with every layer's records in ONE tensor (store_api.ContiguousRows, coordinator 12-04; PONE_STORE_LOAD_BATCH=1):
    one id upload + one mesh gather + one copy_multi for all layers (tensor order != call order), P's rings == per-layer load_rows of
    the same records on every chip; a missing layer, a tensor not of the batch's shape, or no load batch raise"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    gather_out = _loader_env(fk, monkeypatch)
    monkeypatch.setenv("PONE_STORE_LOAD_BATCH", "1")
    U, b, h = 2, 5, 4096 + 64
    layers = list(range(0, 21, 2))  # (11 layers)
    d = _dmodel(fk, U, True, R=288)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    ld = PV.RingCarryLoader(st, gather_out)
    st.attach_ring_loader(ld)
    st.attach_load_batch(nl)
    st.warm_load_batch(_junk_ring(fk))
    recs = {L: _carry_rows(L, h, "natural") * 0.5 for L in layers}
    order = list(reversed(layers))

    def contiguous(ls, n):
        big = torch.full((n * 128, 8), -5.0)
        for j, L in enumerate(ls):
            big[j * 128 : (j + 1) * 128] = recs[L]
        t = fk._dev(
            [1, 1, n * 128, 512],
            {k: (big.clone() if k[0] == b // U else torch.full((n * 128, 8), -7.0)) for k in fk._keys()},
            "bf16",
            "rm",
        )  # (valid on the user's mesh row only)
        return store_api.ContiguousRows(t, ls)

    rows_d = {
        L: fk._dev(
            [1, 1, 128, 512],
            {k: (recs[L].clone() if k[0] == b // U else torch.full((128, 8), -7.0)) for k in fk._keys()},
            "bf16",
            "rm",
        )
        for L in layers
    }
    st.bind(b, None, h, h + 1024, tag="x")
    wa, wb = {L: _LoadWin(fk) for L in layers}, {L: _LoadWin(fk) for L in layers}
    store_api.load_window_carry(wa, layers, h, st, rows=rows_d)
    fk.calls.clear()
    assert store_api.load_window_carry(wb, layers, h, st, rows=contiguous(order, nl)) == len(layers)
    kinds = [c[0] for c in fk.calls]
    assert [k for k in kinds if k in ("copy_multi", "copy_offs", "paged_gather_rows")] == ["copy_multi"], kinds
    assert kinds.count("h2d") == 1, kinds
    assert all(w.loads == [h] for w in wb.values())
    for L in layers:
        for k in wa[L].ring.t.d:
            assert torch.equal(wa[L].ring.t.d[k], wb[L].ring.t.d[k]), (L, k)
        got = wb[L].ring.t.d[(0, 0)].reshape(192, 8)
        for i, p in enumerate(range(h - 128, h)):
            assert torch.equal(got[p % 192], recs[L][i]), (L, p)
    with pytest.raises(ValueError, match="without halo rows for layers"):
        store_api.load_window_carry({L: _LoadWin(fk) for L in layers}, layers, h, st, rows=contiguous(order[1:], nl))
    with pytest.raises(AssertionError, match="must be"):
        store_api.load_window_carry({L: _LoadWin(fk) for L in layers}, layers, h, st, rows=contiguous(order, nl + 1))
    monkeypatch.setenv("PONE_STORE_LOAD_BATCH", "0")
    with pytest.raises(ValueError, match="need PONE_STORE_LOAD_BATCH"):
        store_api.load_window_carry({L: _LoadWin(fk) for L in layers}, layers, h, st, rows=contiguous(order, nl))
    st.finish()


def test_switch_halos_dropped_at_a_fresh_bind(fk, monkeypatch):
    """wire review 12-03: a user's switch halos belong to its live request only: a fresh bind (write_from 0) of that user id drops them
    (another request resuming at the same h must not load them); a bind at h > 0 (the suspended request resuming) keeps them; drop(user)
    touches no other user"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    _stub_p_window(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_offs", _fake_copy_offs(fk))
    monkeypatch.setenv("PONE_STORE_SWITCH_HALO", "1")
    d = _dmodel(fk, 2, True, R=288)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    sh = PV.SwitchHalos(st, layers=[0, 7], users=8)
    st.attach_switch_halos(sh)
    h = 2048
    for u in (5, 6):
        st.bind(u, None, 0, h, tag=f"rq{u}")
        st.put_carry(7, _rep(fk, _carry_rows(7, h, "natural"), [1, 1, 128, 512]), h)
        st.finish()
    assert sh.holds(5, 7, h, "rq5") and sh.holds(6, 7, h, "rq6")
    st.bind(5, None, h, h + 1024, tag="rq5")  # (the suspended request resuming: kept)
    assert sh.holds(5, 7, h, "rq5")
    st.finish()
    st.bind(5, None, 0, 4096, tag="rq9")  # (a fresh request of user 5: dropped; user 6 untouched)
    assert not sh.holds(5, 7, h, "rq5") and sh.held_at(5, 7) is None and sh.holds(6, 7, h, "rq6")
    st.finish()
    sh.drop(6)
    assert not sh.held


@pytest.mark.parametrize("head_pos", [1024, 2560])
def test_ids_data_op_set_is_position_independent(fk, monkeypatch, head_pos):
    """wire g3e (12-03): a captured chunk replays its op set; under PONE_STORE_IDS_DATA=1 every chunk of a request must issue the SAME
    store ops (kinds + counts) wherever it sits (before, across, past the head region's end), with only id DATA differing; the
    k_head rows end right (a past-head chunk's head write is all SKIP)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "1")
    U, b, S = 2, 5, 1024
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=head_pos)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    store_api.install(st)
    n_tok = 6 * S
    st.bind(b, None, 0, n_tok)
    per_chunk = []
    for lo in range(0, n_tok, S):
        fk.calls.clear()
        st.chunk(lo, lo + S, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            for kind, rows, w in (
                ("latents", _lat_rows(L, lo, lo + S, S, r), 512),
                ("keys", _key_rows(L, lo, lo + S, S, r), 128),
            ):
                t = _rep(fk, rows, [1, 1, S // r, w])
                store_api.publish((kind, L), t, lo, lo + S)
                fk.deallocate(t)
        per_chunk.append(sorted(c[0] for c in fk.calls))
    st.finish()
    assert all(x == per_chunk[0] for x in per_chunk), [len(x) for x in per_chunk]
    mrow, u = b // U, b % U
    for L, ix in d.index_owner.items():
        if ix.k_head is None:
            continue
        r = ix.ratio
        NH = int(ix.n_head)
        want = torch.cat([_key_rows(L, lo, lo + S, S, r)[: S // r] for lo in range(0, n_tok, S)])[:NH]
        got = ix.k_head.d[(mrow, 0)][u, 0, :NH]
        assert torch.equal(got, want), (L, "k_head rows wrong")


# ==================================================================================================== pone wire pb2: view appends under P's chunk traces
def _views_traced_pass(fk, monkeypatch, S, n_tok, traced, stale=False):
    """One request through a store with both Phase B read views attached (KVCache + BlockKeyCache, PONE_STORE_IDS_DATA=1). ``traced``:
    the views' appends under P's chunk traces, emulated: the first cont chunk is a capture (its views' device calls recorded with
    the id buffers and runtime args a trace bakes; no h2d may happen inside it), the later full cont chunks are replays (append
    never runs: the recorded calls re-run on the current chunk's rows; the store's own writes eager), the partial last chunk
    eager. ``stale``: the replays skip the views' prepare (the lazy refresh before the fix: their tables keep the captured ids).
    -> (views {name: {chip: tensor}}, h2d calls inside the chunks' writes, (captures, replays))"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    kxm = sys.modules["models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy"]
    U, b = 2, 5
    d = _dmodel(fk, U, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kvc, kb = PV.KVCache(st), PV.BlockKeyCache(st, S, 8192)
    kvc.warm()
    kb.warm()
    st.attach_kv_cache(kvc)
    st.attach_key_block(kb)
    src = {}
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        src[("latents", L)] = _rep(fk, torch.zeros(S // r, 8), [1, 1, S // r, 512])
        src[("keys", L)] = _rep(fk, torch.zeros(S // r, 128), [1, 1, S // r, 128])
    views = {id(t): ("kv", L) for L, t in kvc.buf.items()} | {id(t): ("kb", L) for L, t in kb.buf.items()}
    lut0, rcr0 = PS.scatter_lut, kxm.row_copy_raw
    app0 = {"kv": kvc.append, "kb": kb.append}
    prep0 = {"kv": kvc.prepare, "kb": kb.prepare}
    rec, h2d_in_writes, n_cap, n_rep = {}, 0, 0, 0

    def recorder(fn):
        def call(dst, src_t, *a, **k):
            v = views.get(id(dst))
            if v is not None:
                rec[v] = (fn, dst, a, dict(k))
            return fn(dst, src_t, *a, **k)

        return call

    def replayed(kind):
        def app(layer, t, *_a, **_k):  # (a replay: the captured call, this chunk's rows; no host logic)
            fn, dst, a, k = rec[(kind, int(layer))]
            fn(dst, t, *a, **k)

        return app

    store_api.install(st)
    st.bind(b, None, 0, n_tok)
    for lo in range(0, n_tok, S):
        hi = min(lo + S, n_tok)
        full_cont = traced and lo > 0 and hi == lo + S and hi < n_tok
        mode = ("replay" if rec else "capture") if full_cont else "eager"
        if mode == "replay" and stale:
            monkeypatch.setattr(kvc, "prepare", lambda *a: None)
            monkeypatch.setattr(kb, "prepare", lambda *a: None)
        st.chunk(lo, hi, S)
        monkeypatch.setattr(kvc, "prepare", prep0["kv"])
        monkeypatch.setattr(kb, "prepare", prep0["kb"])
        for (kind, L), t in src.items():  # (P's compressor output for this chunk: new contents, same buffers)
            r = PS.SRC_RATIO[L]
            x = _lat_rows(L, lo, hi, S, r) if kind == "latents" else _key_rows(L, lo, hi, S, r)
            for k in t.d:
                t.d[k].copy_(x)
        if mode == "capture":
            monkeypatch.setattr(PS, "scatter_lut", recorder(lut0))
            monkeypatch.setattr(kxm, "row_copy_raw", recorder(rcr0))
        if mode == "replay":
            monkeypatch.setattr(kvc, "append", replayed("kv"))
            monkeypatch.setattr(kb, "append", replayed("kb"))
        n0 = sum(1 for c in fk.calls if c[0] == "h2d")
        for (kind, L), t in src.items():
            assert store_api.publish((kind, L), t, lo, hi)
        h2d_in_writes += sum(1 for c in fk.calls if c[0] == "h2d") - n0
        monkeypatch.setattr(PS, "scatter_lut", lut0)
        monkeypatch.setattr(kxm, "row_copy_raw", rcr0)
        monkeypatch.setattr(kvc, "append", app0["kv"])
        monkeypatch.setattr(kb, "append", app0["kb"])
        n_cap += mode == "capture"
        n_rep += mode == "replay"
        if mode == "capture":
            assert sorted(rec) == sorted(set(views.values())), sorted(rec)
    st.finish()
    store_api.install(None)
    out = {f"kv{L}": t.d for L, t in kvc.buf.items()} | {f"kb{L}": t.d for L, t in kb.buf.items()}
    out = {nm: {k: v.clone() for k, v in dd.items()} for nm, dd in out.items()}
    return out, h2d_in_writes, (n_cap, n_rep)


@pytest.mark.parametrize("arm", ["fixed", "stale"])
def test_view_appends_trace_safe(fk, monkeypatch, arm):
    """pone wire pb2 [M .32: TT_FATAL "Writes are not supported during trace capture", p_views._data_ids inside P's first chunk
    capture]: with the Phase B views attached, the store's chunk() makes the views' append id tables current (prepare), so
      - no h2d inside any chunk's writes (eager or captured);
      - a replay (append never runs) reads this chunk's ids: traced views == eager views;
      - stale (the replays' tables left at the captured chunk's ids, as the lazy refresh did): the views differ (the check bites);
      - an append whose table is not current fails loudly."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "1")
    monkeypatch.setenv("PONE_STORE_KEY_IDS", "refresh")
    S, n_tok = 1024, 5 * 1024 + 640  # cold (eager), a cont capture, 3 cont replays, the partial last chunk (eager)
    ref, h2d_eager, _ = _views_traced_pass(fk, monkeypatch, S, n_tok, traced=False)
    got, h2d_traced, (n_cap, n_rep) = _views_traced_pass(fk, monkeypatch, S, n_tok, traced=True, stale=arm == "stale")
    assert (h2d_eager, h2d_traced) == (0, 0)
    assert (n_cap, n_rep) == (1, 3), (n_cap, n_rep)
    bad = _items_differ(ref, got)
    if arm == "stale":
        assert bad and all(nm.startswith(("kv", "kb")) for nm in bad), bad
        return
    assert not bad, bad
    # (an append whose table is not this chunk's: loud, never a silent upload)
    d = _dmodel(fk, 2, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kvc, kb = PV.KVCache(st), PV.BlockKeyCache(st, S, 8192)
    kvc.warm()
    kb.warm()
    st.attach_kv_cache(kvc)
    st.attach_key_block(kb)
    store_api.install(st)
    st.bind(5, None, 0, 4 * S)
    st.chunk(S, 2 * S, S)
    rows = _rep(fk, torch.zeros(S // 2, 8), [1, 1, S // 2, 512])
    with pytest.raises(AssertionError, match="not current"):
        kvc.append(2, rows, 2 * S // 2)
    tiles = fk._dev([1, 1, S // 2, 128], {k: torch.zeros(S // 2, 128) for k in fk._keys()}, "bfp8", "tile")
    with pytest.raises(AssertionError, match="not current"):
        kb.append(2, tiles, 2 * S // 2, S // 2)
    st.finish()
    store_api.install(None)


def _op_sig_request(fk, monkeypatch, st, src, persistent, lo0, n_tok, S, sigs, h2d_in_writes):
    """One request of the store bound at ``lo0`` (a resume when > 0: the views rebuilt at bind), chunks [lo0, n_tok) of size S. For
    every chunk P would replay (full, not the request's last), the store's DEVICE-OP SIGNATURE of its writes (each primitive, its
    scalar args, persistent tables by identity, temporaries by shape) under the key P's runtime gives it ((cold | cont, the store's
    chunk_plan)) appended to ``sigs[key]``; the h2d calls inside the writes counted into ``h2d_in_writes``."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    store_api.install(st)
    st.bind(5, None, lo0, n_tok)
    for lo in range(lo0, n_tok, S):
        hi = min(lo + S, n_tok)
        st.chunk(lo, hi, S)
        for (kind, L), t in src.items():
            r = PS.SRC_RATIO[L]
            x = _lat_rows(L, lo, hi, S, r) if kind == "latents" else _key_rows(L, lo, hi, S, r)
            for k in t.d:
                t.d[k].copy_(x)
        rec = []
        fk._opsig = rec
        try:
            for (kind, L), t in src.items():
                assert store_api.publish((kind, L), t, lo, hi)
        finally:
            fk._opsig = None
        h2d_in_writes.extend((lo, op) for op in rec if op[0] == "h2d")
        if hi == lo + S and hi < n_tok:
            plan = store_api.chunk_plan(lo)
            key = ("cold" if lo == 0 else "cont", plan)
            sigs.setdefault(key, []).append((lo0, lo, tuple(rec)))
    st.finish()
    store_api.install(None)


def _op_sig_setup(fk, monkeypatch, S, max_ctx, head_pos):
    """the store with BOTH Phase B views attached (KVCache + BlockKeyCache, their gathers / broadcast set), the device primitives
    wrapped to record into fk._opsig; the caller's persistent source rows (P's chunk outputs: same buffers, new contents)
    """
    import sys as _sys

    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    all_gather = _fake_views(fk, monkeypatch)
    d = _dmodel(fk, 2, True, num_pages=400, max_ctx=max_ctx, head_pos=head_pos)
    st = PS.PagedPStore(d, chunk_sizes=(S,))
    kvc, kb = PV.KVCache(st), PV.BlockKeyCache(st, S, max_ctx)
    kvc.set_broadcast(_fake_bcast_sp(fk))
    kb.set_gathers(lambda t: all_gather(t, 2, 1), _fake_bcast_sp(fk))
    kvc.warm()
    kb.warm()
    st.attach_kv_cache(kvc)
    st.attach_key_block(kb)
    src = {}
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        src[("latents", L)] = _rep(fk, torch.zeros(S // r, 8), [1, 1, S // r, 512])
        src[("keys", L)] = _rep(fk, torch.zeros(S // r, 128), [1, 1, S // r, 128])
    persistent = set(fk.live)
    fk._opsig = None

    def a(x):
        if isinstance(x, _T):
            return ("P", x.buf.uid) if x.buf.uid in persistent else ("T", tuple(x.shape), x.dtype, x.layout)
        if isinstance(x, (int, float, str, bool, type(None))):
            return x
        if isinstance(x, (tuple, list)):
            return tuple(a(y) for y in x)
        return type(x).__name__

    def wrap(name, fn):
        def w(*args, **kw):
            if fk._opsig is not None:
                fk._opsig.append((name, a(args), tuple(sorted((k, a(v)) for k, v in kw.items()))))
            return fn(*args, **kw)

        return w

    po = _sys.modules["models.demos.blackhole.deepseek_v41_flash.tt.paged_ops"]
    kx = _sys.modules["models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy"]
    f4 = _sys.modules["models.demos.blackhole.deepseek_v41_flash.tt.pf_fp4"]
    monkeypatch.setattr(po, "paged_scatter_rows", wrap("paged_scatter_rows", po.paged_scatter_rows))
    monkeypatch.setattr(kx, "row_copy_raw", wrap("row_copy_raw", kx.row_copy_raw))
    monkeypatch.setattr(f4, "fp4_fused", wrap("fp4_fused", f4.fp4_fused))
    monkeypatch.setattr(PS, "scatter_lut", wrap("scatter_lut", PS.scatter_lut))
    for nm in ("embedding", "reshape", "to_layout", "typecast", "copy_host_to_device_tensor", "concat", "slice"):
        if hasattr(fk, nm):
            monkeypatch.setattr(fk, nm, wrap("h2d" if nm == "copy_host_to_device_tensor" else nm, getattr(fk, nm)))
    return st, src, persistent


@pytest.mark.parametrize("ids_data", ["1", "0"])
@pytest.mark.parametrize("S", [1024, 2048])
def test_views_op_signature_constant_per_trace_key(fk, monkeypatch, S, ids_data):
    """perf-trace §11, wire's 16:00Z ask (pb2): with BOTH Phase B views attached (KVCache + BlockKeyCache), PONE_STORE_IDS_DATA=1,
    every chunk P would replay issues, for its trace key, exactly the device ops (and scalar args, and persistent tables) of the
    key's first chunk, and no h2d inside its writes, across: a cold chunk, continued chunks before / across / past the head slab's
    end, a request RESUMED at h (bound at h: the views rebuilt at bind), the partial last chunks (eager, not keyed). So a capture of
    the first chunk of a key replays every later one exactly (its per-chunk inputs are the tables chunk() rewrote). With IDS_DATA=0
    the views' appends take the chunk's start as a host base offset: chunk_plan is None (eager), and the signature would vary.
    """
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_KEY_IDS", "refresh")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", ids_data)
    head_pos = 2 * S  # (the head slab ends inside the third chunk for ratio 2 and ratio 1)
    n_tok, h = 6 * S + 640, 3 * S
    st, src, persistent = _op_sig_setup(fk, monkeypatch, S, 8 * S, head_pos)
    sigs, h2d = {}, []
    _op_sig_request(fk, monkeypatch, st, src, persistent, 0, n_tok, S, sigs, h2d)  # (A: cold, cont x 5, partial)
    _op_sig_request(
        fk, monkeypatch, st, src, persistent, h, n_tok, S, sigs, h2d
    )  # (B: resumed at h, cont x 3, partial)
    if (
        ids_data == "0"
    ):  # (the control: host base offsets -> no chunk traceable, and the ops do vary by chunk: the check bites)
        assert {k[1] for k in sigs} == {None}, list(sigs)
        lst = sigs[("cont", None)]
        assert any(sg != lst[0][2] for _, _, sg in lst[1:])
        return
    assert not h2d, h2d[:4]
    assert None not in {k[1] for k in sigs}, "IDS_DATA=1: every keyed chunk traceable"
    assert sorted(k[0] for k in sigs) == ["cold", "cont"], list(
        sigs
    )  # (one cont class: the head end and the resume do not split it)
    for key, lst in sigs.items():
        first = lst[0][2]
        assert first, key
        for lo0, lo, sg in lst[1:]:
            assert sg == first, (
                key,
                "chunk",
                lo,
                "of the request from",
                lo0,
                [x for x in zip(first, sg) if x[0] != x[1]][:2],
            )
    assert len(sigs[next(k for k in sigs if k[0] == "cont")]) == 5 + 3  # (A's 5 keyed cont chunks + B's 3)
    # IDS_DATA=0 with the views attached: not traceable (the appends' base offsets are host values)
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "0")
    store_api.install(st)
    st.bind(5, None, 0, n_tok)
    st.chunk(S, 2 * S, S)
    assert store_api.chunk_plan(S) is None
    st.finish()
    store_api.install(None)


# ==================================================================================================== PONE_STORE_VIEW_PREFIX (wire 12-03)
def _tok_rows(keys, L, lo, hi, S, r, w, salt=0):
    """a chunk's rows as a function of its TOKENS (equal tokens, the same computation -> equal rows; ``salt``: another computation of
    the same tokens, e.g. another chunk grid: other bytes). Entry e from the tokens [e r, e r + r); rows past the groups zero.
    """
    x = torch.zeros(S // r, w)
    nv = hi // r - lo // r
    e = torch.arange(lo // r, lo // r + nv)
    t = sum(keys[e * r + j] * (j + 1) for j in range(r))
    x[:nv] = ((t[:, None] * 31 + L * 7 + salt * 13 + torch.arange(w)[None, :]) % 61 - 30).float() / 4
    return x


def _vp_store(fk, monkeypatch, batch, grids=(1024,)):
    """a store with both Phase B read views (KVCache, a BlockKeyCache a grid), gathers set, every rebuild program warmed"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.setenv("PONE_STORE_KEYS", "bf16")
    monkeypatch.setenv("PONE_STORE_IDS_DATA", "1")
    monkeypatch.setenv("PONE_STORE_REBUILD_BATCH", batch)
    all_gather = _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_runs", _fake_copy_runs(fk))
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    monkeypatch.setattr(PV.KVCache, "PIECE", 512)
    d = _dmodel(fk, 2, True, max_ctx=16384, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=tuple(sorted(set(grids) | {1024})))
    kvc = PV.KVCache(st)
    kvc.set_broadcast(_fake_bcast_sp(fk))
    kvc.warm()
    kvc.warm_rebuild()
    kvc.warm_rebuild_all()
    st.attach_kv_cache(kvc)
    kbs = {}
    for S_g in grids:
        kb = PV.BlockKeyCache(st, S_g, 16384, sizes=(S_g,))
        kb.set_gathers(lambda t: all_gather(t, 2, 1), _fake_bcast_sp(fk))
        kb.warm()
        kb.warm_rebuild()
        kb.warm_rebuild_all()
        st.attach_key_block(kb)
        kbs[S_g] = kb
    return st, kvc, kbs


def _vp_request(fk, st, user, keys, h, end, S, tag, src, salt=0, size=None, finish=True):
    """one request (or its part): bind at h with keys / src, chunks [h, end) with rows from its tokens, finish"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    store_api.install(st)
    st.bind(user, None, h, int(keys.shape[0]), tag=tag, size=size, keys=keys, src=src)
    for lo in range(h, end, S):
        hi = min(lo + S, end)
        st.chunk(lo, hi, S)
        for L in (2, 8, 14, 20):
            r = PS.SRC_RATIO[L]
            for kind, w in (("latents", 8), ("keys", 128)):
                t = _rep(
                    fk, _tok_rows(keys, L, lo, hi, S, r, w, salt), [1, 1, S // r, 512 if kind == "latents" else 128]
                )
                store_api.publish((kind, L), t, lo, hi)
                fk.deallocate(t)
    out = st.finish() if finish else None
    store_api.install(None)
    return out


def _vp_views(st, kvc, kb, h):
    """the views' rows of positions < h: KV entries, and the block cache's rows of each SP row's entries"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    out = {}
    for L in (2, 8, 14, 20):
        r = PS.SRC_RATIO[L]
        for k in kvc.view(L).d:
            out[("kv", L, k)] = kvc.view(L).d[k].reshape(-1, 8)[: h // r].clone()
        q, row = PV.block_rows(torch.arange(h // r), kb.S, ROWS, r)
        for k in kb.view(L).d:
            out[("kb", L, k)] = kb.view(L).d[k].reshape(-1, 128)[row[q == k[0]]].clone()
    return out


def _vp_full_rebuild(fk, monkeypatch, st, kvc, kb, user, keys, h, S, size=None):
    """the reference: the same binding with the prefix flag off (a full rebuild of [0, h)) -> the views' rows < h"""
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "0")
    for v in (kvc, kb):
        for L in v.buf:
            for k in v.view(L).d:
                v.view(L).d[k].fill_(SENT)
    st.bind(user, None, h, int(keys.shape[0]), size=size)
    st.finish()
    return _vp_views(st, kvc, kb, h)


def _vp_differ(a, b):
    return sorted(k for k in a if not torch.equal(a[k], b[k]))


def _keys(n, seed, prefix=None, p=0):
    k = torch.randint(5, 30000, (n,), generator=torch.Generator().manual_seed(seed), dtype=torch.int64)
    if prefix is not None:
        k[:p] = prefix[:p]
    return k


@pytest.mark.parametrize("batch", ["0", "1"])
def test_view_prefix_unpark_rebuilds_nothing(fk, monkeypatch, batch):
    """PONE_STORE_VIEW_PREFIX=1: a request parked at c (finish mid-prompt) and resumed at c with its own rid as src and the same keys
    rebuilds nothing (no gather, stats from == c), and its views then equal a cold run's"""
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    S, n, c = 1024, 6 * 1024 + 512, 4 * 1024
    st, kvc, kbs = _vp_store(fk, monkeypatch, batch)
    kb = kbs[1024]
    K = _keys(n, 1)
    _vp_request(fk, st, 5, K, 0, c, S, "x", "x")
    assert kvc.content.end == kb.content.end == c and kvc.content.rid == "x"
    fk.calls.clear()
    stats = _vp_request(fk, st, 5, K, c, n, S, "x", "x")
    assert not [x for x in fk.calls if x[0].startswith("gather_raw")], [
        x for x in fk.calls if x[0].startswith("gather")
    ]
    assert stats["rebuild_kv_from"] == stats["rebuild_keys_from"] == c == stats["rebuild_h"], stats
    got = _vp_views(st, kvc, kb, n)
    st2, kvc2, kbs2 = _vp_store(fk, monkeypatch, batch)
    _vp_request(fk, st2, 5, K, 0, n, S, "y", "y")
    assert not _vp_differ(got, _vp_views(st2, kvc2, kbs2[1024], n))


@pytest.mark.parametrize("batch", ["0", "1"])
@pytest.mark.parametrize("h", [4 * 1024, 5 * 1024 + 512])
def test_view_prefix_hit_from_the_views_request(fk, monkeypatch, batch, h):
    """an APC-hit resume at h whose prefix bytes are the views' request's (src == its rid), new suffix tokens: only [m, h) rebuilt (m = h
    floored to each view's unit: 512 for KV, 2048 for the 1024-grid block cache); the views == a full rebuild's"""
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    S, n = 1024, 7 * 1024
    st, kvc, kbs = _vp_store(fk, monkeypatch, batch)
    kb = kbs[1024]
    Kx = _keys(n, 1)
    _vp_request(fk, st, 5, Kx, 0, n, S, "x", "x")
    Kb = _keys(n + 1024, 2, Kx, h)
    stats = _vp_request(fk, st, 5, Kb, h, h, S, "b", "x")
    assert stats["rebuild_kv_from"] == h // 512 * 512 and stats["rebuild_keys_from"] == h // 2048 * 2048, stats
    assert kvc.content.rid == kb.content.rid == "b" and kvc.content.end == h
    got = _vp_views(st, kvc, kb, h)
    assert not _vp_differ(got, _vp_full_rebuild(fk, monkeypatch, st, kvc, kb, 5, Kb, h, S))


@pytest.mark.parametrize("salt", [0, 1])
def test_view_prefix_other_lineage(fk, monkeypatch, salt):
    """the views hold request x (user 5); a resume of user 6 at h whose bytes came from request y (the same tokens as x up to p, computed
    apart; salt 1: other bytes for the same tokens, as another chunk grid / other resume boundaries give): src != x -> m = 0, a full
    rebuild, == the reference whatever y's bytes (a keys-only match would keep x's rows of [0, p) and differ under salt 1: not offered)
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    S, n, p, h = 1024, 7 * 1024, 3 * 1024 + 256, 5 * 1024
    st, kvc, kbs = _vp_store(fk, monkeypatch, "1")
    kb = kbs[1024]
    Ky = _keys(n, 3)
    Kx = _keys(n, 1, Ky, p)
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    _vp_request(fk, st, 6, Ky, 0, n, S, "y", "y", salt=salt)  # (user 6's pool rows: y's)
    _vp_request(fk, st, 5, Kx, 0, n, S, "x", "x")  # (the views now hold x)
    Kb = _keys(n, 4, Ky, h)
    stats = _vp_request(fk, st, 6, Kb, h, h, S, "b", "y")
    assert stats["rebuild_kv_from"] == 0 and stats["rebuild_keys_from"] == 0, stats
    got = _vp_views(st, kvc, kb, h)
    assert not _vp_differ(got, _vp_full_rebuild(fk, monkeypatch, st, kvc, kb, 6, Kb, h, S)), salt
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "keys")
    with pytest.raises(AssertionError, match="0 [|] 1"):
        PV.view_prefix_mode()


def test_view_prefix_descriptor_follows_chunks_not_writes(fk, monkeypatch):
    """the content advances in the store's chunk() (it runs before a trace replay too; the writes do not), committed at the next chunk()
    or finish(); abort() drops the last chunk (it may not have run); a fresh bind resets it; with the flag off nothing is tracked; a
    failed rebuild at bind leaves no content; the per-size caches keep their own"""
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    S = 1024
    st, kvc, kbs = _vp_store(fk, monkeypatch, "1", grids=(1024, 5120))
    kb1, kb5 = kbs[1024], kbs[5120]
    K = _keys(6 * S, 1)
    store_api.install(st)
    st.bind(5, None, 0, 6 * S, tag="x", size=1024, keys=K, src="x")
    assert kvc.content.end == 0 and kb1.content.rid == "x" and kb5.content is None
    st.chunk(0, S, S)
    assert kvc.content.end == 0  # (pending until the next chunk / finish)
    st.chunk(S, 2 * S, S)
    assert kvc.content.end == S
    st.finish()
    assert kvc.content.end == kb1.content.end == 2 * S and kb5.content is None
    st.bind(5, None, 2 * S, 6 * S, tag="x", size=1024, keys=K, src="x")
    st.chunk(2 * S, 3 * S, S)
    st.chunk(3 * S, 4 * S, S)
    st.abort()
    assert kvc.content.end == kb1.content.end == 3 * S
    st.bind(5, None, 0, 6 * S, tag="z", size=1024, keys=K, src="z")  # (fresh: the views are z's from 0)
    assert kvc.content.end == 0 and kvc.content.rid == "z"
    st.finish()
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "0")
    st.bind(5, None, 0, 6 * S, tag="q", size=1024, keys=K, src="q")
    st.chunk(0, S, S)
    st.finish()
    assert kvc.content is None and kb1.content is None
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    st.bind(5, None, 0, 6 * S, tag="w", size=1024, keys=K, src="w")  # (the views hold w's [0, 2S))
    st.chunk(0, S, S)
    st.chunk(S, 2 * S, S)
    st.finish()
    assert kvc.content.end == kb1.content.end == 2 * S
    monkeypatch.setattr(kb1, "rebuild_all", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(
        RuntimeError, match="boom"
    ):  # (w resumed at 4S: KV rebuilt [2S, 4S), then the keys' rebuild fails)
        st.bind(5, None, 4 * S, 6 * S, tag="w", size=1024, keys=K, src="w")
    assert st.binding is None and kvc.content is None and kb1.content is None
    store_api.install(None)
