# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 (chunked visibility), CPU only: the REAL ``QsaPrefill`` rows pipeline (``prepare`` -> ``steps()["rows_attention"]`` -> ``_rows_tables / _rows_index / _rows_body / _rows_query``) run on a torch-backed
stand-in for ``ttnn`` that enforces the shape / dtype / layout contracts of the ops it replaces (the C++ validations of ``sparse_sdpa``, ``indexer_score_dsa``, ``topk_large_indices``, ``gather``).

The stand-in ops do the arithmetic the device ops do (shifts, and, add, gather, repeat_interleave, concat ...); the indexer scores are a fixed random matrix with the causal -inf mask and TRAP values past ``kv_len``,
``sparse_sdpa`` is the float32 softmax over the rows an index row names (contract: contiguous sentinels, >= 1 valid key, in-bounds).  The expected attention is computed independently from the SAME scores through
the composite's token set (``qsa_rows.composite_positions``: selected complete blocks + the open block's tail, causal) over the pool, never through the rows.  What this proves: shapes and slicing of the sub-blocks,
q = [0 | Q], static lane base, paged page-table gather, tail rows, the dense / sparse split, kv_len / chunk_start per block, tables built once per chunk and freed, no leak, no double free.
What it cannot prove: the device kernels themselves (ttsim rung / silicon window).
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

os.environ.pop("TT_VISIBLE_DEVICES", None)

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qp_mod  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import PrepStore, QsaPrefill  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages  # noqa: E402

CTX, HD, QH, IH, IDM = (
    2560,
    64,
    8,
    4,
    128,
)  # a pool of 2560 rows (block_rows 672), head_dim 64 (the pipeline is generic in it), 8 live heads
SENT = 0xFFFFFFFF
U32, F32, BF16 = ttnn.uint32, ttnn.float32, ttnn.bfloat16
RMX, TLX = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT


# ---------------------------------------------------------------------------------------------------------------------------- the stand-in
class FT:
    """A device tensor: a torch value (int64 for u32, float32 otherwise) + dtype + layout; ``freed`` is checked on every use and on every free."""

    def __init__(self, x, dtype, layout, reg):
        self.x, self.dtype, self.layout, self.freed = x, dtype, layout, False
        reg.append(self)

    @property
    def shape(self):
        return tuple(self.x.shape)


class Fake:
    """The op set of the rows path.  ``self.live`` = tensors not freed yet."""

    def __init__(self, scores, trap=1e6):
        self.reg, self.scores, self.trap, self.calls = [], scores, trap, []
        self.stage_ref, self.gathers = (
            None,
            [],
        )  # IDX: the lane's index rows the staging slab must equal / the G1 gather calls

    @property
    def live(self):
        return [t for t in self.reg if not t.freed]

    def mk(self, x, dtype, layout):
        return FT(x, dtype, layout, self.reg)

    def use(self, *ts):
        for t in ts:
            assert not t.freed, "use after free"

    # ---- ttnn.* ----
    def from_torch(self, x, dtype=None, layout=None, **_):
        v = x.to(torch.int64) if dtype == U32 else x.float()
        return self.mk(v.clone(), dtype, layout)

    def deallocate(self, t):
        assert not t.freed, "double free"
        t.freed = True

    def concat(self, ts, dim=0, memory_config=None):
        self.use(*ts)
        assert len({(t.dtype, t.layout) for t in ts}) == 1, "concat of mixed dtype / layout"
        return self.mk(torch.cat([t.x for t in ts], dim=dim), ts[0].dtype, ts[0].layout)

    def to_layout(self, x, layout, memory_config=None):
        self.use(x)
        if layout == TLX:
            assert x.shape[-1] % 32 == 0 and x.shape[-2] % 32 == 0, f"tilize of {x.shape}"
        return self.mk(x.x.clone(), x.dtype, layout)

    def pad(self, x, padding, value, memory_config=None):
        self.use(x)
        assert x.layout == RMX
        out = x.x
        for d, (lo, hi) in enumerate(padding):
            if lo or hi:
                shp = list(out.shape)
                shp[d] = lo
                a = torch.full(shp, value, dtype=out.dtype)
                shp[d] = hi
                b = torch.full(shp, value, dtype=out.dtype)
                out = torch.cat([a, out, b], dim=d)
        return self.mk(out, x.dtype, x.layout)

    def slice(self, x, starts, ends, memory_config=None):
        self.use(x)
        if x.layout == TLX:
            for d in (-2, -1):
                assert starts[d] % 32 == 0 and (
                    ends[d] % 32 == 0 or ends[d] == x.shape[d]
                ), f"unaligned tile slice {starts} {ends}"
        sl = tuple(slice(a, b) for a, b in zip(starts, ends))
        return self.mk(x.x[sl].clone(), x.dtype, x.layout)

    def _int(self, x):
        self.use(x)
        assert x.dtype == U32 and x.layout == RMX, f"integer op on {x.dtype} {x.layout}"

    def bitwise_left_shift(self, x, k, memory_config=None):
        self._int(x)
        return self.mk((x.x << k) & SENT, U32, RMX)

    def bitwise_right_shift(self, x, k, memory_config=None):
        self._int(x)
        return self.mk(x.x >> k, U32, RMX)  # uint32: logical shift

    def bitwise_and(self, x, k, memory_config=None):
        self._int(x)
        return self.mk(x.x & k, U32, RMX)

    def add(self, a, b, memory_config=None, fast_and_approximate_mode=None):
        self.use(a, b)
        assert (a.dtype, a.layout) == (b.dtype, b.layout) and a.shape == b.shape, f"add {a.shape} {b.shape}"
        return self.mk((a.x + b.x) & SENT if a.dtype == U32 else a.x + b.x, a.dtype, a.layout)

    def repeat_interleave(self, x, repeats, dim, memory_config=None):
        self.use(x)
        assert x.layout == RMX
        return self.mk(torch.repeat_interleave(x.x, repeats, dim=dim), x.dtype, x.layout)

    def gather(self, inp, dim, index, memory_config=None):
        self.use(inp, index)
        assert inp.dtype == F32 and index.dtype == U32 and inp.layout == index.layout == RMX
        assert (
            inp.shape[:dim] == index.shape[:dim] and inp.shape[dim + 1 :] == index.shape[dim + 1 :]
        ), f"gather {inp.shape} {index.shape}"
        assert int(index.x.max()) < inp.shape[dim], "gather index out of range"
        return self.mk(torch.gather(inp.x, dim, index.x), F32, RMX)

    def typecast(self, x, dtype, memory_config=None):
        self.use(x)
        assert x.dtype == F32 and dtype == U32 and bool((x.x == x.x.round()).all()) and bool((x.x >= 0).all())
        return self.mk(x.x.to(torch.int64), U32, x.layout)

    def zeros(self, shape, dtype=None, layout=None, device=None, memory_config=None):
        return self.mk(torch.zeros(*shape), dtype, layout)

    def idx_page_gather(self, pool, tab, out):
        """``qsa_q4.idx_page_gather``: out page j = pool page tab[j] (the host rule ``idx_pool.gather_stage``)."""
        self.use(pool, tab, out)
        assert tab.dtype == U32 and tab.layout == RMX and tab.shape[:3] == (1, 1, 1) and tab.shape[3] % 16 == 0
        assert out.dtype == BF16 and out.layout == TLX and out.shape[:2] == (1, 1) and out.shape[2] % 32 == 0
        npg = out.shape[2] // 32
        assert tab.shape[3] >= npg
        self.gathers.append((npg, tab.x[0, 0, 0, :npg].tolist()))
        for j in range(npg):
            out.x[0, 0, 32 * j : 32 * j + 32] = pool.x[int(tab.x[0, 0, 0, j]), 0]

    # ---- ttnn.experimental.* ----
    def indexer_score_dsa(
        self,
        iq,
        idx_cache,
        gate,
        *,
        chunk_start_idx,
        key_compression_ratio,
        kv_len,
        cache_batch_idx,
        compute_kernel_config=None,
        **_,
    ):
        self.use(iq, gate)
        ih, n = iq.shape[1], iq.shape[2]
        if isinstance(idx_cache, FT):  # IDX: the dense staging slab [1,1,W,128] of the lane's pages, no slot index
            self.use(idx_cache)
            assert cache_batch_idx is None and idx_cache.layout == TLX and idx_cache.dtype == BF16
            assert idx_cache.shape[:2] == (1, 1) and idx_cache.shape[3] == IDM and idx_cache.shape[2] % 32 == 0
            w = idx_cache.shape[2]
            assert torch.equal(
                idx_cache.x[0, 0, :kv_len], self.stage_ref[:kv_len]
            ), "the staging slab is not the lane's index rows"
        else:
            w = idx_cache.block_rows
        tag = iq.x[
            0, :, :, 0
        ]  # the test tags every index-query row with its absolute position (``Setup.run``): the rows handed to the op must be the ones it scores
        assert (
            tag == (chunk_start_idx + torch.arange(n)).float()
        ).all(), "the index queries are not the rows of chunk_start .. chunk_start + n"
        assert iq.shape == (1, IH, n, IDM) and iq.layout == TLX and n % 32 == 0
        assert gate.shape == (1, 1, n, IH) and gate.layout == TLX
        assert chunk_start_idx % 32 == 0 and kv_len % 32 == 0 and 0 < kv_len <= w, (chunk_start_idx, kv_len, w)
        assert chunk_start_idx < kv_len * key_compression_ratio, "nothing would be scored"
        if not isinstance(idx_cache, FT):
            assert 0 <= cache_batch_idx < idx_cache.users
        self.calls.append(("score", chunk_start_idx, n, kv_len, cache_batch_idx))
        pos = chunk_start_idx + torch.arange(n)
        s = self.scores[pos][:, :w]  # [n, w] fixed random
        blk = torch.arange(w).reshape(1, -1)
        out = torch.where(
            blk < ((pos + 1) // key_compression_ratio).reshape(-1, 1), s, torch.tensor(float("-inf"))
        )  # causal: complete blocks only
        out = torch.where(
            blk < kv_len, out, torch.full_like(out, self.trap)
        )  # past kv_len the op writes nothing: a trap value that would win any top-k
        return self.mk(out.reshape(1, 1, n, w), BF16, RMX)

    def topk_large_indices(self, sc, k, valid_length):
        self.use(sc)
        assert sc.layout == RMX and k % 16 == 0 and 0 < valid_length <= sc.shape[-1] and valid_length >= k
        v = sc.x[..., :valid_length]
        vals, ids = torch.topk(v, k, dim=-1)
        ids = torch.where(vals == float("-inf"), torch.full_like(ids, SENT), ids)
        return self.mk(ids.to(torch.int64), U32, RMX)

    # ---- ttnn.transformer.* ----
    def sparse_sdpa(
        self, q, kv, idx, v_dim, *, kv_format=None, scale, k_chunk_size, compute_kernel_config=None, attention_sink=None
    ):
        self.use(q, kv, idx)
        assert attention_sink is None, "the prefill passes no sink: the model has none"
        assert q.layout == idx.layout == RMX and idx.dtype == U32
        _, h, s_, kd = q.shape
        assert h % 32 == 0 and v_dim % 32 == 0 and 0 < v_dim <= kd and kd % 32 == 0
        assert idx.shape[:3] == (1, 1, s_) and idx.shape[3] % k_chunk_size == 0 and k_chunk_size % 32 == 0
        kvm = kv.x.reshape(-1, kv.shape[-1])
        assert kvm.shape[1] == kd, "q width must equal the kv row width"
        self.calls.append(("sdpa", s_, tuple(idx.shape)))
        out = torch.zeros(1, h, s_, v_dim)
        rows = idx.x[0, 0]
        for i in range(s_):
            r = rows[i]
            valid = r != SENT
            nv = int(valid.sum())
            assert nv >= 1 and bool(valid[:nv].all()), "sentinels must be a contiguous tail with >= 1 valid key"
            assert int(r[:nv].max()) < kvm.shape[0], "index row outside the pool"
            assert len(set(r[:nv].tolist())) == nv, "a key twice would double its softmax weight"
            k = kvm[r[:nv]]
            w = torch.softmax(scale * (q.x[0, :, i, :] @ k.T), dim=-1)
            out[0, :, i, :] = w @ k[:, :v_dim]
        return self.mk(out, BF16, RMX)


# ---------------------------------------------------------------------------------------------------------------------------- the layer under test
def make_pool(lanes, pages, seed):
    pool = PairPool(reserved_pages(lanes) + lanes * pages + 9, lanes, pages, reserved_pages(lanes))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(lanes):
        pool.reserve(lane, pages * PAGE)
    return pool


class Setup:
    def __init__(self, monkeypatch, *, paged, ksplit, sub, seed=0, store=None, rows=True, user=1, pk=None, pidx=False):
        g = torch.Generator().manual_seed(seed)
        self.block_rows = CTX // 4 + 32
        self.scores = torch.randn(CTX + 256, self.block_rows, generator=g)
        self.f = f = Fake(self.scores)
        for name in (
            "from_torch",
            "deallocate",
            "concat",
            "to_layout",
            "pad",
            "slice",
            "bitwise_left_shift",
            "bitwise_right_shift",
            "bitwise_and",
            "add",
            "repeat_interleave",
            "gather",
            "typecast",
        ):
            monkeypatch.setattr(ttnn, name, getattr(f, name))
        monkeypatch.setattr(ttnn, "Tensor", FT)
        monkeypatch.setattr(ttnn.experimental, "indexer_score_dsa", f.indexer_score_dsa, raising=False)
        monkeypatch.setattr(ttnn.experimental, "topk_large_indices", f.topk_large_indices, raising=False)
        monkeypatch.setattr(ttnn.transformer, "sparse_sdpa", f.sparse_sdpa)
        monkeypatch.delenv(qp_mod.ROWS_SUB_ENV, raising=False)
        self.paged, self.user, self.users = paged, user, 2
        self.kv_cols = 2 * HD + (32 if ksplit else 0)
        self.pk = pk
        if paged and pk is not None:  # a model-level PagedKV (IDX tests): the lane's pages are pair 0's
            self.pool, self.rm = pk.pools[0], pk.rowmaps[0]
            pool_rows = self.pool.n_pages * PAGE
        elif paged:
            self.pool = make_pool(self.users, CTX // PAGE, seed + 1)
            self.rm = PagedRows(self.pool, CTX)
            pool_rows = self.pool.n_pages * PAGE
        else:
            self.pool, self.rm, pool_rows = None, None, self.users * CTX
        self.kvm = torch.randn(pool_rows, self.kv_cols, generator=g)
        self.kv_flat = f.mk(self.kvm.clone(), BF16, RMX)
        q = object.__new__(QsaPrefill)
        q.s = SimpleNamespace(
            ctx=CTX, ratio=4, topk=512, block_rows=self.block_rows, idx_heads=IH, idx_dim=IDM, q_heads=QH, head_dim=HD,
            rope=16, hidden=64, proj_width=64, rm=SimpleNamespace(paged=paged),
        )  # fmt: skip
        q.layout = SimpleNamespace(fmt="bf16")
        q.chain = SimpleNamespace(
            kv_flat=self.kv_flat, ckc_sdpa=None, idx=SimpleNamespace(block_rows=self.block_rows, users=self.users)
        )
        q.dev, q.sparse, q.sdpa_chunk, q.expand = "dev", True, 256, "repeat"
        q.rows, q.sub_rows, q.kv_cols = rows, sub, self.kv_cols
        q.cos = q.sin = torch.zeros(CTX + 256, 16)
        q._store = store if store is not None else PrepStore()
        q._prep, q._expm = q._store.prep, q._store.expm
        q._store.claim(q._sig(), q.cos, q.sin)
        q.rm, q.rowmaps, q.tap, q.dbg, q.t, q.idx_kw, q.ckc_idx = self.rm, None, (), {}, {}, {}, None
        self.q = q
        if (
            pidx
        ):  # IDX: ``chain.idx`` is the page pool; the lane's rows sit on ITS pages (every other page holds other rows)
            assert pk is not None
            self.px = paged_idx.PagedIdx(pk)
            self.px.table = None  # one device: pair 0
            q.rowmaps = pk.rowmaps
            keys = torch.randn(CTX // 4, IDM, generator=g).bfloat16().float()
            pool_x = torch.randn(pk.n_pages, 1, 32, IDM, generator=g).bfloat16().float()
            for j, page in enumerate(self.px.lane_pages(0, user)):
                pool_x[int(page), 0] = keys[32 * j : 32 * j + 32]
            f.stage_ref = keys
            q.chain.idx, q.chain.idx_flat, q.chain.pidx = f.mk(pool_x, BF16, TLX), None, self.px
            monkeypatch.setattr(ttnn, "zeros", f.zeros)
            monkeypatch.setattr(qsa_q4, "idx_page_gather", f.idx_page_gather)

    def row_of(self, pos):
        pos = np.asarray(pos)
        return self.rm.read_rows(self.user, pos) if self.paged else pos + self.user * CTX

    def run(self, p0, t, seed=5):
        """Seed the tensors the earlier steps leave (roped q, roped index query), run ``rows_attention`` -> (att [QH, tp, HD] float, q8r torch)."""
        q, f = self.q, self.f
        tp = q._pad_rows(t)
        g = torch.Generator().manual_seed(seed)
        q8 = torch.randn(1, QH, tp, HD, generator=g)
        steps = dict(q.steps(None, self.user, p0, t))
        iq = torch.randn(1, IH, tp, IDM, generator=g)
        iq[0, :, :, 0] = (p0 + torch.arange(tp)).float()  # the row's absolute position, exact in float32
        q.t.update(
            q8r=f.mk(q8.clone(), BF16, TLX),
            iqr=f.mk(iq, BF16, TLX),
            kr=f.mk(torch.zeros(1, 1, tp, HD), BF16, TLX),
            v=f.mk(torch.zeros(1, 1, tp, HD), BF16, TLX),
        )
        steps["rows_attention"]()
        att = q.t.pop("att")
        assert att.shape == (1, QH, tp, HD) and att.layout == TLX
        return att, q8[0], tp

    def expected(self, q8, p0, tp):
        """Independent attention from the same scores: the composite token set of every row over the pool."""
        scale = HD**-0.5
        out = torch.zeros(QH, tp, HD)
        for i in range(tp):
            p = p0 + i
            c = (p + 1) // 4
            chosen = torch.topk(self.scores[p, :c], min(512, c)).indices.tolist()
            pos = np.array(sorted(rw.composite_positions(p, chosen)))
            rows = torch.as_tensor(self.row_of(pos))
            k, v = self.kvm[rows][:, -HD:], self.kvm[rows][:, :HD]
            w = torch.softmax(scale * (q8[:, i, :] @ k.T), dim=-1)
            out[:, i, :] = w @ v
        return out


CASES = [
    (0, 2400, 256),
    (1024, 1344, 512),
    (2304, 200, 256),
    (2048, 500, 512),
]  # (p0, t, sub_rows): dense + sparse, dense start, all sparse, boundary start


# ---------------------------------------------------------------------------------------------------------------------------- the pipeline
@pytest.mark.parametrize("paged", [False, True], ids=["static", "paged"])
@pytest.mark.parametrize("ksplit", [False, True], ids=["plain", "ksplit"])
@pytest.mark.parametrize("p0,t,sub", CASES)
def test_rows_pipeline_equals_the_composite_token_set_attention(monkeypatch, paged, ksplit, p0, t, sub):
    S = Setup(monkeypatch, paged=paged, ksplit=ksplit, sub=sub, seed=p0 + t)
    baseline = [x for x in S.f.live]  # the pool tensor
    att, q8, tp = S.run(p0, t)
    got = att.x[0]
    want = S.expected(q8, p0, tp)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), float((got - want).abs().max())
    kinds = [c[0] for c in S.f.calls]
    plan = rw.plan_blocks(p0, tp, sub)
    assert kinds.count("sdpa") == len(plan) and kinds.count("score") == sum(not b.dense for b in plan)
    for c, b in zip([c for c in S.f.calls if c[0] == "score"], [b for b in plan if not b.dense]):
        assert c[1:] == (p0 + b.a, b.n, rw.score_rows(p0 + b.a, b.n, CTX), S.user)  # chunk_start, rows, kv_len, lane
    assert [c[2] for c in S.f.calls if c[0] == "sdpa"] == [(1, 1, b.n, rw.ROW_W) for b in plan]
    rows_alive = len(S.q._store.rows)
    S.q.free_rows()  # what Sp4Ops.end_chunk frees every chunk, whatever KEEP_PREP / P0 say
    assert rows_alive == 1 and not S.q._store.rows
    S.q.free_prepared()  # the position tables (cos / sin rows)
    assert [id(x) for x in S.f.live if x is not att] == [
        id(x) for x in baseline
    ]  # every transient and every table is gone (the q8r / iqr / kr / v the earlier steps left too)
    S.f.deallocate(att)


def test_the_expected_attention_is_not_dense_attention(monkeypatch):
    """Sanity of the oracle: above 2048 the selection drops tokens, so dense causal attention over the same pool differs (the test would pass for a dense implementation otherwise)."""
    S = Setup(monkeypatch, paged=False, ksplit=False, sub=256, seed=3)
    g = torch.Generator().manual_seed(9)
    q8 = torch.randn(QH, 256, HD, generator=g)
    p0 = 2304
    want = S.expected(q8, p0, 256)
    rows = torch.as_tensor(S.row_of(np.arange(p0 + 256)))
    dense = torch.zeros_like(want)
    for i in range(256):
        p = p0 + i
        r = rows[: p + 1]
        w = torch.softmax(HD**-0.5 * (q8[:, i] @ S.kvm[r][:, -HD:].T), dim=-1)
        dense[:, i] = w @ S.kvm[r][:, :HD]
    assert not torch.allclose(want, dense, atol=1e-3)


# ---------------------------------------------------------------------------------------------------------------------------- tables
def test_rows_chunk_builds_no_composite_table_and_layers_share_the_chunk_tables(monkeypatch):
    shared = PrepStore()
    a = Setup(monkeypatch, paged=False, ksplit=False, sub=256, store=shared)
    pr = a.q.prepare(0, 2400)
    assert pr["rows"] and not {"cmb", "zeros", "src", "cbcol", "mask", "lk", "kvl", "gate_w"} & set(
        pr
    )  # no [tp, lk] mask, no 12-bit block scatter
    n0 = len(a.f.reg)
    t1 = a.q._rows_tables(0, 2400, a.user, 2560)
    n1 = len(a.f.reg)
    t2 = a.q._rows_tables(0, 2400, a.user, 2560)  # the next QSA layer of the view
    assert t2 is t1 and len(a.f.reg) == n1 and (shared.rows_builds, shared.rows_hits) == (1, 1) and n1 > n0
    other = a.q._rows_tables(128, 2300, a.user, 2304)  # next chunk: its own tables
    assert other is not t1 and shared.rows_builds == 2
    a.q.free_prepared()
    assert not shared.rows and not shared.prep and all(x.freed for x in a.f.reg if x is not a.kv_flat)


def test_tables_of_a_chunk_are_bounded_and_have_the_documented_widths(monkeypatch):
    a = Setup(monkeypatch, paged=True, ksplit=True, sub=512)
    tb = a.q._rows_tables(0, 2400, a.user, 2560)
    assert [(b.a, b.n, b.dense) for b in tb["plan"]] == [(0, 512, True)] * 0 + [
        (0, 512, True),
        (512, 512, True),
        (1024, 512, True),
        (1536, 512, True),
        (2048, 512, False),
    ]
    assert tb["dense", 0].shape == (1, 1, 512, rw.ROW_W) and tb["tail", 2048].shape == (1, 1, 512, rw.TAIL)
    assert tb["q_zero", 512].shape == (1, QH, 512, a.kv_cols - HD) and tb["gate", 512].shape == (1, 1, 512, IH)
    assert tb["offs", 512].shape == (1, 1, 512, rw.BODY) and tb["pt", 512].shape == (
        1,
        1,
        512,
        32,
    )  # kv_len 640 -> 20 pages -> a tile of 32
    assert tb["pt", 512].dtype == F32 and tb["offs", 512].dtype == U32
    assert (
        tb["offs", 512].x[0, 0, 0, :8] == torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    ).all()  # paged: no lane base in the offsets (the gather supplies the page)


def test_static_offsets_carry_the_lane_base(monkeypatch):
    a = Setup(monkeypatch, paged=False, ksplit=False, sub=512, user=1)
    tb = a.q._rows_tables(0, 2400, 1, 2560)
    assert (
        tb["offs", 512].x[0, 0, 7, :6] == torch.tensor([CTX, CTX + 1, CTX + 2, CTX + 3, CTX, CTX + 1])
    ).all() and "pt" not in {k[0] for k in tb if isinstance(k, tuple)}


def test_the_row_map_wiring_is_checked(monkeypatch, expect_error):
    a = Setup(monkeypatch, paged=True, ksplit=False, sub=256)
    a.q.rm = None  # a paged pool with no row map: the rows would be the static slab's
    with expect_error(RuntimeError, "row map"):
        a.q._rows_tables(0, 2400, a.user, 2560)


def test_a_chunk_that_runs_past_the_pool_is_refused_on_the_host(monkeypatch, expect_error):
    a = Setup(monkeypatch, paged=False, ksplit=False, sub=32)
    with expect_error(ValueError, "runs past the pool"):
        a.q._rows_tables(2304, 224, a.user, 2560 + 64 + 0)  # sub-blocks of 32 rows up to position 2304 + 2624: past ctx
    assert not a.f.live or all(x is a.kv_flat for x in a.f.live)  # nothing was allocated before the refusal


def test_a_rows_chunk_must_start_on_a_tile(monkeypatch, expect_error):
    a = Setup(monkeypatch, paged=False, ksplit=False, sub=256)
    with expect_error(ValueError, "32-aligned"):
        a.q.prepare(2100, 300)


def test_chunk_violation_of_the_rows_path(monkeypatch):
    cv = qp_mod.chunk_violation
    monkeypatch.delenv(qp_mod.ROWS_SUB_ENV, raising=False)
    assert cv(0, 100_000, 131200, rows=True) is None  # no 12-bit block-id bound
    assert "do not fit" in cv(0, 100_000, 131200, rows=False)  # the composite
    assert cv(0, 1_000_000, 1048704, rows=True) is None
    assert "32-aligned" in cv(2100, 300, 16128, rows=True)
    assert cv(0, 2000, 16128, rows=True) is None  # dense chunk: nothing rows about it
    assert "exceed the pool" in cv(16000, 200, 16128, rows=True)
    assert (
        cv(12832, 3295, 16128, rows=True) is None
    )  # padded to 3328 rows: 1024-row sub-blocks, the last starts at 15904 < ctx
    monkeypatch.setenv(qp_mod.ROWS_SUB_ENV, "32")
    assert "runs past the pool" in cv(
        12832, 3295, 16128, rows=True
    )  # 32-row sub-blocks: the last starts at 16128 = ctx, nothing of the lane left to score
    monkeypatch.setenv(qp_mod.ROWS_SUB_ENV, "48")
    assert "multiple of 32" in cv(12832, 3295, 16128, rows=True)


def test_layers_with_other_rows_settings_must_not_share_a_store(monkeypatch, expect_error):
    shared = PrepStore()
    Setup(monkeypatch, paged=False, ksplit=False, sub=256, store=shared, rows=True)
    with expect_error(ValueError, "differ"):
        Setup(monkeypatch, paged=False, ksplit=False, sub=256, store=shared, rows=False)
    with expect_error(ValueError, "differ"):
        Setup(monkeypatch, paged=False, ksplit=False, sub=512, store=shared, rows=True)


# ---------------------------------------------------------------------------------------------------------------------------- the server hooks
def test_rows_kwargs_from_the_environment(monkeypatch, expect_error):
    monkeypatch.delenv(qp_mod.ROWS_ENV, raising=False)
    monkeypatch.delenv(qp_mod.ROWS_SUB_ENV, raising=False)
    assert (
        qp_mod.rows_kwargs(False) == {} and qp_mod.rows_kwargs(True) == {}
    )  # off by default: the shipped composite, KEEP_PREP irrelevant
    monkeypatch.setenv(qp_mod.ROWS_ENV, "1")
    assert qp_mod.rows_kwargs(False) == {"rows": True}
    monkeypatch.setenv(qp_mod.ROWS_SUB_ENV, "512")
    assert qp_mod.rows_kwargs(False) == {"rows": True, "sub_rows": 512}
    with expect_error(ValueError, "KEEP_PREP"):
        qp_mod.rows_kwargs(True)
    monkeypatch.setenv(qp_mod.ROWS_SUB_ENV, "40")
    with expect_error(ValueError, "multiple of 32"):
        qp_mod.rows_kwargs(False)
    monkeypatch.setenv(qp_mod.ROWS_ENV, "0")
    assert qp_mod.rows_kwargs(True) == {}


def test_end_chunk_frees_the_rows_tables_whatever_p0_and_keep_prep_say(monkeypatch, capsys):
    a = Setup(monkeypatch, paged=False, ksplit=False, sub=256)
    q2 = object.__new__(QsaPrefill)
    q2.__dict__.update(a.q.__dict__)  # the next QSA layer of the view: same store
    o = object.__new__(sp4_dev.Sp4Ops)
    o.layers, o.io = [SimpleNamespace(qp=a.q), SimpleNamespace(qp=q2)], None
    o.steady = sp4_dev.persist_guard.Steady(lambda: None)
    monkeypatch.setenv(sp4_dev.persist_guard.TRACE_ENV, "1")
    monkeypatch.setattr(sp4_dev.persist_guard, "trace", lambda what, io: None)
    monkeypatch.setenv(sp4_dev.P0_ENV, "0")
    monkeypatch.setenv(sp4_dev.KEEP_PREP_ENV, "1")
    a.q.prepare(0, 2400)
    a.q._rows_tables(0, 2400, a.user, 2560)
    q2._rows_tables(0, 2400, a.user, 2560)
    o.end_chunk(SimpleNamespace(chunk=SimpleNamespace(index=0)))
    assert "p4_rows chunk0 builds=1 hits=1 qsa_layers=2" in capsys.readouterr().out
    assert (
        not a.q._store.rows and a.q._store.prep
    )  # the request-bound tables are gone, the kept position tables are not
    assert (a.q._store.rows_builds, a.q._store.rows_hits) == (0, 0)  # counters reset per chunk


# ---------------------------------------------------------------------------------------------------------------------------- audit follow-ups (A-3, A-5)
def test_rows_tables_are_keyed_by_the_row_map(monkeypatch):
    """A new request on the same lane (same p0 / t / user, other pages) must not be served the previous request's tables, even if nobody freed them (the per-chunk free is the protection, the key is the second one)."""
    a = Setup(monkeypatch, paged=True, ksplit=False, sub=256)
    t1 = a.q._rows_tables(2304, 200, a.user, 224)
    a.q.rm = PagedRows(make_pool(a.users, CTX // PAGE, 99), CTX)  # other pages, same lane
    t2 = a.q._rows_tables(2304, 200, a.user, 224)
    assert t2 is not t1 and a.q._store.rows_builds == 2 and not torch.equal(t1["tail", 0].x, t2["tail", 0].x)


def test_the_pool_size_is_checked_on_every_rows_chunk(monkeypatch, expect_error):
    a = Setup(monkeypatch, paged=False, ksplit=False, sub=256)
    a.q.prepare(0, 2400)  # the fake pool is small: fine
    a.q.chain.kv_flat = SimpleNamespace(
        shape=(1, 1, (1 << 31) + 256, a.kv_cols)
    )  # 2**24 + 2 pages: the f32 page table cannot name them
    with expect_error(ValueError, "not representable"):
        a.q.prepare(128, 2300)  # another chunk: the first one's tables are cached


def test_admission_plans_the_engines_sdpa_chunk(monkeypatch):
    """A-2: ``chunk_violation`` (the server's admission replay) must plan the padded chunk with the chunk size the engine builds its layers with (QWEN4_PF_SDPA_CHUNK)."""
    seen = []
    orig = rw.plan_violation
    monkeypatch.setattr(rw, "plan_violation", lambda p0, tp, sub, ctx: (seen.append(tp), orig(p0, tp, sub, ctx))[1])
    monkeypatch.delenv("QWEN4_PF_SDPA_CHUNK", raising=False)
    assert qp_mod.engine_sdpa_chunk() == 256
    qp_mod.chunk_violation(4096, 70, 8320, rows=True)
    monkeypatch.setenv("QWEN4_PF_SDPA_CHUNK", "64")
    assert qp_mod.engine_sdpa_chunk() == 64
    qp_mod.chunk_violation(4096, 70, 8320, rows=True)
    assert seen == [96, 128]  # 70 rows pad to a tile (chunk 256) / to the 64-row SDPA chunk


# ---------------------------------------------------------------------------------------------------------------------------- IDX (QWEN4_PAGED_IDX): the rows path through the paged index pool
def mk_pk(seed):
    pk = PagedKV(2, 2, CTX, shuffle_seeds=(seed, seed + 1))
    for lane in range(4):
        pk.reserve(lane, CTX)
    return pk


@pytest.mark.parametrize("user", [0, 1])
@pytest.mark.parametrize("p0,t,sub", CASES)
def test_paged_idx_rows_equal_the_static_idx_rows(monkeypatch, p0, t, sub, user):
    """The same chunk through the static index slab and through the paged pool + staging slab (paged KV both times, same pages): identical attention, the composite token-set oracle holds, the scorer ran
    over the lane's own rows (the fake asserts the slab equals them), ONE gather per chunk (not per sub-block), no slot index, no leak.
    """
    seed, pk = p0 + t, mk_pk(p0 + t)
    off = Setup(monkeypatch, paged=True, ksplit=False, sub=sub, seed=seed, pk=pk, user=user)
    att0, q8, tp = off.run(p0, t)
    calls0, got0 = list(off.f.calls), att0.x.clone()
    on = Setup(monkeypatch, paged=True, ksplit=False, sub=sub, seed=seed, pk=pk, pidx=True, user=user)
    baseline = list(on.f.live)
    att1, q8b, tpb = on.run(p0, t)
    assert torch.equal(q8, q8b) and tp == tpb
    assert torch.equal(got0, att1.x), float((got0 - att1.x).abs().max())  # bit-equal attention
    assert torch.allclose(att1.x[0], on.expected(q8b, p0, tp), atol=1e-4, rtol=1e-4)
    assert [c[:4] for c in calls0 if c[0] == "score"] == [c[:4] for c in on.f.calls if c[0] == "score"]
    assert all(c[4] == user for c in calls0 if c[0] == "score")
    assert all(c[4] is None for c in on.f.calls if c[0] == "score")  # no slot index over the slab
    assert [c for c in calls0 if c[0] == "sdpa"] == [c for c in on.f.calls if c[0] == "sdpa"]
    sparse = [
        b for b in rw.plan_blocks(p0, tp, sub) if not b.dense
    ]  # a rows chunk always has sparse rows (the dense ones end below 2048)
    w = max(rw.score_rows(p0 + b.a, b.n, CTX) for b in sparse)
    assert len(on.f.gathers) == 1 and on.f.gathers[0][0] == -(-w // 32)
    assert on.f.gathers[0][1] == on.px.lane_pages(0, user)[: -(-w // 32)].tolist()  # the lane's pages in logical order
    on.q.free_rows()
    on.q.free_prepared()
    assert [id(x) for x in on.f.live if x is not att1] == [id(x) for x in baseline]  # the slab and the tables are gone
    on.f.deallocate(att1)


def test_paged_idx_topk_goes_through_the_seam(monkeypatch):
    seen = []
    orig = paged_idx.topk
    on = Setup(monkeypatch, paged=True, ksplit=False, sub=512, seed=4, pk=mk_pk(4), pidx=True)
    monkeypatch.setattr(paged_idx, "topk", lambda sc, k, **kw: (seen.append((k, kw)), orig(sc, k, **kw))[1])
    on.run(2048, 500)
    assert seen == [(512, {"valid_length": rw.score_rows(2048, 512, CTX)})]


def test_flag_off_rows_path_never_touches_the_paged_ops(monkeypatch):
    off = Setup(monkeypatch, paged=True, ksplit=False, sub=512, seed=4, pk=mk_pk(4))
    monkeypatch.setattr(paged_idx, "topk", lambda *a, **k: pytest.fail("seam on the static path"))
    monkeypatch.setattr(qsa_q4, "idx_page_gather", lambda *a, **k: pytest.fail("G1 on the static path"))
    off.run(2048, 500)
    assert off.q.pidx is None and all(c[4] == off.user for c in off.f.calls if c[0] == "score")
