# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P0 (D-441), CPU only: the QSA prefill position tables are ONE set per chunk shared by the QSA layers and freed when the chunk is done, the block -> token expansion is ``repeat_interleave``.

* the repeat expansion and the 0/1 expander matmul give the same per-token values (so the same final mask) -- torch, bf16;
* two layers sharing a ``PrepStore`` build the tables once, free them once; private stores (the old order) build twice; the recorded allocation bytes equal ``sparse_table_bytes``;
* the DRAM arithmetic: the old per-layer / request-end order at a 15999-token prompt (7.0 GB per chip) and at 32K (40 GB) vs the P0 per-chunk peak;
* the hooks: ``Sp4Backend.run_chunk`` calls ``end_chunk`` of the views that have it, ``Sp4Ops.end_chunk`` frees unless ``QWEN4_PF_P0=0`` / ``QWEN4_SP4_KEEP_PREP=1``.
"""

import os
from types import SimpleNamespace

import pytest
import torch

os.environ.pop("TT_VISIBLE_DEVICES", None)

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qp_mod  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver, sp4, sp4_dev  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import (  # noqa: E402
    BIG,
    PrepStore,
    QsaPrefill,
    sparse_mask_inputs,
    sparse_table_bytes,
)

CTX, LAYERS, GB = 16000, 10, 1e9
SIZES = {torch.bfloat16: 2, torch.float32: 4, torch.int32: 4, torch.int64: 8}


class FT:
    """A device tensor stand-in: the bytes a tile (or row-major) tensor of that shape / dtype occupies (logical, tile-padded)."""

    def __init__(self, x, layout, dtype):
        self.x, self.freed = x, 0
        shp = list(x.shape)
        if layout == ttnn.TILE_LAYOUT:
            shp[-2], shp[-1] = -(-shp[-2] // 32) * 32, -(-shp[-1] // 32) * 32
        n = 1
        for d in shp:
            n *= d
        self.nbytes = n * (4 if dtype == ttnn.uint32 else 2)


@pytest.fixture
def dev(monkeypatch):
    log = SimpleNamespace(alloc=[], freed=[])

    def from_torch(x, dtype=None, layout=None, **_):
        t = FT(x, layout, dtype)
        log.alloc.append(t)
        return t

    def dealloc(t):
        t.freed += 1
        log.freed.append(t)

    monkeypatch.setattr(ttnn, "from_torch", from_torch)
    monkeypatch.setattr(ttnn, "deallocate", dealloc)
    monkeypatch.setattr(ttnn, "Tensor", FT)  # free_prepared's isinstance
    for k in (sp4_dev.P0_ENV, sp4_dev.EXPAND_ENV, sp4_dev.KEEP_PREP_ENV):
        monkeypatch.delenv(k, raising=False)
    return log


def layer(store=None, ctx=CTX, expand="repeat"):
    """A real ``QsaPrefill`` with only the state ``prepare`` / ``_expander`` / ``free_prepared`` read (no device, no weights)."""
    q = object.__new__(QsaPrefill)
    q.s = SimpleNamespace(ctx=ctx, ratio=4, topk=512, block_rows=ctx // 4 + 32, idx_heads=4, idx_dim=128)
    q.dev, q.sparse, q.sdpa_chunk, q.expand = "dev", True, 256, expand
    q.cos = q.sin = torch.zeros(ctx + 256, 64)
    q._store = store if store is not None else PrepStore()
    q._prep, q._expm = q._store.prep, q._store.expm
    q._store.claim(q._sig(), q.cos, q.sin)
    return q


def chunks(n):
    return [(c.start, c.n_real) for c in driver.plan_chunks(n)]


# ---------------------------------------------------------------------------------------------------------- expansion
@pytest.mark.parametrize("p0,t", [(0, 4096), (4096, 4096), (12288, 3711), (4097, 100)])
def test_repeat_expansion_equals_the_expander_matmul(p0, t):
    tp = -(-t // 256) * 256 if t > 256 else -(-t // 32) * 32
    lk = min(-(-(p0 + t) // 256) * 256, CTX)
    cols = lk // 4
    g = torch.Generator().manual_seed(p0 + t)
    bm = torch.zeros(tp, cols)
    sel = torch.stack(
        [torch.randperm(cols, generator=g)[:512] for _ in range(tp)]
    )  # ~ the top-512 block ids per query row
    bm.scatter_(1, sel, BIG)
    bm = bm.bfloat16()
    e = torch.zeros(cols, lk)  # the 0/1 expander exactly as ``_expander`` builds it
    idx = torch.arange(cols)
    for j in range(4):
        e[idx, 4 * idx + j] = 1.0
    mm = (bm.float() @ e).bfloat16()  # BIG * 1 + 0 * ...: one nonzero per output
    rep = torch.repeat_interleave(bm, 4, dim=1)
    assert torch.equal(mm, rep)
    cb, cmb = sparse_mask_inputs(p0, tp, lk)
    assert torch.equal((mm + cmb.bfloat16()), (rep + cmb.bfloat16()))
    sm = rep + cmb.bfloat16()
    assert float(sm.max()) <= 0.0 and set(sm.unique().tolist()) <= {
        0.0,
        -BIG,
        -2 * BIG,
    }  # selected & visible -> 0, else <= -BIG


def test_expander_builder_is_the_one_the_test_models(dev):
    q = layer(expand="matmul")
    cols = 64
    e = q._expander(cols * 4).x.reshape(cols, cols * 4)
    assert torch.equal(
        e, torch.repeat_interleave(torch.eye(cols), 4, dim=1)
    )  # (block mask) @ E == repeat_interleave(block mask, 4)


# ---------------------------------------------------------------------------------------------------------- store
def build(layers, plan, expand="repeat"):
    for q in layers:
        for p0, t in plan:
            pr = q.prepare(p0, t)
            if expand == "matmul":
                q._expander(pr["lk"])


@pytest.mark.parametrize("expand", ["repeat", "matmul"])
def test_shared_store_builds_once_frees_once_and_matches_the_byte_model(dev, expand):
    plan = chunks(15999)
    shared = PrepStore()
    a, b = layer(shared, expand=expand), layer(shared, expand=expand)
    assert a._prep is b._prep is shared.prep and a._expm is b._expm is shared.expm
    build([a, b], plan, expand)
    one = list(dev.alloc)
    solo = layer(expand=expand)  # same tables built by one private layer, counted separately
    dev.alloc.clear()
    build([solo], plan, expand)
    assert [t.nbytes for t in one] == [t.nbytes for t in dev.alloc]  # the second shared layer allocated NOTHING
    assert all(
        torch.equal(x.x, y.x) for x, y in zip(one, dev.alloc)
    )  # and the shared tables hold the very values a private layer builds
    seen, model = set(), 0
    for p0, t in plan:
        lk = min(-(-(p0 + t) // 256) * 256, CTX)
        model += sum(sparse_table_bytes(p0, t, ctx=CTX, expand=expand, seen_lk=seen).values())
        seen.add(lk)
    assert sum(t.nbytes for t in one) == model
    a.free_prepared()
    assert len(dev.freed) == len(one) and all(t.freed == 1 for t in one) and not shared.prep and not shared.expm
    b.free_prepared()  # idempotent: nothing left, nothing freed twice
    assert len(dev.freed) == len(one) and all(t.freed == 1 for t in one)


def test_private_stores_build_per_layer(dev):
    plan = chunks(15999)
    build([layer(), layer()], plan)
    assert len(dev.alloc) % 2 == 0 and [t.nbytes for t in dev.alloc[: len(dev.alloc) // 2]] == [
        t.nbytes for t in dev.alloc[len(dev.alloc) // 2 :]
    ]


def test_claim_refuses_layers_that_would_build_other_tables(dev, expect_error):
    st = PrepStore()
    layer(st)
    with expect_error(ValueError, "differ"):
        layer(st, ctx=8192)  # other pool shape
    q = layer()
    q.cos = q.cos + 1
    with expect_error(ValueError, "differ"):
        st.claim(st.sig, q.cos, q.sin)  # same shape, other RoPE rows


# ---------------------------------------------------------------------------------------------------------- DRAM arithmetic
def old_per_chip(n, ctx, blk_cols, sc=256):
    """The old order: every one of the 10 layers keeps its own tables of every chunk (+ one expander per lk) to the request end."""
    seen, tot = set(), 0
    for p0, t in chunks(n):
        tot += sum(sparse_table_bytes(p0, t, ctx=ctx, sdpa_chunk=sc, blk_cols=blk_cols, seen_lk=seen).values())
        seen.add(min(-(-(p0 + t) // sc) * sc, ctx))
    return LAYERS * tot


def p0_peak(n, ctx, blk_cols, expand="repeat", sc=256):
    """P0: one chunk's set is alive at a time (ONE layer's worth, shared), freed at the chunk end."""
    return max(
        sum(sparse_table_bytes(p0, t, ctx=ctx, sdpa_chunk=sc, blk_cols=blk_cols, expand=expand).values())
        for p0, t in chunks(n)
    )


def test_dram_saving_at_the_16000_tier_and_at_32k():
    old16, new16 = old_per_chip(15999, 16000, qp_mod.BLK_COLS), p0_peak(15999, 16000, qp_mod.BLK_COLS)
    assert 7.2 * GB < old16 < 7.4 * GB, (
        old16 / GB
    )  # D-439 said ~7 GB/chip kept to the request end: 7.29 by the byte model
    assert 0.15 * GB < new16 < 0.17 * GB, new16 / GB  # the last chunk's own set: cmb 123 MB + zeros 31 MB + ...
    old32, new32 = old_per_chip(32000, 32000, 16384), p0_peak(32000, 32000, 16384)
    assert 39 * GB < old32 < 40 * GB, old32 / GB  # ~39 GB/chip: does not fit beside the model
    assert new32 < 0.4 * GB, new32 / GB
    print(
        f"16000 tier: old {old16 / GB:.2f} GB -> P0 peak {new16 / GB:.3f} GB (freed {(old16 - new16) / GB:.2f} GB/chip); 32K: {old32 / GB:.1f} -> {new32 / GB:.3f}"
    )
    old64, new64 = old_per_chip(15999, 16000, qp_mod.BLK_COLS, 64), p0_peak(
        15999, 16000, qp_mod.BLK_COLS, sc=64
    )  # the shipped launch: QWEN4_PF_SDPA_CHUNK=64
    assert 7.1 * GB < old64 < 7.3 * GB and 0.15 * GB < new64 < 0.16 * GB, (old64 / GB, new64 / GB)
    print(f"shipped sdpa chunk 64: old {old64 / GB:.2f} GB -> P0 peak {new64 / GB:.3f} GB")
    assert (
        p0_peak(15999, 16000, qp_mod.BLK_COLS, "matmul") < 0.3 * GB
    )  # matmul expansion under P0 (EXPAND_ENV): + one 0.13 GB expander, still freed per chunk


# ---------------------------------------------------------------------------------------------------------- hooks
def test_run_chunk_calls_end_chunk_of_the_views_that_have_it(monkeypatch):
    hits, order = [], []
    monkeypatch.setattr(sp4, "ShardPlan", lambda chunk, devices: None)
    monkeypatch.setattr(sp4, "chunk_body", lambda v, inputs, plan, binding, st: order.append("body"))
    monkeypatch.setattr(sp4, "drive_mesh", lambda gen, resolve: order.append("drive"))
    with_hook = SimpleNamespace(end_chunk=lambda ci: (hits.append(ci), order.append("end")), layers=[], layer_ids=[])
    be = sp4.Sp4Backend([with_hook], devices=4, resolve_mesh=object())
    be.states = ["st"]
    ci = SimpleNamespace(chunk=SimpleNamespace(index=2, start=4096, end=8192))
    be.run_chunk("b", ci)
    assert hits == [ci] and order == ["body", "drive", "end"] and be._n == 8192
    be2 = sp4.Sp4Backend([SimpleNamespace(layers=[], layer_ids=[])], devices=4, resolve_mesh=object())
    be2.states = ["st"]
    be2.run_chunk("b", ci)  # no hook: fine


def ops(layers):
    o = object.__new__(sp4_dev.Sp4Ops)
    o.layers, o.io = layers, None
    o.steady = sp4_dev.persist_guard.Steady(lambda: None)
    return o


def test_ops_end_chunk_frees_the_tables_unless_p0_off_or_kept(dev, monkeypatch):
    shared = PrepStore()
    qs = [layer(shared), layer(shared)]
    o = ops([SimpleNamespace(qp=None), SimpleNamespace(qp=qs[0]), SimpleNamespace(qp=qs[1])])
    for env, val in ((sp4_dev.P0_ENV, "0"), (sp4_dev.KEEP_PREP_ENV, "1")):
        monkeypatch.setenv(env, val)
        build(qs, chunks(15999)[:1])
        o.end_chunk(SimpleNamespace(chunk=SimpleNamespace(index=0)))
        assert shared.prep and not dev.freed  # old order / cached across requests: kept
        monkeypatch.delenv(env)
    o.end_chunk(SimpleNamespace(chunk=SimpleNamespace(index=0)))
    assert not shared.prep and dev.freed and all(t.freed == 1 for t in dev.alloc)
    build(qs, chunks(15999)[1:2])  # the next chunk starts from nothing
    assert len(shared.prep) == 1


def test_end_chunk_logs_the_build_counts_and_marks_before_and_after_the_free(dev, monkeypatch, capsys):
    """The window's G2b: shared = 1 store, 1 build, 9 hits per chunk (counters reset per chunk); the old order = 10 stores, 10 builds; the DRAM marks bracket the free."""
    monkeypatch.setenv(sp4_dev.persist_guard.TRACE_ENV, "1")
    marks = []
    monkeypatch.setattr(sp4_dev.persist_guard, "trace", lambda what, io: marks.append(what))
    ci = lambda i: SimpleNamespace(chunk=SimpleNamespace(index=i))  # noqa: E731
    shared = PrepStore()
    qs = [layer(shared) for _ in range(10)]
    o = ops([SimpleNamespace(qp=q) for q in qs])
    for i, chunk in enumerate(chunks(15999)[:2]):
        build(qs, [chunk])
        o.end_chunk(ci(i))
    out = capsys.readouterr().out
    assert "p0_tables chunk0 stores=1 builds=1 hits=9 qsa_layers=10 expand=repeat free=1" in out
    assert "p0_tables chunk1 stores=1 builds=1 hits=9 qsa_layers=10 expand=repeat free=1" in out  # reset between chunks
    assert marks[:2] == ["chunk0 end before free (QSA tables)", "chunk0 end (QSA tables freed)"]
    monkeypatch.setenv(sp4_dev.P0_ENV, "0")
    old = [layer(expand="matmul") for _ in range(10)]
    o = ops([SimpleNamespace(qp=q) for q in old])
    build(old, chunks(15999)[:1])
    o.end_chunk(ci(0))
    assert "p0_tables chunk0 stores=10 builds=10 hits=0 qsa_layers=10 expand=matmul free=0" in capsys.readouterr().out
    assert marks[-1] == "chunk0 end (QSA tables kept)"
