# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 (chunked visibility), CPU only: the host side of the QSA prefill ROWS path (``ttnn/qsa_rows.py``) against the shipped composite.

* an index row attends to EXACTLY the token set of the composite (selected complete blocks + the open block's tail, causal), for static and paged row addressing, over the dense / sparse boundary;
* the float64 attention over the rows (``ksplit.sdpa_ref``, the sparse_sdpa semantics) equals the masked dense softmax with the composite's additive mask (the shipped ``sparse_mask_inputs`` + scatter + expand);
* the op contract: sentinels are a contiguous tail, >= 1 valid key, every row < the pool size, valid count = 2048 + (p + 1) % 4 above the boundary and p + 1 below it;
* the device arithmetic (shifts / and / add of the decode chain's select_row, + the f32 page-table gather) equals the integer reference up to the 1M tier;
* sub-block plans, the score budget, the byte model (rows vs the composite tables), the chunk checks.
"""

import os

os.environ.pop("TT_VISIBLE_DEVICES", None)

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

SENT = rw.SENT


def make_pool(lanes=4, max_pages=64, extra=40, seed=0, tokens=None):
    pool = PairPool(reserved_pages(lanes) + lanes * max_pages + extra, lanes, max_pages, reserved_pages(lanes))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(lanes):
        pool.reserve(lane, (tokens or [max_pages * PAGE] * lanes)[lane])
    return pool


def picks(p, g, topk=512):
    """The top-k block ids the indexer returns for the query at position p: topk of the (p + 1) // 4 complete blocks (all of them below the boundary)."""
    c = (p + 1) // 4
    return torch.randperm(c, generator=g)[: min(topk, c)].numpy()


def composite_allowed(p, chosen, lk):
    """The token set of the query at position p through the SHIPPED composite pipeline (qsa_prefill.sparse_mask_inputs for that one row, ids & 4095 + the open block, BIG scatter, x4 expand, + cmb)."""
    cb, cmb = qp.sparse_mask_inputs(p, 1, lk)
    ids = torch.full((512,), SENT, dtype=torch.int64)
    ids[: len(chosen)] = torch.as_tensor(chosen, dtype=torch.int64)
    ids = torch.cat([ids & (qp.BLK_COLS - 1), torch.tensor([int(cb[0])])])
    bm = torch.zeros(qp.BLK_COLS)
    bm[ids] = qp.BIG
    bm = bm[: lk // 4].repeat_interleave(4)
    mask = bm + cmb[0]
    return mask, set((mask == 0).nonzero().flatten().tolist())


def row_for(p, chosen, row_of, phys_block, p0=0):
    """The index row the rows path builds for the query at position p."""
    if p < rw.DENSE_ROWS:
        return rw.dense_ids(p, 1, row_of)[0]
    ids = np.asarray(chosen, dtype=np.int64).reshape(1, -1)
    assert ids.shape[1] == 512
    return rw.rows_reference(ids, [p], phys_block, row_of)[0]


# ------------------------------------------------------------------------------------------------------------------------- constants
def test_row_width_is_the_decode_selection_row():
    assert rw.ROW_W == ksp.BODY + ksp.TAIL == 2112 and rw.TOPK == 512 and rw.BODY == 2048
    assert rw.ROW_W % rw.k_chunk() == 0 and rw.k_chunk() == 96
    assert rw.k_chunk(2080) == 32 and 2080 % 32 == 0
    assert (rw.ROW_W * 4) % 64 == 0  # the op wants the index row bytes DRAM-aligned
    assert rw.DENSE_ROWS // 4 == rw.TOPK  # the boundary: complete blocks == budget
    assert rw.DENSE_CTX == qp.DENSE_CTX and rw.SENT == 0xFFFFFFFF


def test_kv_len_is_the_shipped_sparse_kvl():
    for s in list(range(0, 300, 7)) + list(range(0, 4097, 128)) + [2048, 4096, 4128, 8192, 15872]:
        for n in (
            1,
            3,
            5,
            31,
            32,
            64,
            256,
            1024,
            4096,
        ):  # n < 4 on a tile boundary: the "one row past the chunk start" term (D-348) decides
            assert rw.kv_len(s, n) == qp.sparse_kvl(s, n), (s, n)
    assert (
        rw.kv_len(128, 1) == 64
    )  # max(32, 128 // 4 + 1) = 33 -> 64 (without the window row: 32 = nothing past the chunk start)


def test_is_rows_chunk_is_the_sparse_mode_rule():
    for p0, t, want in ((0, 2051, False), (0, 2052, True), (4096, 100, True), (1030, 1018, False), (1030, 1022, True)):
        assert rw.is_rows_chunk(p0, t) is want


# ------------------------------------------------------------------------------------------------------------------------- semantics
@pytest.mark.parametrize("paged", [False, True])
def test_a_row_attends_exactly_to_the_composite_token_set(paged):
    g = torch.Generator().manual_seed(11)
    ctx = 2560
    pool = make_pool(lanes=2, max_pages=ctx // PAGE, seed=5)
    rm = PagedRows(pool, ctx)
    user = 1
    if paged:
        row_of = rw.paged_row_of(rm, user)
        phys_block = rw.paged_phys_block(pool, user, ctx // 4 + 32)
    else:
        row_of, phys_block = rw.static_row_of(user, ctx), rw.static_phys_block(user, ctx)
    inv = {int(r): p for p, r in enumerate(row_of(np.arange(ctx)))}
    lk = 2560
    for p in list(range(2030, 2060)) + [100, 1000, 2047, 2048, 2051, 2052, 2300, 2559]:
        chosen = picks(p, g)
        row = row_for(p, chosen, row_of, phys_block)
        got = rw.selected_positions(row, lambda rows: [inv[int(r)] for r in rows])
        _, allowed = composite_allowed(p, chosen, lk)
        assert got == allowed == rw.composite_positions(p, chosen), p


def test_attention_over_the_rows_equals_the_masked_softmax_of_the_composite():
    g = torch.Generator().manual_seed(3)
    ctx, vd, kd = 2560, 8, 24
    row_of, phys_block = rw.static_row_of(0, ctx), rw.static_phys_block(0, ctx)
    kv = torch.randn(ctx, vd + kd, generator=g, dtype=torch.float64)
    scale = kd**-0.5
    ps = [2040, 2046, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2400, 2559]
    q = torch.randn(3, len(ps), vd + kd, generator=g, dtype=torch.float64)
    q[..., :vd] = 0.0  # the prefill query is [0 | Q]: the logit is Q . K
    chosen = {p: picks(p, g) for p in ps}
    rows = torch.stack([torch.as_tensor(row_for(p, chosen[p], row_of, phys_block).astype(np.int64)) for p in ps])
    got = ksp.sdpa_ref(q, kv, rows.to(torch.int64), vd, scale)  # sparse_sdpa semantics, SENT skipped
    for j, p in enumerate(ps):
        _, allowed = composite_allowed(p, chosen[p], ctx)
        mask = torch.full((ctx,), -float("inf"), dtype=torch.float64)
        mask[sorted(allowed)] = 0.0
        want = torch.softmax((q[:, j] @ kv.T) * scale + mask, dim=-1) @ kv[:, :vd]
        assert torch.allclose(got[:, j], want, atol=1e-12, rtol=1e-12), p


def test_rows_equal_the_composite_for_every_chunk_start_of_a_16000_prompt():
    """The chunk plan of a 15960-token prompt (4096 x 3 + 3672): for sampled queries of every chunk the rows path's set == the composite's set (the composite's lk = the chunk's history rows)."""
    g = torch.Generator().manual_seed(21)
    ctx = 16128
    row_of, phys_block = rw.static_row_of(0, ctx), rw.static_phys_block(0, ctx)
    inv = lambda rows: [int(r) for r in rows]  # noqa: E731  static user 0: row == position
    for p0, t in ((0, 4096), (4096, 4096), (8192, 4096), (12288, 3672)):
        lk = min(-(-(p0 + t) // 256) * 256, ctx)
        for i in sorted({0, 1, 31, 32, 2047 - p0 if p0 < 2048 else 5, t - 1, t // 2}):
            if i < 0 or i >= t:
                continue
            p = p0 + i
            chosen = picks(p, g)
            row = row_for(p, chosen, row_of, phys_block, p0)
            got = rw.selected_positions(row, inv)
            _, allowed = composite_allowed(p, chosen, lk)
            assert got == allowed, (p0, i)


# ------------------------------------------------------------------------------------------------------------------------- op contract
@pytest.mark.parametrize("paged", [False, True])
def test_rows_honour_the_sparse_sdpa_contract(paged):
    g = torch.Generator().manual_seed(2)
    ctx = 4224
    pool = make_pool(lanes=2, max_pages=ctx // PAGE, seed=9)
    rm = PagedRows(pool, ctx)
    row_of = rw.paged_row_of(rm, 1) if paged else rw.static_row_of(1, ctx)
    phys_block = rw.paged_phys_block(pool, 1, ctx // 4 + 32) if paged else rw.static_phys_block(1, ctx)
    pool_rows = pool.n_pages * PAGE if paged else 2 * ctx
    for p in list(range(2040, 2056)) + [2100, 3000, 4099, 4222]:
        row = row_for(p, picks(p, g), row_of, phys_block)
        assert row.shape == (rw.ROW_W,) and row.dtype == np.uint32
        valid = row != SENT
        nv = int(valid.sum())
        assert nv >= 1 and valid[:nv].all() and not valid[nv:].any(), p  # sentinels are a contiguous tail
        assert nv == (p + 1 if p < rw.DENSE_ROWS else 2048 + (p + 1) % 4), p
        assert int(row[valid].max()) < pool_rows
        assert len(set(row[valid].tolist())) == nv  # no key twice (a duplicate would double its softmax weight)


def test_dense_rows_below_the_boundary_have_no_topk(expect_error):
    row_of = rw.static_row_of(0, 4096)
    t = rw.dense_ids(0, 2048, row_of)
    assert t.shape == (2048, rw.ROW_W)
    for p in (0, 1, 31, 1000, 2047):
        assert (t[p, : p + 1] == np.arange(p + 1)).all() and (t[p, p + 1 :] == SENT).all()
    with expect_error(ValueError, "dense rows run to position"):
        rw.dense_ids(1024, 1025, row_of)  # runs to position 2048: that row has a top-k


def test_tail_ids_count_and_rows():
    row_of = rw.static_row_of(2, 4096)
    for p in range(2044, 2060):
        tl = rw.tail_ids([p], row_of)[0]
        c = (p + 1) % 4
        start = 4 * ((p + 1) // 4)
        assert tl.shape == (64,)
        assert (tl[:c] == [8192 + start + j for j in range(c)]).all() and (tl[c:] == SENT).all(), p
    rm_pool = make_pool(lanes=1, max_pages=4, tokens=[3 * PAGE])
    rm = PagedRows(rm_pool, 4 * PAGE)
    tl = rw.tail_ids(
        [3 * PAGE + 6, 3 * PAGE + 5], rw.paged_row_of(rm, 0)
    )  # tails on page 3, past the mapped pages: the zero row
    assert tl[0, 3] == SENT and tl[0, 0] == rm.zero and tl[1, 0] == rm.zero


# ------------------------------------------------------------------------------------------------------------------------- device arithmetic
def test_static_rows_of_padded_positions_stay_inside_the_slab():
    row_of = rw.static_row_of(1, 1024)
    assert (
        int(row_of(1023)) == 2047 and int(row_of(1024 + 200)) == 2047
    )  # the padded rows past the slab read its zero row, never the next lane's
    assert (rw.tail_ids([1024 + 202], row_of)[0, :3] == 2047).all()


@pytest.mark.parametrize("tier_ctx", [16128, 131200, 262272, 1048704])
def test_device_math_equals_the_integer_reference(tier_ctx):
    rng = np.random.default_rng(tier_ctx)
    lanes, pages = 2, tier_ctx // PAGE
    pool = PairPool(reserved_pages(lanes) + lanes * pages + 7, lanes, pages, reserved_pages(lanes))
    rng.shuffle(pool.free)
    pool.reserve(0, tier_ctx)
    pool.reserve(1, tier_ctx)
    width = tier_ctx // 4 + 32
    ids = rng.integers(0, tier_ctx // 4, size=(64, 512))
    ids[0, :4] = [0, 1, tier_ctx // 4 - 1, tier_ctx // 4 - 2]
    ref_p = rw.body_reference(ids, rw.paged_phys_block(pool, 1, width))
    pt = rw.page_table_row(pool, 1, rw.page_table_width(tier_ctx // 4))
    got_p = rw.body_device_math(ids, pt_row=pt)
    assert (got_p == ref_p).all() and got_p.max() < pool.n_pages * PAGE
    user, ctx = 3, tier_ctx
    ref_s = rw.body_reference(ids, rw.static_phys_block(user, ctx))
    got_s = rw.body_device_math(ids, base=user * ctx)
    assert (got_s == ref_s).all()


def test_page_table_row_maps_unmapped_pages_to_scratch_and_width_covers_every_id():
    pool = make_pool(lanes=2, max_pages=8, tokens=[3 * PAGE, 8 * PAGE])
    t = rw.page_table_row(pool, 0, 32)
    assert (t[:3] == pool.table[0][:3]).all() and (t[3:] == 0).all()
    for kvl in (32, 512, 4064, 262176):
        w = rw.page_table_width(kvl)
        assert w % 32 == 0 and w * 32 >= kvl  # ids < kvl -> page id < w
    assert (
        rw.page_table_width(262144) == 8192 and rw.page_table_width(262176) == 8224 and rw.page_table_width(4064) == 128
    )


def test_a_wrong_page_table_is_detected_by_the_reference():
    """The two address spaces differ for a shuffled pool (a static-looking id would read another request's rows)."""
    pool = make_pool(lanes=2, max_pages=16, seed=1)
    ids = np.arange(512).reshape(1, 512) % 64
    paged = rw.body_reference(ids, rw.paged_phys_block(pool, 0, 16 * 32 + 32))
    static = rw.body_reference(ids, rw.static_phys_block(0, 16 * PAGE))
    assert not (paged == static).all()


# ------------------------------------------------------------------------------------------------------------------------- plans
@pytest.mark.parametrize("p0", [0, 128, 1024, 2048, 4096, 15872])
@pytest.mark.parametrize("tp,sub", [(4096, 1024), (4096, 4096), (3712, 512), (2304, 1024), (256, 32), (8192, 2048)])
def test_blocks_tile_the_chunk_without_straddling_the_boundary(p0, tp, sub):
    blocks = rw.plan_blocks(p0, tp, sub)
    pos = 0
    for b in blocks:
        assert b.a == pos and b.n % 32 == 0 and 32 <= b.n <= sub
        lo, hi = p0 + b.a, p0 + b.a + b.n
        assert (hi <= rw.DENSE_ROWS) if b.dense else (lo >= rw.DENSE_ROWS), (p0, b)
        pos += b.n
    assert pos == tp
    assert sum(b.n for b in blocks if b.dense) == rw.dense_row_count(p0, tp)
    assert [b.dense for b in blocks] == sorted((b.dense for b in blocks), reverse=True)  # dense first


def test_blocks_reject_unaligned_sizes(expect_error):
    with expect_error(ValueError, "multiples of 32"):
        rw.plan_blocks(0, 4096, 48)
    with expect_error(ValueError, "multiples of 32"):
        rw.plan_blocks(0, 4100, 64)


def test_score_budget_picks_the_sub_block_height():
    cols = lambda ctx: ctx // 4 + 32  # noqa: E731  QsaShape.block_rows
    assert rw.choose_sub_rows(4096, cols(16128)) == 1024  # the cap
    assert rw.choose_sub_rows(4096, cols(131200)) == 1024
    assert rw.choose_sub_rows(4096, cols(262272)) == 1024
    assert rw.choose_sub_rows(4096, cols(524416)) == 1024
    assert rw.choose_sub_rows(4096, cols(1048704)) == 512  # 512 x 262176 x 2 = 268 MB <= 300 MB
    assert rw.choose_sub_rows(256, cols(16128)) == 256
    assert rw.choose_sub_rows(4096, 4_000_000) == 32  # never below a tile row
    for ctx in (16128, 1048704):
        n = rw.choose_sub_rows(4096, cols(ctx))
        assert n * cols(ctx) * 2 <= rw.SCORE_BUDGET


# ------------------------------------------------------------------------------------------------------------------------- checks
def test_rows_violation():
    assert rw.rows_violation(4096, 4096, 16128) is None
    assert rw.rows_violation(0, 2051, 16128) is None  # dense chunk: not a rows chunk
    assert "32-aligned" in rw.rows_violation(1030, 2000, 16128)
    assert rw.rows_violation(1030, 1018, 16128) is None  # dense: the alignment is not needed
    assert "exceed the pool" in rw.rows_violation(16000, 200, 16128)
    assert "not representable" in rw.rows_violation(4096, 4096, 16128, pool_rows=(1 << 24) * PAGE + 1)  # f32 page ids
    assert rw.rows_violation(4096, 4096, 16128, pool_rows=(1 << 24) * PAGE) is None
    assert rw.rows_violation(4096, 4096, 16128, pool_rows=1048704 * 4) is None


# ------------------------------------------------------------------------------------------------------------------------- memory
def test_rows_transient_is_flat_in_the_context_and_the_composite_is_not():
    """Per chip, per chunk of 4096: the rows path's biggest sub-block vs the composite tables (qsa_prefill.sparse_table_bytes, repeat expansion)."""
    comp, rows = {}, {}
    for name, ctx in (("16K", 16128), ("128K", 131200), ("256K", 262272), ("1M", 1048704)):
        cols = ctx // 4 + 32
        n = rw.choose_sub_rows(4096, cols)
        npg = rw.page_table_width(ctx // 4)
        peak = sum(rw.rows_transient_bytes(n, kv_cols=544, score_cols=cols, npg=npg).values())
        rows[name] = peak + sum(rw.rows_const_bytes(n, kv_cols=544).values())
        comp[name] = sum(
            qp.sparse_table_bytes(ctx - 4096 - 128, 4096, ctx=ctx, expand="repeat", blk_cols=cols).values()
        )
    assert (
        max(rows.values()) < 0.4e9
    )  # bounded at every tier: the score block is capped by SCORE_BUDGET, nothing else scales with lk
    assert rows["16K"] < rows["128K"] < rows["1M"] and rows["1M"] - rows["128K"] < 0.25e9
    assert comp["128K"] > 1.0e9 and comp["1M"] > 8e9  # the composite tables: ~tp x lk
    assert comp["1M"] > 20 * rows["1M"] and comp["128K"] > 3 * rows["128K"]


def test_chunk_tables_of_the_rows_path():
    pad = lambda t: -(-t // 256) * 256 if t > 256 else -(-t // 32) * 32  # noqa: E731
    first = rw.rows_chunk_tables_bytes(0, 4096, pad_rows=pad)
    assert first == {"tail": 2048 * 256, "dense": 2048 * rw.ROW_W * 4}
    later = rw.rows_chunk_tables_bytes(4096, 4096, pad_rows=pad)
    assert later == {"tail": 4096 * 256, "dense": 0}


def test_score_length_stays_inside_the_lane_and_the_plan_is_checked():
    ctx = 16128
    assert rw.score_rows(2048, 1024, ctx) == rw.kv_len(2048, 1024) == 768
    assert (
        rw.score_rows(15104, 1024, ctx) == ctx // 4
    )  # capped: the padded rows past the pool never select a block of another lane
    assert rw.plan_violation(0, 4096, 1024, ctx) is None
    assert rw.plan_violation(12288, 3840, 1024, ctx) is None  # the last chunk of a 16128-token prompt: tp ends at ctx
    assert "runs past the pool" in rw.plan_violation(
        12544, 3840, 256, ctx
    )  # the last sub-block starts at 16128 = ctx: nothing of the lane left to score
    assert (
        rw.plan_violation(12544, 3840, 1024, ctx) is None
    )  # the same chunk in 1024-row sub-blocks: the last one starts at 15616 < ctx
    assert rw.plan_violation(12544, 3840, 256, ctx + 128) is None
    assert rw.plan_violation(0, 2048, 1024, ctx) is None  # all dense: no top-k at all


# ---------------------------------------------------------------------------------------------------------------------------- audit follow-ups (A-1, W1 selection reference)
def test_plan_violation_refuses_a_kv_len_that_is_not_a_tile_multiple():
    """A-1: the cap at ctx // 4 is tile-aligned only for ctx % 128 == 0; indexer_score_dsa refuses an unaligned kv_len (a TT_FATAL = the engine dies)."""
    assert (
        rw.plan_violation(15872, 512, 512, 16128) is None
    )  # the chunk runs past the pool: kv_len capped at 4032 = 126 tiles
    assert "multiple of 32" in rw.plan_violation(15872, 512, 512, 16200)  # capped at 4050
    assert "multiple of 32" in rw.plan_violation(16256, 256, 256, 16448)  # capped at 4112


def _row(p, seed=0, drop=()):
    g = np.random.default_rng(seed + p)
    c = (p + 1) // 4
    chosen = g.permutation(c)[: rw.TOPK] if c > rw.TOPK else np.arange(c)
    return np.array(sorted(rw.composite_positions(p, chosen)))


@pytest.mark.parametrize("p", [0, 3, 31, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, 5000, 5003, 15998])
def test_row_set_reference_accepts_the_documented_sets(p):
    assert rw.row_set_violation(p, _row(p)) is None


def test_row_set_reference_names_every_kind_of_fault(expect_error):
    p = 5001  # complete = 1250, tail = 5000, 5001
    ok = _row(p)
    assert (p - 1) in ok and p in ok
    assert "tail" in rw.row_set_violation(p, ok[ok != p])  # the self token is missing
    assert "tail" in rw.row_set_violation(p, ok[ok != p - 1])
    body = ok[ok < 4 * ((p + 1) // 4)]
    assert "body" in rw.row_set_violation(p, np.delete(ok, 7))  # a token of a selected block is missing
    other = next(b for b in range(1250) if b * 4 not in body)
    moved = np.append(np.delete(ok, 7), other * 4)
    assert "body" in rw.row_set_violation(p, moved)  # the same count, but not whole blocks
    assert "not causal" in rw.row_set_violation(p, np.append(ok, p + 1))
    assert "twice" in rw.row_set_violation(p, np.append(ok, ok[3]))
    d = _row(100)
    assert "dense row" in rw.row_set_violation(100, d[:-1])
    assert "not causal" in rw.row_set_violation(100, np.append(d[:-1], 101))
    assert "tail" in rw.row_set_violation(2048, _row(2048)[:-1])  # 2048: complete 512, the tail is the self token


# ---------------------------------------------------------------------------------------------------------------------------- the v2 PCC driver's selection analysis (W1 G1 fix)
def _driver_selection():
    """``expected_rows`` / ``selection_event`` of tests/perf/qsa/run_rows_pcc_v2.py (a device script: only these pure functions are executed, with a recording ``rec``)."""
    import ast
    from pathlib import Path

    src = (Path(__file__).parent / "perf/qsa/run_rows_pcc_v2.py").read_text()
    names = ("expected_rows", "selection_event", "rows_sets", "mask_sets")
    keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names]
    events = []
    ns = {"np": np, "torch": torch, "rw": rw, "qpf": qp, "rec": events.append}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "run_rows_pcc_v2.py", "exec"), ns)
    return ns["expected_rows"], ns["selection_event"], events, ns


def test_driver_expected_rows_are_the_rows_of_the_sparse_chunks():
    expected_rows, _, _, _ = _driver_selection()
    assert expected_rows([4096, 4096, 4096, 3711]) == list(
        range(15999)
    )  # the first chunk already leaves the dense regime
    assert expected_rows([1024, 3072, 4096, 4096, 3711]) == list(
        range(1024, 15999)
    )  # a dense chunk first: its rows are plain dense attention in both passes
    assert expected_rows([1024, 1024]) == []  # 2048 positions: nothing sparse


def test_driver_selection_event_flags_exactly_what_the_gates_need(monkeypatch):
    _, selection_event, events, _ = _driver_selection()
    plan = [2048, 64, 64]  # rows 2048 .. 2175 are the expected ones; the first chunk is dense regime
    exp = list(range(2048, 2176))
    sa = {(0, p): _row(p) for p in exp}
    sb = {(0, p): v.copy() for (u, p), v in sa.items()}
    selection_event(0, plan, sa, sb)
    e = events.pop()
    assert (e["n_expected"], e["n_common"], e["missing_C"], e["missing_R"], e["extra_C"], e["extra_R"]) == (
        128,
        128,
        0,
        0,
        0,
        0,
    )
    assert e["exact_frac_sparse"] == 1.0 and e["ref_bad_C"] == e["ref_bad_R"] == 0 and e["mean_jaccard"] == 1.0
    sb[0, 2176] = _row(2176)  # a row past the prompt in one pass only (what v1's padded row did)
    selection_event(0, plan, sa, sb)
    e = events.pop()
    assert (e["extra_R"], e["extra_C"], e["missing_R"], e["n_common"]) == (1, 0, 0, 128)
    del sb[0, 2176]
    del sb[0, 2100]  # a row the rows pass never recorded
    selection_event(0, plan, sa, sb)
    e = events.pop()
    assert (e["missing_R"], e["n_common"]) == (1, 127)
    sb[0, 2100] = np.delete(_row(2100), -1)  # the self token of the tail is missing in R only
    selection_event(0, plan, sa, sb)
    e = events.pop()
    assert (
        e["ref_bad_R"] == 1 and "tail" in e["ref_first_bad_R"] and e["ref_bad_C"] == 0 and e["exact_frac_sparse"] < 1.0
    )
    sb[0, 2100] = sa[0, 2100].copy()
    sa[0, 2101] = np.delete(sa[0, 2101], 5)  # a body token missing in C
    selection_event(0, plan, sa, sb)
    e = events.pop()
    assert e["ref_bad_C"] == 1 and "body" in e["ref_first_bad_C"]


def test_driver_recorders_keep_real_rows_only_and_undo_the_lane_base():
    """W1 G1: the rows pass recorded the padded row of the last chunk, the composite pass did not."""
    *_, ns = _driver_selection()
    cap, u, p0, t_ = 2560, 1, 2304, 40  # a chunk of 40 real rows padded to a 64-row sub-block
    ix = torch.full((1, 1, 64, rw.ROW_W), 0xFFFFFFFF, dtype=torch.int64)
    for i in range(64):
        pos = _row(p0 + i)
        ix[0, 0, i, : pos.size] = torch.as_tensor(pos[::-1].copy()) + u * cap  # the static slab rows, any order
    got = ns["rows_sets"](u, p0, t_, cap, [(rw.Block(0, 64, False), ix)])
    assert sorted(got) == [(u, p0 + i) for i in range(t_)]  # no padded row
    assert all(
        np.array_equal(got[u, p0 + i], _row(p0 + i)) for i in range(t_)
    )  # sorted, lane base removed, sentinels dropped
    sm = torch.ones(1, 1, 64, 2560, dtype=torch.bfloat16)
    for i in range(64):
        sm[0, 0, i, torch.as_tensor(_row(p0 + i))] = 0
    got = ns["mask_sets"](u, p0, t_, sm)
    assert sorted(got) == [(u, p0 + i) for i in range(t_)]
    assert all(np.array_equal(got[u, p0 + i], _row(p0 + i)) for i in range(t_))
