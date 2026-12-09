# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 window W3 (rows path at the 32K / 64K / 128K tiers), CPU only: the pure helpers of ``tests/perf/qsa/tier_stats.py`` that the tier driver ``run_rows_tier_v1.py`` and its evaluator rely on.

The tier plans are admissible for the engine at every tier (every chunk passes ``chunk_violation`` for the rows path, the last chunk ends inside the slot), the recorders keep real rows only and
positions above 65535 (the W2 driver's uint16 would wrap), the checker names every kind of fault, the comparisons are exact / streamed correctly.
"""
import os

os.environ.pop("TT_VISIBLE_DEVICES", None)

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import tier_stats as ts
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw

TIERS = (16384, 32768, 65536, 131072, 262144, 524288, 1048576)


def _row(p, seed=0):
    """A valid row of position p (cheap: 512 consecutive complete blocks starting at a position- and seed-dependent block)."""
    c = (p + 1) // 4
    chosen = np.arange(c) if c <= rw.TOPK else np.arange(rw.TOPK) + (seed * 37 + p) % (c - rw.TOPK + 1)
    return np.array(sorted(rw.composite_positions(p, chosen)))


def _sets(plan, u, cap=None, seed=0):
    """What a correct rows pass records for one user: the valid row of every expected position."""
    return {(u, p): _row(p, seed).astype(np.uint32) for p in ts.expected_rows(plan)}


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("sdpa_chunk", [64, 256])
def test_tier_plans_are_admissible_for_the_rows_path(tier, sdpa_chunk):
    cap = ts.slot_cap(tier)
    a, b = ts.tier_plans(tier)
    assert sum(a) == sum(b) == tier - 1  # the longest admissible prompt of the tier
    for plan in (a, b):
        p0 = 0
        for t in plan:
            assert p0 % 32 == 0
            assert qp.chunk_violation(p0, t, cap, rows=True, sdpa_chunk=sdpa_chunk) is None, (tier, p0, t)
            p0 += t
        assert p0 + (-p0 % 32) <= cap  # the padded last chunk stays inside the slot
    assert [p for p in np.cumsum([0] + a[:-1])] == [
        4096 * i for i in range(len(a))
    ]  # user 0: chunk starts at multiples of 4096
    assert b == [1024] + [4096] * (len(a) - 1) + [3071]  # user 1: a dense chunk, 4096 chunks, a last chunk of 3071
    starts_a, starts_b = list(np.cumsum([0] + a[:-1])), list(np.cumsum([0] + b[:-1]))
    assert starts_b[0] == 0 and not set(starts_b[1:]) & set(
        starts_a
    )  # every chunk start of user 1 after the first is off user 0's grid ...
    assert len(starts_b) - 1 == tier // 4096 and all(
        s % 4096 == 1024 for s in starts_b[1:]
    )  # ... at every depth: tier / 4096 of them, none on a multiple of 4096


def test_tier_plans_refuse_a_tier_that_pads_past_the_slot(expect_error):
    with expect_error(ValueError, "a multiple of 4096"):
        ts.tier_plans(43136)  # 10 x 4096 + 2176
    with expect_error(ValueError, "at least 16384"):
        ts.tier_plans(8192)


def test_slot_cap_is_the_engines_slot_rows():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver

    assert ts.DECODE_WINDOW == driver.DECODE_WINDOW and ts.slot_cap(32768) == 32768 + driver.DECODE_WINDOW


def test_expected_rows_are_the_rows_of_the_sparse_chunks():
    a, b = ts.tier_plans(16384)
    assert ts.expected_rows(a) == list(range(16383))
    assert ts.expected_rows(b) == list(range(1024, 16383))  # the 1024 dense chunk runs plain dense attention
    assert ts.expected_rows([1024, 1024]) == []
    assert ts.expected_rows([2051]) == [] and ts.expected_rows([2052]) == list(
        range(2052)
    )  # the dense regime ends at DENSE_CTX = 2051
    assert ts.expected_rows([1024, 1028]) == list(
        range(1024, 2052)
    )  # a chunk that ENDS beyond 2051 runs the sparse regime, dense rows included


def _blocks_for(plan_rows, u, p0, cap, n, a=0):
    """One sub-block of ``n`` rows (rows beyond ``len(plan_rows)`` are padding) in the static slab layout of the device: every row = u * cap + position, sentinel padded to ROW_W."""
    ix = torch.full((1, 1, n, rw.ROW_W), ts.SENT, dtype=torch.int64)
    for i in range(n):
        pos = _row(p0 + a + i) if i < len(plan_rows) else _row(p0 + a + 3)  # padding rows: any content
        ix[0, 0, i, : pos.size] = torch.as_tensor(pos[::-1].copy()) + u * cap
    return [(rw.Block(a, n, False), ix)]


def test_rows_sets_keep_real_rows_and_positions_above_16_bits():
    cap, u, p0, t_ = 131200, 1, 126976, 40  # 40 real rows padded to 64, every position above 65535
    got = ts.rows_sets(u, p0, t_, cap, _blocks_for(range(t_), u, p0, cap, 64))
    assert sorted(got) == [(u, p0 + i) for i in range(t_)]  # no padded row
    for i in range(t_):
        assert got[u, p0 + i].dtype == np.uint32
        assert np.array_equal(
            got[u, p0 + i], _row(p0 + i)
        )  # sorted, lane base removed, sentinels dropped, nothing wrapped
    assert got[u, p0].max() > 65535


def test_rows_sets_drop_the_sentinel_of_a_signed_index_tensor():
    """ttnn.to_torch hands the uint32 index rows back as int32: the sentinel 0xFFFFFFFF reads as -1 and must still be dropped."""
    cap, u, p0 = 33024, 1, 28672
    ((blk, ix),) = _blocks_for(range(32), u, p0, cap, 32)
    got = ts.rows_sets(u, p0, 32, cap, [(blk, (ix - (ix >> 31 << 32)).to(torch.int32))])
    assert sorted(got) == [(u, p0 + i) for i in range(32)]
    for i in range(32):
        assert np.array_equal(got[u, p0 + i], _row(p0 + i))  # the -1 padding is gone, nothing else changed


def test_rows_sets_second_sub_block_offsets_the_rows():
    cap, u, p0 = 33024, 0, 28672
    got = ts.rows_sets(u, p0, 96, cap, _blocks_for(range(32), u, p0, cap, 32, a=64))
    assert sorted(got) == [
        (u, p0 + 64 + i) for i in range(32)
    ]  # t_ - a = 32 real rows in the block that starts at row 64


def test_check_sets_accepts_a_correct_pass_and_names_every_fault():
    a, b = ts.tier_plans(16384)
    ok = _sets(b, 1)
    got = ts.check_sets(b, 1, ok)
    assert (got["missing"], got["extra"], got["ref_bad"]) == (0, 0, 0) and got["n_expected"] == got[
        "n_recorded"
    ] == 15359
    assert 2048 < got["mean_selected_sparse"] < 2056
    gone = dict(ok)
    del gone[1, 5000]
    assert ts.check_sets(b, 1, gone)["missing"] == 1
    extra = dict(ok)
    extra[1, 16383] = _row(16383).astype(np.uint32)  # the padded row one past the prompt (the W1 driver bug)
    got = ts.check_sets(b, 1, extra)
    assert got["extra"] == 1 and got["n_recorded"] == got["n_expected"] + 1
    bad = dict(ok)
    bad[1, 7001] = np.delete(bad[1, 7001], 100)  # one token short: not 512 whole blocks
    got = ts.check_sets(b, 1, bad)
    assert got["ref_bad"] == 1 and got["ref_first_bad"].startswith("7001: ")
    bad[1, 9000] = _row(9000)[:-1].astype(np.uint32)  # the self token missing
    assert ts.check_sets(b, 1, bad)["ref_bad"] == 2
    other = {k: v for k, v in ok.items()}
    assert ts.check_sets(b, 0, other)["n_recorded"] == 0  # another user's rows are not counted


def test_check_sets_accepts_a_high_position_row():
    p = 131071  # the last prompt position of the 128K tier, p % 4 == 3: no tail
    assert rw.row_set_violation(p, _row(p)) is None
    p = 131070  # complete = 32767, tail = 131068..131070
    assert rw.row_set_violation(p, _row(p)) is None and _row(p).max() == p


def test_compare_sets_is_exact_row_by_row_across_plans():
    a, b = ts.tier_plans(16384)
    sa, sb = _sets(a, 0), _sets(b, 1)
    got = ts.compare_sets(a, 0, sa, b, 1, sb)
    assert got["n_positions"] == got["n_common"] == 15359  # user 1 has no recorded row below 1024
    assert (got["missing_a"], got["missing_b"]) == (0, 0)
    assert got["exact_frac_all"] == got["exact_frac_sparse"] == got["exact_frac_dense"] == 1.0
    assert (
        got["mean_jaccard"] == got["min_jaccard"] == 1.0 and got["n_dense"] == 1024 and got["n_sparse"] == 15359 - 1024
    )
    sb2 = dict(sb)
    sb2[1, 9001] = _row(9001, seed=77).astype(np.uint32)  # a different block choice on one row
    got = ts.compare_sets(a, 0, sa, b, 1, sb2)
    assert got["exact_frac_sparse"] < 1.0 and got["n_common"] == 15359 and 0.0 < got["min_jaccard"] < 1.0
    assert got["exact_frac_dense"] == 1.0
    del sb2[1, 9001]
    got = ts.compare_sets(a, 0, sa, b, 1, sb2)
    assert got["missing_b"] == 1 and got["n_common"] == 15358


def test_compare_sets_jaccard_of_one_swapped_block():
    p = 9000
    x = _row(p).astype(np.uint32)
    y = np.sort(
        np.concatenate([x[4:], np.arange(4, dtype=np.uint32)])
    )  # the first selected block (4 tokens) swapped for block 0
    plan = [p + 1]
    got = ts.compare_sets(plan, 0, {(0, p): x}, plan, 0, {(0, p): y})
    assert got["n_common"] == 1 and got["exact_frac_all"] == 0.0
    inter = np.intersect1d(x, y).size
    assert (inter, x.size, y.size) == (x.size - 4, x.size, x.size)
    assert got["mean_jaccard"] == pytest.approx(
        inter / (x.size + y.size - inter), abs=1e-6
    )  # |A n B| / |A u B|, not |A n B| / |A|


def test_pcc_streams_like_a_one_shot_correlation():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(3000, 2, 64, generator=g)
    b = a + 0.01 * torch.randn(3000, 2, 64, generator=g)
    ref = float(torch.corrcoef(torch.stack([a.reshape(-1).double(), b.reshape(-1).double()]))[0, 1])
    assert abs(ts.pcc(a, b, step=700) - ref) < 1e-9 and abs(ts.pcc(a, b) - ref) < 1e-9
    assert ts.pcc(a, a) == pytest.approx(1.0, abs=1e-12)
    assert ts.pcc(torch.ones(10, 4), torch.ones(10, 4)) == 1.0  # equal constants agree
    assert (
        ts.pcc(torch.ones(10, 4), torch.zeros(10, 4)) == 0.0
        and ts.pcc(torch.ones(10, 4), torch.randn(10, 4, generator=g)) == 0.0
    )


def test_out_compare_finds_one_bad_row_and_the_dense_sparse_split():
    g = torch.Generator().manual_seed(2)
    a = torch.randn(4096, 2, 128, generator=g)
    got = ts.out_compare(a, a.clone(), step=1000)
    assert got["pcc_all"] == 1.0 and got["bit_equal"] == 1.0 and got["max_abs"] == 0.0 and not got["nan"]
    assert got["min_token_row_pcc"] == pytest.approx(1.0, abs=1e-6)
    b = a.clone()
    b[3000, 1] = torch.randn(128, generator=g)  # one sparse row of user 1 replaced
    got = ts.out_compare(a, b, step=1000)
    assert got["min_token_row_pcc"] < 0.5 and got["pcc_dense_rows"] == 1.0 and got["pcc_sparse_rows"] < 1.0
    assert got["pcc_all"] > 0.999 and got["bit_equal"] < 1.0
    b = a.clone()
    b[10, 0, 5] = float("nan")
    assert ts.out_compare(a, b)["nan"]
    assert ts.out_compare(a[:100], a[:100].clone())["pcc_sparse_rows"] is None  # a tensor entirely in the dense rows
