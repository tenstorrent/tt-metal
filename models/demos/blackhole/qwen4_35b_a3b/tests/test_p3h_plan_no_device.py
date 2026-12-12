# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: P3h planner (``driver.plan_chunks(start=, splits=)``) and ``adapter.prefill_admissible(start=)``.

A resume at ``start`` on the cold grid must plan EXACTLY the cold plan's tail (same chunks, same widths): hit == cold is bit-equal only then, and no new chunk shape (no new L1_SMALL width) appears.  ``start=0`` with no splits
must equal the planner of P1 for every n / chunk / bucket set (a frozen copy of the old function below is the oracle).
"""

import random

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad

BUCKETS = "128,256,512,1024,2048,4096"


def old_plan_chunks(n_tokens, chunk=4096, slot_rows=None):
    """The planner of P1 (ba7f5773354), frozen."""
    if n_tokens < 1:
        raise ValueError("an empty prompt has no first token")
    if chunk % d.ALIGN or not d.MIN_CHUNK <= chunk <= d.MAX_CHUNK:
        raise ValueError("bad chunk")
    buckets = d.width_buckets()
    if buckets:
        fit = [w for w in buckets if w <= chunk]
        if not fit:
            raise ValueError("no width")
        chunk = fit[-1]
    out, pos = [], 0
    while pos < n_tokens:
        n = min(chunk, n_tokens - pos)
        pad = -(-n // d.ALIGN) * d.ALIGN
        if buckets:
            pad = next(w for w in buckets if w >= pad)
        out.append(d.Chunk(len(out), pos, n, pad, pos + n == n_tokens))
        pos += n
    if slot_rows is not None and out[-1].padded_end > slot_rows:
        raise d.PromptTooLong("x")
    return out


def tup(plan):
    return [(c.start, c.n_real, c.n_pad, c.last) for c in plan]


@pytest.fixture(params=["", BUCKETS, "128,512,3712,4096", "256,3072"], ids=["natural", "pow2", "extra3712", "gappy"])
def buckets(request, monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", request.param)
    return request.param


@pytest.mark.parametrize("chunk", [128, 1024, 4096, 8192])
def test_start_zero_is_the_old_planner(buckets, chunk):
    if buckets and not any(int(w) <= chunk for w in buckets.split(",")):
        pytest.skip("no bucket under the chunk")
    for n in list(range(1, 400)) + list(range(400, 20000, 37)) + [4096, 8192, 8193, 12288, 15999, 16000]:
        assert d.plan_chunks(n, chunk) == old_plan_chunks(n, chunk), (n, chunk)
        assert d.plan_chunks(n, chunk, 30000, start=0, splits=()) == old_plan_chunks(n, chunk, 30000)


def test_a_resume_on_the_grid_is_the_cold_plans_tail(buckets):
    g = d.grid_chunk(4096)
    for n in list(range(1, 3 * g + 300, 61)) + [g, g + 1, 2 * g, 2 * g + 1, 4 * g - 1, 4 * g, 4 * g + 128]:
        cold = d.plan_chunks(n)
        for k, c in enumerate(cold):
            if c.start == 0:
                continue
            warm = d.plan_chunks(n, start=c.start)
            assert [(x.start, x.n_real, x.n_pad, x.last) for x in warm] == tup(cold)[k:], (n, c.start)
            assert [x.index for x in warm] == list(
                range(len(warm))
            )  # the index is the position in THIS list (the driver does plan[c.index + 1])
            assert {x.n_pad for x in warm} <= {
                x.n_pad for x in cold
            }  # no chunk width the cold plan does not use: L1_SMALL + 0


def test_every_grid_start_of_every_prompt_is_admissible_iff_the_cold_prompt_is():
    ctx = 16000
    for n in range(1, ctx, 7):
        cold = ad.prefill_admissible(n, ctx)
        for s in range(4096, n, 4096):
            assert ad.prefill_admissible(n, ctx, start=s) == cold, (n, s)


def test_prefill_admissible_replays_the_resume_plan_and_its_errors():
    assert ad.prefill_admissible(9000, 16000, start=4096) is None
    assert "resume position" in ad.prefill_admissible(9000, 16000, start=100)  # not a multiple of 128
    assert "resume position" in ad.prefill_admissible(9000, 16000, start=9000)  # nothing left to compute
    assert "resume position" in ad.prefill_admissible(9000, 16000, start=-128)
    assert ad.prefill_admissible(9000, 16000, start=4096, splits=(8192,)) is None


def test_off_grid_start_resyncs_to_the_cold_grid_and_pad_mid_needs_the_flag(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", "")
    p = d.plan_chunks(
        12000, start=5376
    )  # 4096 + 1280: first chunk to 8192 = 2816 rows (a multiple of 128: natural width, no pad)
    assert tup(p) == [(5376, 2816, 2816, False), (8192, 3808, 3840, True)]
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKETS)
    p = d.plan_chunks(
        12000, start=5376
    )  # D-633: 2816 = 2048 + 512 + 256, every piece an exact built width (no pad in the middle)
    assert tup(p) == [
        (5376, 2048, 2048, False), (7424, 512, 512, False), (7936, 256, 256, False), (8192, 3808, 4096, True)
    ]  # fmt: skip
    p = d.plan_chunks(12000, start=5376, allow_pad_mid=True)  # the flag keeps the one padded piece (T1b, not wired)
    assert tup(p) == [(5376, 2816, 4096, False), (8192, 3808, 4096, True)]
    assert d.plan_chunks(5500, start=5376, allow_pad_mid=False)[0].last  # a single last chunk is padded as always


def test_splits_cut_the_cold_chunks_and_the_tip_split_of_a_prompt(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", "")
    n = 9000
    tip = n // 128 * 128  # 8960: the last full page
    p = d.plan_chunks(n, splits=(tip,))
    assert tup(p) == [(0, 4096, 4096, False), (4096, 4096, 4096, False), (8192, 768, 768, False), (8960, 40, 128, True)]
    assert d.plan_chunks(8960, splits=(8960,)) == d.plan_chunks(8960)  # tip == n: no split
    assert d.plan_chunks(9000, splits=(9000, 10000)) == d.plan_chunks(9000)  # entries >= n are ignored
    assert d.plan_chunks(9000, splits=(4096,)) == d.plan_chunks(9000)  # a split on a grid point changes nothing
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKETS)
    q = d.plan_chunks(n, splits=(tip,))  # D-633: the 768-row piece runs as 512 + 256 (exact widths)
    assert [(c.start, c.n_real, c.n_pad) for c in q][-3:] == [(8192, 512, 512), (8704, 256, 256), (8960, 40, 128)]
    assert q[-1].last and not any(c.last for c in q[:-1])
    q = d.plan_chunks(n, splits=(tip,), allow_pad_mid=True)
    assert [(c.start, c.n_real, c.n_pad) for c in q][-2:] == [(8192, 768, 1024), (8960, 40, 128)]
    assert q[-1].last and not any(c.last for c in q[:-1])


@pytest.mark.parametrize("bad", [(100,), (64,), (0,)])
def test_bad_splits_and_starts_are_refused(bad):
    with pytest.raises(ValueError):  # allow-pytest.raises: --confcutdir=tests
        d.plan_chunks(9000, splits=bad)
    with pytest.raises(ValueError):  # allow-pytest.raises: --confcutdir=tests
        d.plan_chunks(9000, start=4096, splits=(4096,))  # a split at the resume position
    for s in (-128, 1, 130, 9000, 9001, 20000):
        with pytest.raises(ValueError):  # allow-pytest.raises: --confcutdir=tests
            d.plan_chunks(9000, start=s)


def test_the_slot_bound_covers_every_chunk_not_only_the_last(monkeypatch):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKETS)
    d.plan_chunks(12000, start=5376, slot_rows=12288 + 128, allow_pad_mid=True)  # padded ends 9472 / 12288
    with pytest.raises(d.PromptTooLong):  # allow-pytest.raises: --confcutdir=tests
        d.plan_chunks(12000, start=5376, slot_rows=12000, allow_pad_mid=True)  # the last chunk pads to 12288


def test_random_plans_tile_the_suffix_exactly_and_end_on_the_grid_a_split_or_n(buckets):
    rng = random.Random(7)
    g = d.grid_chunk(4096)
    for _ in range(600):
        n = rng.randrange(129, 5 * g + 500)
        start = rng.randrange(0, (n - 1) // 128 + 1) * 128
        pages = [128 * k for k in range(start // 128 + 1, n // 128 + 1)]
        splits = tuple(rng.sample(pages, min(len(pages), rng.randrange(0, 3)))) if pages else ()
        plan = d.plan_chunks(n, start=start, splits=splits, allow_pad_mid=True)
        assert plan[0].start == start and plan[-1].end == n
        assert all(a.end == b.start for a, b in zip(plan, plan[1:]))
        assert sum(c.n_real for c in plan) == n - start
        assert [c.last for c in plan] == [False] * (len(plan) - 1) + [True]
        for c in plan[:-1]:
            assert c.end % g == 0 or c.end in splits
        for c in plan:
            assert c.n_real <= g and c.n_pad >= c.n_real and c.n_pad % d.ALIGN == 0


@pytest.mark.parametrize("start", [0, 128, 1280, 5376, 8064, 12160])
@pytest.mark.parametrize("n", [9000, 16384 + 77, 40000])
def test_tip_plan_tiles_the_prompt_with_exact_widths_and_a_chunk_end_at_the_tip(monkeypatch, start, n):
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKETS)
    tip = n // 128 * 128
    if start >= n:
        return
    p = d.plan_chunks(n, start=start, splits=(tip,))
    assert p[0].start == start and p[-1].end == n and p[-1].last
    for a, b in zip(p, p[1:]):
        assert a.end == b.start and a.n_real == a.n_pad  # every mid chunk is an exact built width
    if tip > start and tip < n:
        assert tip in [c.end for c in p]  # the tip record can be taken


def test_e4m3_pool_refuses_a_dense_chunk_with_history_so_a_short_prompt_never_gets_a_tip_plan(monkeypatch):
    """D-633 first AgentX run: a 739-token prompt resumed at its tip (640) ran a dense chunk with p0 > 0, whose history read does not exist on the fp8 pool (NotImplementedError = engine death)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import prefill_admissible

    for k, v in (
        ("QWEN4_PF_QSA_ROWS", "1"),
        ("QWEN4_PAGED_IDX", "1"),
        ("QWEN4_PAGED_IDX_V2", "1"),
        ("QWEN4_KV_FMT", "e4m3"),
    ):
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", BUCKETS)
    assert "fp8_e4m3" in prefill_admissible(739, 1048576, start=640)  # resume in the dense regime
    assert "fp8_e4m3" in prefill_admissible(
        1500, 1048576, splits=(1408,)
    )  # a tip split leaves a dense piece at p0 = 1024
    assert prefill_admissible(739, 1048576) is None  # the cold chunk (p0 = 0) is fine
    assert (
        prefill_admissible(3000, 1048576, splits=(2944,)) is None
    )  # 0..2048 dense at p0 = 0, the rest sparse (rows path)
    assert prefill_admissible(5000, 1048576, start=4864, splits=(4992,)) is None
    monkeypatch.setenv("QWEN4_KV_FMT", "bf16")
    assert prefill_admissible(739, 1048576, start=640) is None  # the bf16 pool reads history
