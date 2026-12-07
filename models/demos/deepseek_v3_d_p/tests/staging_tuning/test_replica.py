# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the staging plan replica (no device). Run without the repository conftests, which open the device:
python -m pytest --noconftest models/demos/deepseek_v3_d_p/tests/staging_tuning/test_replica.py"""

import dataclasses

import numpy as np
import pytest

from models.demos.deepseek_v3_d_p.tests.staging_tuning import replica as r

# Small knobs for hand-checked plans: every core samples, 4 samples per token, 1024-row blocks; one core (CORES) copies.
SMALL = r.Knobs(
    SAMPLER_STRIDE=1,
    SAMPLES=4,
    BLOCK_SHIFT=10,
    COPY_COST_PER_1K_CORE=25,
    MISS_COST=30,
    KNEE_PCT=65,
    MAX_RUN_ROWS=8,
)
CORES = 1


def test_read_knobs_parses_the_header(tmp_path):
    header = tmp_path / "tuning.hpp"
    names = r.Knobs.__dataclass_fields__
    header.write_text(
        "\n".join(f"constexpr uint32_t {name} = {i + 3};  // comment" for i, name in enumerate(names))
        + "\nconstexpr uint32_t K_TRID_RING = 4;\n"
    )
    knobs = r.read_knobs(header)
    assert [getattr(knobs, name) for name in names] == [i + 3 for i in range(len(names))]


def test_read_knobs_of_this_checkout():
    knobs = r.read_knobs()
    assert knobs.SAMPLES > 0 and knobs.SAMPLER_STRIDE > 0 and knobs.COPY_COST_PER_1K_CORE > 0


@pytest.mark.parametrize(
    "kv_rows,shift",
    [
        (1022 << 10, 10),  # 1022 blocks + the partial and sentinel entries fill the 1024-entry table
        ((1022 << 10) + 1024, 11),  # one more block: 2048-row blocks
        (1_064_960, 11),  # the kept cases' cache (1040 blocks of 1024 rows)
        (5 << 10, 10),
    ],
)
def test_block_shift_grows_past_the_table(kv_rows, shift):
    assert r.block_shift(kv_rows, SMALL) == shift


def test_sample_picks_spacing_sentinel_and_clamp():
    row = np.arange(16, dtype=np.uint32) * 1024  # pick k is in block k
    assert r.sample_picks(row, 10, SMALL) == [0, 4, 8, 12]  # step 16 / 4
    row[8] = r.INDEX_SENTINEL
    assert r.sample_picks(row, 10, SMALL) == [0, 4]  # stops at the first sentinel
    row[4] = 0xFFFF << 10 | 5  # past every block: clamped to PAST_BLOCKS
    assert r.sample_picks(row, 10, SMALL)[1] == r.PAST_BLOCKS
    assert r.sample_picks(np.full(16, r.INDEX_SENTINEL, dtype=np.uint32), 10, SMALL) == []


# counts: block 0 x4, block 1 x2, blocks 2 and 3 x1; total 8. With 1024-row blocks a block costs 25 * 8 = 200 and the
# knee is 65 * 8 = 520 (coverage x100): 0 blocks cost 30 * 520 = 15600; {0}: 200 + 30 * (520 - 400) = 3800;
# {0, 1}: 400 (coverage 600 > 520); {0..3}: 800.
SLOTS = [[0, 0, 0, 1], [0, 1, 2, 3]]


def test_plan_auto_stops_at_the_knee():
    t = r.block_plan(SLOTS, nblocks=8, cap=10, shift=10, num_cores=CORES, knobs=SMALL)
    assert t.staged == [0, 1]
    assert t.total == 8
    assert t.costs == [(4, 1, 3800), (2, 2, 400), (1, 4, 800)]


def test_plan_auto_respects_capacity():
    assert r.block_plan(SLOTS, nblocks=8, cap=1, shift=10, num_cores=CORES, knobs=SMALL).staged == [0]


def test_plan_copy_cost_scales_with_block_rows():
    # 2048-row blocks cost 400 each: {0}: 400 + 3600 = 4000; {0, 1}: 800; {0..3}: 1600.
    assert r.block_plan(SLOTS, nblocks=8, cap=10, shift=11, num_cores=CORES, knobs=SMALL).costs == [
        (4, 1, 4000),
        (2, 2, 800),
        (1, 4, 1600),
    ]


@pytest.mark.parametrize(
    "force,staged",
    [
        (0, []),
        (1, [0]),
        (3, [0, 1, 2]),  # the cut level (count 1) in first-sampled order
        (6, [0, 1, 2, 3, 4, 5]),  # every sampled block, then the lowest unsampled ones
        (20, [0, 1, 2, 3, 4, 5, 6, 7]),  # at most the whole blocks
    ],
)
def test_plan_forced(force, staged):
    assert r.block_plan(SLOTS, nblocks=8, cap=10, shift=10, num_cores=CORES, knobs=SMALL, force=force).staged == staged


def test_plan_forced_is_capped():
    assert r.block_plan(SLOTS, nblocks=8, cap=2, shift=10, num_cores=CORES, knobs=SMALL, force=6).staged == [0, 1]


def test_plan_first_sampled_order_breaks_ties():
    assert r.block_plan([[5, 3, 7, 3]], nblocks=8, cap=10, shift=10, num_cores=CORES, knobs=SMALL, force=2).staged == [
        3,
        5,
    ]


def test_plan_partial_block_and_past_ids_count_but_never_stage():
    # nblocks 2: block 5 and PAST_BLOCKS go to the sink. total 4, knee 260: {0} costs 25 * 4 + 30 * 160 = 4900 < 7800.
    t = r.block_plan([[0, 5, 5, r.PAST_BLOCKS]], nblocks=2, cap=10, shift=10, num_cores=CORES, knobs=SMALL)
    assert t.staged == [0] and t.total == 4 and t.counts[r.MAX_BLOCKS] == 3
    assert r.block_plan([[2, 2]], nblocks=2, cap=10, shift=10, num_cores=CORES, knobs=SMALL, force=5).staged == [0, 1]


def test_plan_counts_saturate():
    t = r.block_plan([[0] * 300, [1]], nblocks=4, cap=10, shift=10, num_cores=CORES, knobs=SMALL, force=2)
    assert t.counts[0] == 255 and t.staged == [0, 1]


def test_plan_copy_cost_is_shared_by_the_cores():
    # Two cores halve the copy (25 // 2 = 12 per 1K rows): {0}: 12 * 8 + 3600 = 3696; {0, 1}: 192; {0..3}: 384.
    assert r.block_plan(SLOTS, nblocks=8, cap=10, shift=10, num_cores=2, knobs=SMALL).costs == [
        (4, 1, 3696),
        (2, 2, 192),
        (1, 4, 384),
    ]


def test_copy_cost_of_the_model_grids():
    knobs = dataclasses.replace(SMALL, COPY_COST_PER_1K_CORE=1200)
    assert (r.copy_cost_per_1k(80, knobs), r.copy_cost_per_1k(120, knobs)) == (15, 10)  # GLM-5.3, Kimi K3.1


def test_sample_row_rotates_the_phase():
    knobs = dataclasses.replace(SMALL, SAMPLER_STRIDE=8)
    # GLM-5.3: 2 rows per core, sampler cores 0, 8, ..., 72 start at rows 0, 16, ..., 144 and read rows 16 k + k % 8.
    assert [r.sample_row(c, 2 * c, 160, knobs) for c in range(0, 80, 8)] == [0, 17, 34, 51, 68, 85, 102, 119, 128, 145]
    assert r.sample_row(72, 159, 160, knobs) == 159  # row 160 is past the last: clamped


def test_sample_offset_rotates_the_start():
    knobs = dataclasses.replace(SMALL, SAMPLER_STRIDE=8, SAMPLES=32)
    # topk 2048: step 64, multiplier 64 * 5 / 8 | 1 = 41; sampler k starts at 41 k mod 64.
    assert [r.sample_offset(c, 2048, knobs) for c in range(0, 80, 8)] == [0, 41, 18, 59, 36, 13, 54, 31, 8, 49]
    # A row whose picks alternate between blocks 0 and 1 every 32 positions: start 0 sees only block 0, start 41 (in
    # the second half of each 64-step) only block 1.
    row = np.array([0 if (k // 32) % 2 == 0 else 1024 for k in range(2048)], dtype=np.uint32)
    assert set(r.sample_picks(row, 10, knobs, 0)) == {0}
    assert set(r.sample_picks(row, 10, knobs, 41)) == {1}
    assert len(r.sample_picks(row, 10, knobs, 41)) == 32


def test_plan_nothing_without_blocks():
    assert r.block_plan(SLOTS, nblocks=0, cap=10, shift=10, num_cores=CORES, knobs=SMALL).staged == []


K31 = r.OpShape(H=96, S=160, topk=2048, k_chunk=256, num_cores=120, kv_rows=1_064_960)
GLM = r.OpShape(H=64, S=160, topk=2048, k_chunk=256, num_cores=80, kv_rows=1_064_960)


def _plan(split_k, num_used=None, cores=None):
    return r.HostPlan(split_k=split_k, num_used=num_used or cores, k_slabs=2, stage_pages=0, block_shift=0, cap=0)


def test_core_work_split_k():
    # 160 tokens x 8 chunks = 1280 units over 120 cores: core i owns units [1280 i / 120, 1280 (i + 1) / 120).
    work = r.core_work(K31, _plan(True, 120))
    assert work[0] == r.CoreWork(tok_start=0, tok_count=1, head_c0=0, tail_c1=2)  # units [0, 10)
    assert work[1] == r.CoreWork(tok_start=2, tok_count=0, head_c0=2, tail_c1=5)  # units [10, 21): token 1, 2..10
    assert (work[1].first_tok, work[1].end_tok) == (1, 3)
    assert work[119].end_tok == 160


def test_core_work_whole_tokens():
    work = r.core_work(GLM, _plan(False, cores=80))
    assert all(w == r.CoreWork(2 * i, 2, 0, 0) for i, w in enumerate(work))


@pytest.mark.parametrize("shape", [K31, GLM], ids=["k31", "glm"])
def test_core_work_covers_every_chunk_once(shape):
    plan = r.select_plan(shape, free_l1=1_200_000)
    units = sorted(
        (t, c) for w in r.core_work(shape, plan) for t, lo, hi in w.segments(shape.n_chunks) for c in range(lo, hi)
    )
    assert units == [(t, c) for t in range(shape.S) for c in range(shape.n_chunks)]


def test_core_hits_by_hand():
    shape = r.OpShape(H=32, S=2, topk=64, k_chunk=32, num_cores=2, kv_rows=8 << 10)
    plan = r.HostPlan(split_k=False, num_used=2, k_slabs=2, stage_pages=0, block_shift=10, cap=4)
    indices = np.full((2, 64), r.INDEX_SENTINEL, dtype=np.uint32)
    indices[0, :40] = np.arange(40) * 100  # rows 0..3900: blocks 0..3 (block 3 from row 3072, picks 31..39)
    indices[1, :] = 5000 + np.arange(64)  # block 4
    picks, hits = r.core_hits(indices, r.core_work(shape, plan), shape, staged=[3, 4], shift=10)
    assert picks.tolist() == [40, 64]
    assert hits.tolist() == [9, 64]


def test_core_hits_all_sentinel_row_gathers_one_pick():
    shape = r.OpShape(H=32, S=1, topk=64, k_chunk=32, num_cores=1, kv_rows=8 << 10)
    plan = r.HostPlan(split_k=False, num_used=1, k_slabs=2, stage_pages=0, block_shift=10, cap=4)
    indices = np.full((1, 64), r.INDEX_SENTINEL, dtype=np.uint32)
    picks, hits = r.core_hits(indices, r.core_work(shape, plan), shape, staged=[3], shift=10)
    assert picks.tolist() == [1] and hits.tolist() == [0]


@pytest.mark.parametrize("shape", [K31, GLM], ids=["k31", "glm"])
@pytest.mark.parametrize("free_l1", [700_000, 1_000_000, 1_300_000])
def test_select_plan_fits_the_free_l1(shape, free_l1):
    hw = r.Hardware()
    plan = r.select_plan(shape, free_l1, hw)
    used = r.cb_footprint(shape, plan.split_k, plan.k_slabs, plan.stage_pages, hw)
    assert plan.stage_pages % r.STAGE_PAGE_STEP == 0
    if plan.stage_pages:
        assert used + r.STAGE_L1_HEADROOM_BYTES + hw.dram_alignment <= free_l1 + shape.packed_page_bytes(hw)
        assert plan.cap > 0 and plan.block_shift == 11
    off = r.select_plan(shape, free_l1, hw, stage_off=True)
    assert off.stage_pages == 0 and off.cap == 0 and off.block_shift == 0
    # Unstaged, the deepest FIFO that fits (8, 4 or the 2-slab fallback): nothing to trade it for.
    fits = [d for d in (8, 4) if r.cb_footprint(shape, off.split_k, d, 0, hw) <= free_l1]
    assert off.k_slabs == (fits[0] if fits else 2)


def test_select_plan_trades_fifo_depth_for_capacity():
    # A long cache: the deep FIFO leaves room for few blocks, so a shallower FIFO that stages more wins.
    hw = r.Hardware()
    deep = r.cb_footprint(K31, True, 8, 0, hw)
    free_l1 = deep + r.STAGE_L1_HEADROOM_BYTES + hw.dram_alignment + 200 * K31.packed_page_bytes(hw)
    plan = r.select_plan(K31, free_l1, hw)
    assert plan.k_slabs < 8 and plan.cap > 0


def test_replicate_call_modes():
    shape = r.OpShape(H=64, S=160, topk=2048, k_chunk=256, num_cores=80, kv_rows=1_064_960)
    rng = np.random.default_rng(1)
    hot = rng.integers(0, 40 << 11, size=(160, 1024))  # half the picks in the first 40 blocks
    cold = rng.integers(0, shape.kv_rows, size=(160, 1024))
    indices = np.concatenate([hot, cold], axis=1).astype(np.uint32)
    free_l1 = 1_300_000
    off = r.replicate_call(indices, shape, free_l1, "off")
    auto = r.replicate_call(indices, shape, free_l1, "auto")
    forced = r.replicate_call(indices, shape, free_l1, "3")
    assert off.n == 0 and off.hits.sum() == 0 and off.picks.sum() == 160 * 2048
    assert auto.picks.sum() == forced.picks.sum() == 160 * 2048
    assert 0 < auto.n <= auto.plan.cap and auto.hits.sum() > 0
    assert forced.n == 3 and 0 < forced.hits.sum() < auto.hits.sum()
