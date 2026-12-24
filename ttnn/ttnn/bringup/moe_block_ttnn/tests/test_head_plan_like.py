# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only (no device) tests of the MoE head planner's layout constraint (HeadFitOptions.like,
MoEBlockConfig.head_engine_rows / head_row_tiles_per_core / head_k_step_tiles / head_engine_columns): a block plans its
head on another block's layout so the two share prepared head weights (DeepSeek-V4.1-Flash P: the 3072 size on the 5120
size's head layout).

The shape is DeepSeek-V4.1-Flash's head on a 4x8 Blackhole galaxy (SP 4, TP 8, FABRIC_1D_RING, the 11x10 max_grid cap):
H 5120, I_s / TP 288, 384 router candidates, top-6, 24 accumulators. The free L1 a block measures is not known on the
host, so the tests take every L1 figure (1 KB steps) at which the unconstrained planner reproduces the measured device
plans (5120: 9x8, 1 row tile a core, 5 row chunks, K step 5; 3072: 9x8, 1, 3, K 10; 1024: 9x8, 1, 1, K 10) and check the
constraint at each."""

import pytest
import ttnn

mb = ttnn.bringup.moe_block

SP, TP = 4, 8


def head_shape(chunk):
    s = mb.HeadShape()
    s.rows = chunk // SP
    s.hidden_dim = 5120
    s.shared_expert_dim = 2304 // TP
    s.tp_size = TP
    s.router_candidates = 384
    s.top_k = 6
    s.fold = 1
    s.links = 2
    s.ring = True
    s.grid = (11, 10)
    s.sp_rows = SP
    s.sp_ring = True
    s.fabric_1d = True
    s.accumulators = 24
    return s


def fit(chunk, l1_free, like=None):
    o = mb.HeadFitOptions()
    o.l1_free = l1_free
    o.cb_floor = 0
    if like is not None:
        o.like = like
    return mb.head_plan_fit(head_shape(chunk), o)


def key(layout):
    return (
        layout.engine_columns,
        layout.engine_rows,
        layout.row_tiles_per_core,
        layout.row_chunks,
        layout.k_step_tiles,
    )


MEASURED = {5120: (9, 8, 1, 5, 5), 3072: (9, 8, 1, 3, 10), 1024: (9, 8, 1, 1, 10)}


def calibrated_l1():
    out = []
    for kb in range(900, 1600):
        l1 = kb * 1024
        if all((f := fit(c, l1)).ok and key(f.planned[0].layout) == k for c, k in MEASURED.items()):
            out.append(l1)
    return out


L1S = calibrated_l1()


def like_of(layout):
    like = mb.HeadLayoutLike()
    like.engine_rows = layout.engine_rows
    like.row_tiles_per_core = layout.row_tiles_per_core
    like.k_step_tiles = layout.k_step_tiles
    like.engine_columns = layout.engine_columns
    return like


def test_calibration_found():
    assert L1S, "no L1 figure reproduces the measured device plans (5120 K5 / 3072 K10 / 1024 K10)"
    print(f"calibrated L1: {len(L1S)} figures, {L1S[0] // 1024} .. {L1S[-1] // 1024} KB")


def test_like_5120_gives_3072_the_5120_layout():
    for l1 in L1S:
        main = fit(5120, l1).planned[0].layout
        f = fit(3072, l1, like_of(main))
        assert f.ok, f.reason
        lay = f.planned[0].layout
        assert key(lay) == (main.engine_columns, main.engine_rows, main.row_tiles_per_core, 3, main.k_step_tiles)
        assert key(lay) == (9, 8, 1, 3, 5)
        for p in f.planned:  # (every candidate obeys the constraint)
            assert (
                p.layout.engine_columns,
                p.layout.engine_rows,
                p.layout.row_tiles_per_core,
                p.layout.k_step_tiles,
            ) == (
                9,
                8,
                1,
                5,
            )


def test_like_of_its_own_layout_is_the_same_plan():
    for l1 in L1S:
        for chunk in MEASURED:
            base = fit(chunk, l1)
            f = fit(chunk, l1, like_of(base.planned[0].layout))
            assert f.ok, f.reason
            assert f.planned[0].layout == base.planned[0].layout
            assert f.planned[0].predicted_us == base.planned[0].predicted_us


def test_like_partial_fields():
    like = mb.HeadLayoutLike()
    like.k_step_tiles = 5  # (only the K step; the rest free)
    for l1 in L1S:
        f = fit(3072, l1, like)
        assert f.ok, f.reason
        assert f.planned[0].layout.k_step_tiles == 5
        assert all(p.layout.k_step_tiles == 5 for p in f.planned)


def test_no_like_unchanged():
    for l1 in L1S:
        base = fit(3072, l1)
        assert key(base.planned[0].layout) == (9, 8, 1, 3, 10)
        empty = fit(3072, l1, mb.HeadLayoutLike())  # (all fields 0: no constraint)
        assert [key(p.layout) for p in empty.planned] == [key(p.layout) for p in base.planned]
        assert [p.predicted_us for p in empty.planned] == [p.predicted_us for p in base.planned]
        assert empty.note == base.note


def test_like_unfittable_in_l1_names_the_constraint():
    for l1 in L1S:
        like = like_of(fit(5120, l1).planned[0].layout)
        like.k_step_tiles = 10  # (5120 is L1-limited from K 10)
        f = fit(5120, l1, like)
        assert not f.ok
        assert "head layout constraint" in f.reason and "K step 10" in f.reason, f.reason
        assert "L1" in f.reason, f.reason


def test_like_no_such_layout_names_the_constraint():
    like = mb.HeadLayoutLike()
    like.engine_rows = 7  # (24 row tiles a chunk of 3: no 7-row engine)
    f = fit(3072, L1S[0] if L1S else 1300 * 1024, like)
    assert not f.ok
    assert "head layout constraint" in f.reason and "engine_rows 7" in f.reason, f.reason


def test_config_fields_default_free():
    cfg = mb.MoEBlockConfig(chunk_tokens=3072, num_links=2)
    assert (cfg.head_engine_rows, cfg.head_row_tiles_per_core, cfg.head_k_step_tiles, cfg.head_engine_columns) == (
        0,
        0,
        0,
        0,
    )
    cfg.head_engine_rows, cfg.head_row_tiles_per_core, cfg.head_k_step_tiles, cfg.head_engine_columns = 8, 1, 5, 9
    assert (cfg.head_engine_rows, cfg.head_row_tiles_per_core, cfg.head_k_step_tiles, cfg.head_engine_columns) == (
        8,
        1,
        5,
        9,
    )
    cfg.check()
    assert cfg != mb.MoEBlockConfig(chunk_tokens=3072, num_links=2)
