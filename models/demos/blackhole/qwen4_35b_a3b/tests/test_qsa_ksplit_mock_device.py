# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa F-QSA: the K-split launchers (and index_tail4 with key-less query-only pairs) on the MOCK device: program descriptors build, shapes are right and every
kernel JIT-compiles (no kernel EXECUTES on a mock device: correctness is the chip gate). Run: env -u TT_VISIBLE_DEVICES python -m pytest --noconftest <this file>"""
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

U32, BF, RM, TILE = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
Y_WIDTH = 5248  # proj output: index_q 512 | index_k 128 | qg 4096 | k 256 | v 256


@pytest.fixture(scope="module")
def mesh():
    # kernel sources are given as repo-relative paths: they resolve against the CWD (or TT_METAL_HOME), so run from the repo root
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def up(mesh, t, dt, lay):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def u32t(t):
    return t.to(torch.int64).to(torch.uint32)


@pytest.mark.parametrize("lanes,k", [(4, 8), (2, 16), (8, 8)])
def test_selection_row_ks(mesh, lanes, k):
    ks = ksp.KSplit(k, lanes)
    ids = up(mesh, u32t(torch.randint(0, 100, (1, 1, 32, 512))), U32, RM)
    offs = up(mesh, u32t(torch.zeros(1, 1, ks.rows, ks.body_cols)), U32, RM)
    keep = up(mesh, u32t(torch.full((1, 1, ks.rows, ks.cols), ksp.SENT)), U32, RM)
    fill = up(mesh, u32t(torch.zeros(1, 1, ks.rows, ks.cols)), U32, RM)
    out = qsa_q4.selection_row_ks(ids, offs, keep, fill, row0=0, ks=ks)
    assert tuple(out.shape) == (1, 1, ks.rows, ks.cols)


@pytest.mark.parametrize("lanes,k", [(4, 8), (2, 16), (8, 8), (4, 2)])
def test_post_attention_ks(mesh, lanes, k):
    ks = ksp.KSplit(k, lanes)
    att = up(mesh, torch.randn(1, 32, ks.rows, ksp.V_DIM).bfloat16(), BF, RM)
    qg = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    tiles = [*ksp.group_matrices(0, ks), ksp.dead_tile(0, ks)]
    consts = up(mesh, torch.cat(tiles, 0).reshape(1, 1, -1, 32).bfloat16(), BF, TILE)
    out = qsa_q4.post_attention_ks(att, qg, consts, ks=ks, qg_first=20)
    assert tuple(out.shape) == (1, 1, 32, 2048)


@pytest.mark.parametrize("lanes,k", [(4, 8), (2, 16)])
def test_main_tail_and_kv_stage_ks(mesh, lanes, k):
    ks = ksp.KSplit(k, lanes)
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g = up(mesh, torch.ones(1, 1, 1, 256).bfloat16(), BF, TILE)
    cs = up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    sq = up(mesh, torch.zeros(1, 32, ks.rows, ksp.KV_WIDTH).bfloat16(), BF, RM)
    pool = up(mesh, torch.zeros(1, 1, lanes * 512, ksp.KV_WIDTH).bfloat16(), BF, RM)
    rows = up(mesh, u32t(torch.arange(32).reshape(1, 1, 1, 32)), U32, RM)
    v_first, k_first = (640 + 4096 + 256) // 32, (640 + 4096) // 32
    stage = qsa_q4.kv_row_stage(y, rows, pool, lanes=range(lanes), v_first=v_first, ks=True)
    out = qsa_q4.main_tail_live(
        y, y, y, g, g, cs, cs, sq, live=(0, lanes), kv_stage=stage, qg_first=20, k_first=k_first, v_first=v_first, ks=ks
    )
    assert tuple(out.shape) == (1, 32, ks.rows, ksp.KV_WIDTH)


def test_main_tail_ks_rejects_wrong_geometry(mesh):
    ks = ksp.KSplit(8, 4)
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g = up(mesh, torch.ones(1, 1, 1, 256).bfloat16(), BF, TILE)
    cs = up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    sq = up(mesh, torch.zeros(1, 32, 32, 512).bfloat16(), BF, RM)  # the plain 512-wide query
    pool = up(mesh, torch.zeros(1, 1, 4 * 512, ksp.KV_WIDTH).bfloat16(), BF, RM)
    rows = up(mesh, u32t(torch.arange(32).reshape(1, 1, 1, 32)), U32, RM)
    stage = qsa_q4.kv_row_stage(y, rows, pool, lanes=range(4), v_first=(640 + 4096 + 256) // 32, ks=True)
    try:
        qsa_q4.main_tail_live(y, y, y, g, g, cs, cs, sq, live=(0, 4), kv_stage=stage, ks=ks)
    except ValueError:
        return
    raise AssertionError("a 512-wide query was accepted for the K-split")


@pytest.mark.parametrize("users,heads,query", [(2, 4, True), (3, 4, True), (4, 4, True), (2, 1, False), (8, 4, True)])
def test_index_tail4_query_only_pairs(mesh, users, heads, query):
    """users < heads: the extra index heads run on key-less query-only pairs (F-QSA b); every launch builds and compiles."""
    pos = SimpleNamespace(
        kv_block_start=up(mesh, u32t(torch.full((1, 1, 1, 32), 100)), U32, RM),
        kv_row_hit=up(mesh, torch.zeros(1, 32, 32, 1).bfloat16(), BF, TILE),
    )
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g = up(mesh, torch.ones(1, 1, 1, 128).bfloat16(), BF, TILE)
    t64 = lambda: up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    ring = up(mesh, torch.zeros(1, users, 32, 128).bfloat16(), BF, TILE)
    cache = up(mesh, torch.zeros(users, 1, 64, 128).bfloat16(), BF, TILE)
    out = qsa_q4.index_tail4(
        y, pos, g, g, t64(), t64(), t64(), t64(), ring, cache,
        lanes=range(users), heads=heads, index_q_first=0, index_k_first=16, query=query,
    )  # fmt: skip
    assert tuple(out.shape) == (1, 1 if not query else heads, 32, 128)


@pytest.mark.parametrize("users,rpu", [(5, 3), (4, 4), (2, 4), (1, 3)])
def test_index_tail4_rows34_programs(mesh, users, rpu):
    """D-69 (rows_per_user 3 / 4): one index_tail4 program per row (row 0 with the index query, the others query-less) over the lanes ``rpu * u + row``, ring / cache
    users ``u``: every launch builds and compiles (kernels are the unchanged qsa_q4 copies: ``ring_user`` is any non-negative integer).
    """
    pos = SimpleNamespace(
        kv_block_start=up(mesh, u32t(torch.full((1, 1, 1, 32), 100)), U32, RM),
        kv_row_hit=up(mesh, torch.zeros(1, 32, 32, 1).bfloat16(), BF, TILE),
    )
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g = up(mesh, torch.ones(1, 1, 1, 128).bfloat16(), BF, TILE)
    t64 = lambda: up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    ring = up(mesh, torch.zeros(1, users, 32, 128).bfloat16(), BF, TILE)
    cache = up(mesh, torch.zeros(users, 1, 64, 128).bfloat16(), BF, TILE)
    for row in range(rpu):
        out = qsa_q4.index_tail4(
            y, pos, g, g, t64(), t64(), t64(), t64(), ring, cache,
            lanes=[rpu * u + row for u in range(users)], user_of=range(users), heads=4, query=row == 0,
        )  # fmt: skip
        assert tuple(out.shape) == (1, 4 if row == 0 else 1, 32, 128)


def _k1_inputs(mesh, users):
    pos = SimpleNamespace(
        kv_block_start=up(mesh, u32t(torch.full((1, 1, 1, 32), 100)), U32, RM),
        kv_row_hit=up(mesh, torch.zeros(1, 32, 32, 1).bfloat16(), BF, TILE),
    )
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g = up(mesh, torch.ones(1, 1, 1, 128).bfloat16(), BF, TILE)
    t64 = lambda: up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    ring = up(mesh, torch.zeros(1, users, 32, 128).bfloat16(), BF, TILE)
    cache = up(mesh, torch.zeros(users, 1, 64, 128).bfloat16(), BF, TILE)
    return (y, pos, g, g, t64(), t64(), t64(), t64(), ring, cache)


@pytest.mark.parametrize("users,rpu", [(1, 2), (4, 2), (8, 2), (16, 2), (2, 3), (2, 4), (5, 4)])
def test_index_tail4_k1_one_program(mesh, users, rpu):
    """K1: ONE index_tail4 program for all ``rpu`` rows of every user (``rows_per_user``, lanes = the first tile row of each user) builds and compiles, returns the
    index query of every head, and has the pair count / core rows of the row-0 program of the shipped chain (the rows are lanes of the same pairs, not more pairs).
    """
    args = _k1_inputs(mesh, users)
    first = [rpu * u for u in range(users)]
    parts = qsa_q4.index_tail4(*args, lanes=first, user_of=range(users), heads=4, rows_per_user=rpu, build_only=True)
    row0 = qsa_q4.index_tail4(*args, lanes=first, user_of=range(users), heads=4, build_only=True)
    assert parts.cores() == row0.cores() and parts.top == 2 * -(-qsa_q4.index_pairs(users, 4, True) // 8)
    out = qsa_q4.index_tail4(*args, lanes=first, user_of=range(users), heads=4, rows_per_user=rpu)
    assert tuple(out.shape) == (1, 4, 32, 128)


@pytest.mark.parametrize(
    "pool,kw,msg",
    [
        (2, dict(lanes=[0, 2], user_of=range(2), rows_per_user=3), "overlap"),
        (3, dict(lanes=[0, 3, 6], rows_per_user=5), "rows_per_user"),
        (3, dict(lanes=[0, 1, 2], user_of=range(3), rows_per_user=2), "overlap"),
        (1, dict(lanes=[31], user_of=range(1), rows_per_user=2), "run past"),
        (2, dict(lanes=[0, 3], rows_per_user=2), "consecutive"),
        (2, dict(lanes=[0, 2], rows_per_user=2), None),
    ],
)
def test_index_tail4_k1_rejects_bad_geometry(mesh, pool, kw, msg):
    """K1 geometry: the rows of two users may not overlap, rows_per_user 1 .. 4, the lanes stay inside the 32 tile rows, default lanes are rows_per_user apart."""
    args = _k1_inputs(mesh, pool)
    kw = dict(kw, heads=1, query=True, build_only=True)
    if msg is None:
        qsa_q4.index_tail4(*args, **kw)
        return
    with pytest.raises(ValueError, match=msg):  # allow-pytest.raises
        qsa_q4.index_tail4(*args, **kw)


@pytest.mark.parametrize("variant", ["ring3", "ring5", "ring8", "cb26_3"])
def test_index_tail4_k1_guards_the_ring_geometry(mesh, variant):
    """Audit F1: K1 (rows_per_user > 1) rests on cb_ring being EXACTLY head_tiles pages and the key hand-off CBs 26 / 27 exactly 2 pages: any other count is refused at build time
    (the sim / silicon mutants ring3 / ring5 / ring8 / cb26_3 of k1_variants); rows_per_user = 1 does not depend on it and still builds.
    """
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import k1_variants as k1v

    args = _k1_inputs(mesh, 2)
    restore = k1v.apply(variant)
    try:
        with pytest.raises(ValueError, match="cb_ring"):  # allow-pytest.raises
            qsa_q4.index_tail4(*args, lanes=[0, 2], user_of=range(2), heads=4, rows_per_user=2, build_only=True)
        qsa_q4.index_tail4(*args, lanes=[0, 1], user_of=range(2), heads=4, rows_per_user=1, build_only=True)
    finally:
        restore()
    qsa_q4.index_tail4(*args, lanes=[0, 2], user_of=range(2), heads=4, rows_per_user=2, build_only=True)


@pytest.mark.parametrize(
    "spec",
    [
        "dly_all@7",
        "wb_nobarrier+dly_writer_ring@300",
        "no_rope_ready_wait+dly_rope_compute@3000",
        "reread",
        "nopatch_lane1",
    ],
)
def test_k1_variants_apply_to_the_shipped_kernels(spec):
    """Every marker of ``k1_variants`` occurs exactly once in the shipped kernels (a drifted kernel fails loudly) and ``apply`` restores the kernel table."""
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import k1_variants as k1v

    before = (dict(qsa_q4.INDEX_TAIL), dict(qsa_q4.qb.INDEX_TAIL), qsa_q4.qb._INDEX_TAIL_CBS)
    restore = k1v.apply(spec)
    assert (dict(qsa_q4.INDEX_TAIL), dict(qsa_q4.qb.INDEX_TAIL)) != before[:2]
    restore()
    assert (dict(qsa_q4.INDEX_TAIL), dict(qsa_q4.qb.INDEX_TAIL), qsa_q4.qb._INDEX_TAIL_CBS) == before


@pytest.mark.parametrize("users", [5, 16])
def test_index_tail4_query_only_no_lanes(mesh, users):
    """D-69 fix S: ``lanes=()`` = the all-key-less query-only program of the draft passes (more users than the 4 query pairs); the ring / cache are only passed along."""
    pos = SimpleNamespace(
        kv_block_start=up(mesh, u32t(torch.full((1, 1, 1, 32), 100)), U32, RM),
        kv_row_hit=up(mesh, torch.zeros(1, 32, 32, 1).bfloat16(), BF, TILE),
    )
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g = up(mesh, torch.ones(1, 1, 1, 128).bfloat16(), BF, TILE)
    t64 = lambda: up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    ring = up(mesh, torch.zeros(1, users, 32, 128).bfloat16(), BF, TILE)
    cache = up(mesh, torch.zeros(users, 1, 64, 128).bfloat16(), BF, TILE)
    args = (y, pos, g, g, t64(), t64(), t64(), t64(), ring, cache)
    out = qsa_q4.index_tail4(*args, lanes=(), heads=4, query=True)
    assert tuple(out.shape) == (1, 4, 32, 128)
    try:
        qsa_q4.index_tail4(*args, lanes=(), heads=4, query=False)
    except ValueError as e:
        assert "needs query=True" in str(e)
    else:
        raise AssertionError("lanes=() without query must be rejected")
