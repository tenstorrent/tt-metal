# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa D-116 item (c): ``qsa_q4.tails_fused`` (index_tail4 + main_tail_live in ONE program, disjoint core rows) on the MOCK device: the descriptors build, the
bodies share no core / CB index / semaphore id on any core, the grid-fit rule matches the real row counts, and every merged launch JIT-compiles (nothing EXECUTES on a mock
device: bit-equality against the two separate programs is the ttsim rung ``sim_tailfuse_rungs.py``). Run: env -u TT_VISIBLE_DEVICES python -m pytest --noconftest <this file>
"""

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
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

U32, BF, RM, TILE = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
Y_WIDTH = 5248  # proj output: index_q 512 | index_k 128 | qg 4096 | k 256 | v 256
F_V, F_K, F_QG = (640 + 4096 + 256) // 32, (640 + 4096) // 32, 20


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def up(mesh, t, dt, lay):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def u32t(t):
    return t.to(torch.int64).to(torch.uint32)


def calls(mesh, lanes, users, *, rpu=1, query=True, ks=None):
    """(index_args, index_kw, main_args, main_kw) of one chain step: ``lanes`` live lanes, an index program over ``users`` key lanes."""
    pos = SimpleNamespace(
        kv_block_start=up(mesh, u32t(torch.full((1, 1, 1, 32), 100)), U32, RM),
        kv_row_hit=up(mesh, torch.zeros(1, 32, 32, 1).bfloat16(), BF, TILE),
    )
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g128 = up(mesh, torch.ones(1, 1, 1, 128).bfloat16(), BF, TILE)
    g256 = up(mesh, torch.ones(1, 1, 1, 256).bfloat16(), BF, TILE)
    t64 = lambda: up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    cos, sin = t64(), t64()
    ring = up(mesh, torch.zeros(1, max(users, 1), 32, 128).bfloat16(), BF, TILE)
    cache = up(mesh, torch.zeros(max(users, 1), 1, 64, 128).bfloat16(), BF, TILE)
    width = ksp.KV_WIDTH if ks else 512
    sq = up(mesh, torch.zeros(1, 32, ks.rows if ks else 32, width).bfloat16(), BF, RM)
    pool = up(mesh, torch.zeros(1, 1, 32 * 512, width).bfloat16(), BF, RM)
    rows = up(mesh, u32t(torch.arange(32).reshape(1, 1, 1, 32)), U32, RM)
    stage = qsa_q4.kv_row_stage(y, rows, pool, lanes=range(lanes), v_first=F_V, ks=ks is not None)
    index_args = (y, pos, g128, g128, cos, sin, t64(), t64(), ring, cache)
    index_kw = dict(lanes=list(range(users)), heads=4, index_q_first=0, index_k_first=16, query=query)
    main_args = (y, y, y, g256, g256, cos, sin, sq)
    main_kw = dict(live=(0, lanes), kv_stage=stage, qg_first=F_QG, k_first=F_K, v_first=F_V, ks=ks)
    return index_args, index_kw, main_args, main_kw


def per_core(items, key):
    seen = {}
    for item in items:
        for r in item.core_ranges.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    seen.setdefault((x, y), []).extend(key(item))
    return seen


@pytest.mark.parametrize("lanes", [1, 4, 8, 9, 16, 17, 32])
def test_main_tail_rows_formula(mesh, lanes):
    """``main_tail_rows`` (used by ``tails_fit``) is the real core-row count of main_tail_live + kv_row_stage."""
    _, _, a, kw = calls(mesh, lanes, 1)
    parts = qsa_q4.main_tail_live(*a, build_only=True, **kw)
    assert parts.top == qsa_q4.main_tail_rows(lanes)


@pytest.mark.parametrize("users,heads,query", [(4, 4, True), (3, 4, True), (16, 4, True), (4, 1, False), (0, 4, True)])
def test_index_pairs_formula(mesh, users, heads, query):
    """``index_pairs`` is the pair count of the real index_tail4 program: 2 core rows per 8 pairs."""
    ia, kw, _, _ = calls(mesh, 4, users, query=query)
    kw = dict(kw, heads=heads, lanes=list(range(users)))
    parts = qsa_q4.index_tail4(*ia, build_only=True, **kw)
    assert parts.top == 2 * -(-qsa_q4.index_pairs(users, heads, query) // 8)


@pytest.mark.parametrize(
    "lanes,users,ks_k", [(4, 4, 0), (8, 8, 0), (16, 16, 0), (8, 4, 0), (16, 8, 0), (4, 4, 8), (2, 2, 16)]
)
def test_tails_fused_disjoint_bodies(mesh, lanes, users, ks_k):
    """Merged launch: index_tail4 on the rows below main_tail_live's; no core is shared, so no CB index / semaphore id is shared ON ANY CORE; the union of the pieces is launched."""
    ks = ksp.KSplit(ks_k, lanes) if ks_k else None
    ia, ikw, ma, mkw = calls(mesh, lanes, users, ks=ks)
    assert qsa_q4.tails_fit(mesh, lanes, qsa_q4.index_pairs(users, 4, True))
    main = qsa_q4.main_tail_live(*ma, build_only=True, **mkw)
    index = qsa_q4.index_tail4(*ia, first_row=main.top, build_only=True, **ikw)
    assert not main.cores() & index.cores()
    assert min(y for _, y in index.cores()) == main.top == qsa_q4.main_tail_rows(lanes)
    for body in (main, index):  # within one body: one CB index / semaphore id per core
        for item_key in (lambda c: [f.buffer_index for f in c.format_descriptors],):
            for ids in per_core(body.cbs, item_key).values():
                assert len(ids) == len(set(ids))
        for ids in per_core(body.semaphores, lambda s: [s.id]).values():
            assert len(ids) == len(set(ids))
    out, query = qsa_q4.tails_fused(ia, ikw, ma, mkw)  # builds + compiles the merged program on the mock device
    assert tuple(out.shape) == (1, 4, 32, 128)
    assert query is ma[7]


def test_tails_fused_rejects_32_lanes(mesh):
    """32 lanes do not fit (8 + 6 rows > 10): ``tails_fit`` says no and ``tails_fused`` refuses (the chain keeps the two programs)."""
    assert not qsa_q4.tails_fit(mesh, 32, 32)
    assert qsa_q4.tails_fit(mesh, 16, 16) and not qsa_q4.tails_fit(mesh, 17, 17)
    assert qsa_q4.tails_fit(
        mesh, 32, 16
    )  # MTP k = 1 with 16 users: 32 lanes, but each row program has 16 pairs: 6 + 4 = 10 rows
    ia, ikw, ma, mkw = calls(mesh, 32, 32)
    try:
        qsa_q4.tails_fused(ia, ikw, ma, mkw)
    except ValueError:
        return
    raise AssertionError("32 lanes x 32 pairs were merged although the bodies do not fit the grid")


def test_tails_fused_no_lanes_query_only(mesh):
    """Fix S draft pass (``lanes=()``: all-key-less query-only index program) merges the same way."""
    ia, ikw, ma, mkw = calls(mesh, 8, 0)
    out, _ = qsa_q4.tails_fused(ia, dict(ikw, lanes=()), ma, mkw)
    assert tuple(out.shape) == (1, 4, 32, 128)


def test_overlap_mutant_layout_really_overlaps(mesh):
    """The "overlap" sim mutant (index body on row 0) builds a layout whose bodies really share cores: the unmutated ``tails_fused`` refuses exactly this."""
    ia, ikw, ma, mkw = calls(mesh, 4, 4)
    main = qsa_q4.main_tail_live(*ma, build_only=True, **mkw)
    overlapping = qsa_q4.index_tail4(*ia, first_row=0, build_only=True, **ikw)
    assert main.cores() & overlapping.cores()


def test_flag_default_off_and_option(monkeypatch):
    monkeypatch.delenv(qsa_flag.ENV_TAILFUSE, raising=False)
    assert not qsa_flag.tailfuse_on() and "tail_fuse" not in qsa_flag.chain_options()
    monkeypatch.setenv(qsa_flag.ENV_TAILFUSE, "1")
    assert qsa_flag.tailfuse_on() and qsa_flag.chain_options()["tail_fuse"] is True
