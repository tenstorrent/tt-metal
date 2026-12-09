# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P1 paged KV on the MOCK device: the persistent block map allocates, uploads only when a page changed, and the per-layer remap (``ttnn.gather`` on a FLOAT32 RM table with UINT32 RM ids, then a typecast to UINT32)
passes the op validation and returns the shape / dtype / layout the selection chain consumes.  No kernel EXECUTES on a mock device: the values are the host reference (``PagedRows.remap_ids``, ``test_kv_rows_no_device``),
the chip gate is the identity / permuted table bit-equality of the P1 window.  Run from the repo root: env -u TT_VISIBLE_DEVICES python -m pytest --noconftest <this file>"""
import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import BlockMapTable
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

CTX = 4224
LANES, RPU, ROW0 = 4, 2, 0
WIDTH = CTX // 4 + 32  # QsaShape.block_rows


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def make_pool(seed=3):
    pool = PairPool(reserved_pages(LANES) + LANES * (CTX // PAGE) + 8, LANES, CTX // PAGE, reserved_pages(LANES))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(2):
        pool.reserve(lane, 1000 + 700 * lane)
    return pool


def test_host_table_rows_are_the_block_maps_and_dead_rows_the_scratch_blocks():
    pool = make_pool()
    bm = object.__new__(BlockMapTable)
    bm.pool, bm.row0, bm.rpu, bm.width = pool, ROW0, RPU, WIDTH
    t = bm.host_table()
    assert t.shape == (1, 1, 32, WIDTH) and t.dtype == torch.float32
    for k in range(LANES * RPU):
        assert (t[0, 0, ROW0 + k].numpy() == pool.block_map(k // RPU, WIDTH)).all()
    assert (t[0, 0, LANES * RPU :].numpy() == np.arange(WIDTH) % 32).all()  # rows outside the pool: scratch page blocks
    lane0 = t[0, 0, 0].numpy()
    assert lane0[:32].min() >= reserved_pages(LANES) * 32 and (lane0[1000 // 4 : 1000 // 4 + 4] >= 0).all()
    users = [r // RPU if r < LANES * RPU else -1 for r in range(32)]
    ref = PagedRows(pool, CTX).remap_ids(np.tile(np.arange(WIDTH), (32, 1)), users, WIDTH)
    assert (
        t[0, 0].numpy() == ref
    ).all()  # the device table is the host reference of the remap, row by row (dead rows included)
    assert (
        t[0, 0, 4:6].numpy() == np.arange(WIDTH) % 32
    ).all()  # lane 2 holds no page: its rows map every block into the scratch page


def test_table_uploads_only_when_a_page_changed_and_remap_has_the_selection_layout(mesh):
    pool = make_pool()
    bm = BlockMapTable(mesh, pool, ROW0, RPU, WIDTH)
    assert (
        bm.table.dtype == ttnn.float32
        and bm.table.layout == ttnn.ROW_MAJOR_LAYOUT
        and tuple(bm.table.shape) == (1, 1, 32, WIDTH)
    )
    assert not bm.refresh() and bm.uploads == 1  # nothing changed since the build
    pool.reserve(0, 1200)  # one more page for lane 0
    assert bm.refresh() and bm.uploads == 2 and not bm.refresh()
    pool.release(1)
    assert bm.refresh() and bm.uploads == 3
    ids = ttnn.from_torch(
        torch.randint(0, WIDTH, (1, 1, 32, 512)),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = bm.remap(ids)
    assert out.dtype == ttnn.uint32 and out.layout == ttnn.ROW_MAJOR_LAYOUT and tuple(out.shape) == (1, 1, 32, 512)
    assert tuple(ids.shape) == (1, 1, 32, 512)  # the logical ids are untouched (the chain frees them)


def test_table_rejects_a_geometry_it_cannot_hold(mesh, expect_error):
    pool = make_pool()
    with expect_error(ValueError, "do not fit one tile"):
        BlockMapTable(mesh, pool, 28, RPU, WIDTH)
    with expect_error(ValueError, "logical blocks"):
        BlockMapTable(mesh, pool, ROW0, RPU, WIDTH - 33)
