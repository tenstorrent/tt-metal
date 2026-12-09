# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P1 paged KV on the MOCK device: the persistent block map (one table PER DEVICE, from the pair of the device) allocates, uploads only when a page changed, and the per-layer remap (``ttnn.gather`` on a FLOAT32 RM table with UINT32 RM ids, then a typecast to UINT32)
passes the op validation and returns the shape / dtype / layout the selection chain consumes.  No kernel EXECUTES on a mock device: the values are the host reference (``PagedRows.remap_ids``, ``test_kv_rows_no_device``),
the chip gate is the identity / permuted table bit-equality of the P1 window.  Run through ``p1/run_mock_built.sh`` (the built tree's runtime: stock-op JIT needs matching headers)"""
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
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mesh_slices import PerDevice
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import BlockMapTable, PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE

CTX = 4224
H, LANES, RPU, ROW0 = 2, 4, 2, 0
WIDTH = CTX // 4 + 32  # QsaShape.block_rows


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def make_paged(seeds=(3, 4)):
    paged = PagedKV(h=H, pool_users=LANES, ctx=CTX, pages_per_pair=None, shuffle_seeds=seeds)
    for lane in range(H):  # pair 0 lanes 0, 1; pair 1 lanes 2, 3 (adapter lanes)
        paged.reserve(lane, 1000 + 700 * lane)
        paged.reserve(H + lane, 900 + 500 * lane)
    return paged


def bare_table(paged, pairs=(0, 1)):
    bm = object.__new__(BlockMapTable)
    bm.paged, bm.row0, bm.rpu, bm.width, bm.pairs = paged, ROW0, RPU, WIDTH, list(pairs)
    return bm


def test_host_tables_are_per_pair_block_maps_and_dead_rows_the_scratch_blocks():
    paged = make_paged()
    bm = bare_table(paged)
    t0, t1 = bm.host_tables()
    assert (
        t0.shape == (1, 1, 32, WIDTH) and t0.dtype == torch.float32 and not torch.equal(t0, t1)
    )  # the pairs hold different pages
    for pair, t in enumerate((t0, t1)):
        pool = paged.pools[pair]
        for k in range(LANES * RPU):
            assert (t[0, 0, ROW0 + k].numpy() == pool.block_map(k // RPU, WIDTH)).all()
        users = [r // RPU if r < LANES * RPU else -1 for r in range(32)]
        ref = paged.rowmaps[pair].remap_ids(np.tile(np.arange(WIDTH), (32, 1)), users, WIDTH)
        assert (t[0, 0].numpy() == ref).all()  # the device table is the host reference of the remap, row by row
        assert (
            t[0, 0, 4:6].numpy() == np.arange(WIDTH) % 32
        ).all()  # a lane without pages maps every block into the scratch page
    assert paged.pools[0].block_map(0, WIDTH)[0] != paged.pools[1].block_map(0, WIDTH)[0]
    assert bare_table(paged, (1, 1)).host_tables()[0] is not None and torch.equal(
        bare_table(paged, (1, 1)).host_tables()[0], t1
    )


def test_table_uploads_only_when_a_page_changed_and_remap_has_the_selection_layout(mesh):
    paged = make_paged()
    bm = BlockMapTable(
        mesh, paged, ROW0, RPU, WIDTH, pd=PerDevice(mesh), pairs=[1]
    )  # the one device of this mesh sits in pair 1
    assert paged.table is bm
    assert (
        bm.table.dtype == ttnn.float32
        and bm.table.layout == ttnn.ROW_MAJOR_LAYOUT
        and tuple(bm.table.shape) == (1, 1, 32, WIDTH)
    )
    assert not bm.refresh() and bm.uploads == 1  # nothing changed since the build
    paged.reserve(2, 1300)  # one more page for pair 1 lane 0
    assert bm.refresh() and bm.uploads == 2 and not bm.refresh()
    paged.release(3)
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
    paged = make_paged()
    with expect_error(ValueError, "do not fit one tile"):
        BlockMapTable(mesh, paged, 28, RPU, WIDTH)
    with expect_error(ValueError, "logical blocks"):
        BlockMapTable(mesh, paged, ROW0, RPU, WIDTH - 33)
    with expect_error(ValueError, "go together"):
        BlockMapTable(mesh, paged, ROW0, RPU, WIDTH, pd=PerDevice(mesh))


def test_prefill_read_back_adds_no_program_for_a_repeated_chunk_on_other_pages(mesh):
    """The audit's persist_guard leak, on the real op validation + program cache: the same chunk length written to differently placed pages must not add a program (``ttnn.slice`` of the pool keyed one per physical row).
    The write path is the one of ``QsaPrefill._write_kv`` with the owner-flag blend (own = 1)."""
    wd, t = 288, 812 + 200
    paged = make_paged((3, 4))
    pool_rows = paged.n_pages * PAGE
    pool = ttnn.from_torch(
        torch.zeros(1, 1, pool_rows, wd),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    qp = object.__new__(qpf.QsaPrefill)
    qp.dev, qp.kv_cols = mesh, wd
    one = [
        ttnn.from_torch(
            torch.full((1, 1, 1, wd), v),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for v in (1.0, 0.0)
    ]
    qp.write_mask = {wd: tuple(one)}

    def write(user, rowmap):
        qp.rm = rowmap
        qp.s = type("S", (), {"rm": rowmap})()  # the chain's pool layout agrees with the row map (QsaPrefill._check_rm)
        r = ttnn.from_torch(
            torch.randn(1, 1, t, wd),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(qp._write_kv(r, type("C", (), {"kv": pool})(), user, 0, t, wd))

    mesh.enable_program_cache()
    write(0, paged.rowmaps[0])  # first time: compiles
    n0 = mesh.num_program_cache_entries()
    assert n0 > 0  # the cache counts
    write(1, paged.rowmaps[0])  # another lane: other pages, same (n)
    write(0, paged.rowmaps[1])  # the other pair's pages
    assert mesh.num_program_cache_entries() == n0
